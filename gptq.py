"""GPTQ (Frantar et al., 2022) from scratch, on the same group-of-64 grid as quant.py.

Rounding every weight to its nearest level ignores that weights work together:
the layer only has to reproduce its *outputs* on real inputs. GPTQ quantizes one
column at a time and, after each one, nudges the not-yet-quantized columns to
cancel the error it just made. The nudge comes from the inverse Hessian of the
layer's least-squares objective, H = 2 X^T X, built from calibration activations.
"""
from __future__ import annotations

import numpy as np
import torch

from quant import GROUP, SHRINKS


def _grid(g: torch.Tensor, levels: int, search: bool):
    """Per-row grid for a (rows, GROUP) slab. Returns lo, scale as stored (float16-rounded)."""
    lo, hi = g.min(1, keepdim=True).values, g.max(1, keepdim=True).values

    def fit(l, h):
        l = l.half().float()
        s = ((h - l) / (levels - 1)).half().float().clamp_min(1e-8)
        q = torch.clamp(torch.round((g - l) / s), 0, levels - 1) * s + l
        return l, s, ((q - g) ** 2).sum(1, keepdim=True)

    bl, bs, be = fit(lo, hi)
    if search:
        mid = (lo + hi) / 2
        for p in SHRINKS[1:]:
            p = float(p)
            for l2, h2 in ((mid + (lo - mid) * p, hi), (lo, mid + (hi - mid) * p),
                           (mid + (lo - mid) * p, mid + (hi - mid) * p)):
                l, s, e = fit(l2, h2)
                better = e < be
                bl, bs, be = torch.where(better, l, bl), torch.where(better, s, bs), torch.where(better, e, be)
    return bl, bs


@torch.no_grad()
def gptq(W: np.ndarray, H: np.ndarray, bits: int, search: bool = True,
         blocksize: int = 128, damp: float = 0.01, return_grid: bool = False):
    """W: (out, in) float32. H: (in, in) = sum of x x^T over calibration tokens.
    Returns the dequantized weights; every value sits exactly on its group's b-bit grid.
    With return_grid=True also returns (codes, lo, scale) in quant.py's storage layout."""
    levels = 2 ** bits
    W = torch.from_numpy(W).double().clone()
    H = torch.from_numpy(H).double().clone()
    cols = W.shape[1]

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += torch.eye(cols, dtype=H.dtype) * damp * torch.diag(H).mean()
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)

    Q = torch.zeros_like(W)
    codes = torch.zeros(W.shape, dtype=torch.uint8)
    los, scales = [], []
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if (i1 + i) % GROUP == 0:                         # entering a new group: fit its grid
                lo, scale = _grid(W1[:, i:i + GROUP].float(), levels, search)
                lo, scale = lo.double()[:, 0], scale.double()[:, 0]
                los.append(lo.clone()); scales.append(scale.clone())
            w, d = W1[:, i], Hinv1[i, i]
            c = torch.clamp(torch.round((w - lo) / scale), 0, levels - 1)
            q = c * scale + lo
            Q[:, i1 + i] = q
            codes[:, i1 + i] = c.to(torch.uint8)
            err = (w - q) / d
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None]   # push the error onto later columns
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    if return_grid:                              # (rows, n_groups) -> flat, row-major, like quant.quantize
        lo = torch.stack(los, 1).reshape(-1).numpy().astype(np.float16)
        sc = torch.stack(scales, 1).reshape(-1).numpy().astype(np.float16)
        return Q.float().numpy(), (codes.numpy().reshape(-1, GROUP), lo, sc)
    return Q.float().numpy()
