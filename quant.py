"""Group-wise weight quantization, from scratch in NumPy.

A weight matrix is cut into groups of 64 consecutive numbers. Each group keeps
two float16s (its lowest value and its step size) and every weight in it is
replaced by a small integer code: 16 levels for 4-bit, 256 for 8-bit.

    stored bits per weight = bits + 2 * 16 / 64 = bits + 0.5

Two ways to pick each group's range:
  minmax  - lowest and highest value in the group (round-to-nearest, "RTN")
  search  - try tighter ranges and keep the one with the lowest error. Clipping
            one outlier costs a little, but makes every other step finer.
            If `h` is given (mean squared input activation per column), the
            error is weighted by it, so columns the model actually uses matter more.
"""
from __future__ import annotations

import numpy as np

GROUP = 64
SHRINKS = np.linspace(1.0, 0.45, 12, dtype=np.float32)


def _fit(g: np.ndarray, lo: np.ndarray, hi: np.ndarray, levels: int):
    """Quantize groups g (n_groups, GROUP) onto the grid [lo, hi]. The grid
    parameters are rounded to float16 first, because that is what gets stored."""
    lo = lo.astype(np.float16).astype(np.float32)
    scale = ((hi - lo) / (levels - 1)).astype(np.float16).astype(np.float32)
    scale = np.maximum(scale, 1e-8)
    codes = np.clip(np.rint((g - lo) / scale), 0, levels - 1)
    return codes, lo, scale


def quantize(W: np.ndarray, bits: int, method: str = "minmax", h: np.ndarray | None = None):
    """Returns (codes uint8 [n_groups, GROUP], lo float16 [n_groups], scale float16 [n_groups])."""
    assert W.shape[-1] % GROUP == 0, W.shape
    levels = 2 ** bits
    g = W.reshape(-1, GROUP).astype(np.float32)
    lo, hi = g.min(1, keepdims=True), g.max(1, keepdims=True)
    codes, qlo, scale = _fit(g, lo, hi, levels)
    if method == "search":
        w = None
        if h is not None:                       # per-column importance, tiled over rows
            w = np.broadcast_to(h.reshape(1, -1, GROUP), (W.shape[0], h.size // GROUP, GROUP)).reshape(-1, GROUP)

        def err(c, l, s):
            e = (c * s + l - g) ** 2
            return (e * w).sum(1) if w is not None else e.sum(1)

        best = err(codes, qlo, scale)
        mid = (lo + hi) / 2
        for p in SHRINKS[1:]:
            # shrink each end on its own so one-sided outliers can be clipped
            for l2, h2 in ((mid + (lo - mid) * p, hi), (lo, mid + (hi - mid) * p),
                           (mid + (lo - mid) * p, mid + (hi - mid) * p)):
                c2, ql2, s2 = _fit(g, l2, h2, levels)
                e2 = err(c2, ql2, s2)
                better = e2 < best
                if better.any():
                    best = np.where(better, e2, best)
                    codes[better], qlo[better], scale[better] = c2[better], ql2[better], s2[better]
                    # keep searching from the improved range on the next shrink step
    elif method != "minmax":
        raise ValueError(method)
    return codes.astype(np.uint8), qlo[:, 0].astype(np.float16), scale[:, 0].astype(np.float16)


def dequantize(codes: np.ndarray, lo: np.ndarray, scale: np.ndarray, shape) -> np.ndarray:
    return (codes.astype(np.float32) * scale.astype(np.float32)[:, None]
            + lo.astype(np.float32)[:, None]).reshape(shape)


def fake_quant(W, bits, method="minmax", h=None) -> np.ndarray:
    """Quantize then dequantize: the weights the model will actually run with."""
    return dequantize(*quantize(W, bits, method, h), W.shape)


# ---- real storage: pack b-bit codes into bytes ---------------------------------

def pack(codes: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        return codes.reshape(-1)
    b = np.unpackbits(codes.reshape(-1, 1), axis=1)[:, 8 - bits:]
    return np.packbits(b.reshape(-1))


def unpack(packed: np.ndarray, bits: int, n: int) -> np.ndarray:
    if bits == 8:
        return packed[:n]
    b = np.unpackbits(packed)[: n * bits].reshape(n, bits)
    full = np.zeros((n, 8), dtype=np.uint8)
    full[:, 8 - bits:] = b
    return np.packbits(full, axis=1)[:, 0]


def storage_bits(n_weights: int, bits: int) -> int:
    return n_weights * bits + (n_weights // GROUP) * 32


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    W = rng.standard_normal((256, 1024)).astype(np.float32) * 0.02
    W[rng.random(W.shape) < 0.001] *= 8          # a few outliers, like real weights
    for bits in (8, 4, 3):
        c, lo, s = quantize(W, bits)
        assert (unpack(pack(c, bits), bits, c.size).reshape(c.shape) == c).all()
        e1 = ((fake_quant(W, bits) - W) ** 2).mean()
        e2 = ((fake_quant(W, bits, "search") - W) ** 2).mean()
        print(f"{bits}-bit  minmax mse {e1:.3e}   search mse {e2:.3e}  ({e1/e2:.2f}x lower)")
