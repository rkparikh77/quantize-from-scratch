"""Quantize a real LLM with our own code and measure the damage.

    python run.py --model Qwen/Qwen3-0.6B
    python run.py --model Qwen/Qwen3-4B --methods minmax search

Perplexity is measured on Alice's Adventures in Wonderland (public domain).
Calibration activations for GPTQ / activation-aware search come from a
different book (The Adventures of Sherlock Holmes), so nothing leaks.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import quant
from gptq import gptq

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
HERE = os.path.dirname(os.path.abspath(__file__))


def book(name):
    t = open(os.path.join(HERE, "data", name), encoding="utf-8").read()
    a, b = t.find("*** START"), t.find("*** END")
    return t[t.find("\n", a) + 1:b]


@torch.no_grad()
def perplexity(model, ids, window=1024):
    nll, n = 0.0, 0
    for i in range(0, ids.numel() - 1, window):
        x = ids[i:i + window + 1].unsqueeze(0).to(dev)
        if x.shape[1] < 2:
            break
        logits = model(x[:, :-1]).logits.float()
        nll += torch.nn.functional.cross_entropy(logits[0], x[0, 1:], reduction="sum").item()
        n += x.shape[1] - 1
    return math.exp(nll / n)


@torch.no_grad()
def collect_hessians(model, ids, targets, n_seq=48, seq_len=512):
    """H = sum x x^T for the input of every target linear layer (full-precision activations)."""
    mods = dict(model.named_modules())
    H, hooks = {}, []
    for name in targets:
        lin = mods[name.rsplit(".weight", 1)[0]]
        if not isinstance(lin, torch.nn.Linear):
            continue
        H[name] = torch.zeros(lin.in_features, lin.in_features, device=dev)

        def hook(m, inp, out, name=name):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            H[name] += x.T @ x
        hooks.append(lin.register_forward_hook(hook))
    for i in range(n_seq):
        model(ids[i * seq_len:(i + 1) * seq_len].unsqueeze(0).to(dev))
    for h in hooks:
        h.remove()
    return {k: v.cpu().numpy() for k, v in H.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4, 3])
    ap.add_argument("--methods", nargs="+", default=["minmax", "search", "act-search", "gptq"])
    ap.add_argument("--save", default=None, help="config to write to disk as packed codes, e.g. gptq-4")
    a = ap.parse_args()
    tag = a.model.split("/")[-1].lower()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out_path = os.path.join(HERE, "results", f"{tag}.json")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
    eval_ids = tok(book("alice.txt"), return_tensors="pt").input_ids[0]
    calib_ids = tok(book("sherlock.txt"), return_tensors="pt").input_ids[0]

    params = dict(model.named_parameters())
    # every big 2-D table: the linear layers and the (tied) token embedding
    targets = [n for n, p in params.items() if p.ndim == 2 and p.shape[1] % quant.GROUP == 0 and p.numel() > 1e5]
    orig = {n: params[n].detach().cpu().numpy().copy() for n in targets}
    n_total = sum(p.numel() for p in params.values())
    n_q = sum(w.size for w in orig.values())
    print(f"{a.model}: {n_total/1e6:.0f}M params, quantizing {n_q/1e6:.0f}M in {len(targets)} tensors; "
          f"eval {eval_ids.numel()} tokens")

    base = perplexity(model, eval_ids)
    fp16_gb = n_total * 16 / 8 / 1e9
    res = {"model": a.model, "params": n_total, "eval_tokens": int(eval_ids.numel()),
           "baseline": {"ppl": base, "gb": fp16_gb, "bits_per_weight": 16.0}, "runs": {}}
    if os.path.exists(out_path):                      # keep earlier runs, so methods can be added one at a time
        res["runs"] = json.load(open(out_path)).get("runs", {})
    print(f"baseline fp16: ppl {base:.3f}, {fp16_gb:.2f} GB")

    H = {}
    if {"gptq", "act-search"} & set(a.methods):
        t0 = time.time()
        H = collect_hessians(model, calib_ids, targets)
        print(f"collected {len(H)} Hessians in {time.time()-t0:.0f}s")

    def set_weights(new):
        with torch.no_grad():
            for n, w in new.items():
                params[n].copy_(torch.from_numpy(w).to(dev))

    for method in a.methods:
        for bits in a.bits:
            if bits == 8 and method != "minmax":
                continue                                  # 8-bit is already lossless enough
            t0 = time.time()
            new, grids = {}, {}
            key = f"{method}-{bits}"
            for n, W in orig.items():
                if method == "minmax":
                    new[n] = quant.fake_quant(W, bits)
                elif method == "search" or n not in H:    # embeddings have no Hessian
                    new[n] = quant.fake_quant(W, bits, "search")
                elif method == "act-search":
                    new[n] = quant.fake_quant(W, bits, "search", h=np.diag(H[n]).astype(np.float32) + 1e-8)
                elif method == "gptq":
                    new[n], grids[n] = gptq(W, H[n], bits, return_grid=True)
            set_weights(new)
            ppl = perplexity(model, eval_ids)
            bits_total = quant.storage_bits(n_q, bits) + (n_total - n_q) * 16
            res["runs"][key] = {"method": method, "bits": bits, "ppl": ppl,
                                "ppl_increase_pct": 100 * (ppl / base - 1),
                                "gb": bits_total / 8 / 1e9, "bits_per_weight": bits_total / n_total,
                                "compression_x": n_total * 16 / bits_total, "seconds": time.time() - t0}
            print(f"{key:14s} ppl {ppl:8.3f} (+{100*(ppl/base-1):6.2f}%)  {bits_total/8/1e9:.2f} GB  "
                  f"{n_total*16/bits_total:.2f}x  [{time.time()-t0:.0f}s]", flush=True)
            json.dump(res, open(out_path, "w"), indent=2)

            if a.save == key:
                # Write the real thing: packed integer codes + float16 grid, then reload and re-check.
                blob = {}
                for n, W in new.items():
                    # GPTQ hands back its own grid; for the other methods re-derive it with the same settings
                    c, lo, s = grids[n] if n in grids else quant.quantize(orig[n], bits, "minmax" if method == "minmax" else "search")
                    blob[n + "|codes"], blob[n + "|lo"], blob[n + "|scale"] = quant.pack(c, bits), lo, s
                for n, p in params.items():
                    if n not in new:
                        blob[n] = p.detach().cpu().numpy().astype(np.float16)
                f = os.path.join(HERE, "results", f"{tag}-{key}.npz")
                np.savez(f, **blob)
                z = np.load(f)
                back = {n: quant.dequantize(quant.unpack(z[n + "|codes"], bits, W.size).reshape(-1, quant.GROUP),
                                            z[n + "|lo"], z[n + "|scale"], W.shape) for n, W in new.items()}
                set_weights(back)
                ppl2 = perplexity(model, eval_ids)
                res["runs"][key]["file_gb"] = os.path.getsize(f) / 1e9
                res["runs"][key]["ppl_after_reload"] = ppl2
                print(f"  wrote {f}: {os.path.getsize(f)/1e9:.3f} GB on disk, ppl after reload {ppl2:.3f}")
                json.dump(res, open(out_path, "w"), indent=2)
                os.remove(f)
    set_weights(orig)


if __name__ == "__main__":
    main()
