"""Size vs. perplexity chart from results/*.json."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
STYLE = {"minmax": ("#9498a0", "o", "min/max rounding (the tutorial)"),
         "search": ("#efb118", "s", "+ range search"),
         "act-search": ("#ff725c", "D", "+ activation-aware range search"),
         "gptq": ("#4269d0", "^", "GPTQ (error compensation)")}

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b"
    r = json.load(open(os.path.join(HERE, "results", f"{tag}.json")))
    base = r["baseline"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for method, (color, marker, label) in STYLE.items():
        pts = sorted((v["bits"], v["ppl"]) for v in r["runs"].values() if v["method"] == method)
        if pts:
            ax.plot(*zip(*pts), color=color, marker=marker, lw=2, ms=7, label=label)
    ax.axhline(base["ppl"], color="black", ls="--", lw=1)
    ax.text(6, base["ppl"] * 0.93, f"16-bit original: {base['ppl']:.1f}", ha="center", va="top", fontsize=9)
    ax.set_yscale("log")
    ticks = [t for t in (10, 15, 20, 30, 50, 100, 200, 300, 500, 1000) if base["ppl"] * 0.8 < t < 1.3 * max(v["ppl"] for v in r["runs"].values())]
    ax.set_yticks(ticks); ax.set_yticklabels([str(t) for t in ticks]); ax.minorticks_off()
    ax.set_ylim(bottom=base["ppl"] * 0.85)
    ax.set_xticks([3, 4, 8]); ax.set_xticklabels(["3-bit", "4-bit", "8-bit"])
    ax.set_ylabel("perplexity on Alice in Wonderland (lower is better)")
    ax.set_title(f"{r['model']}: how you round matters more than how many bits", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", f"{tag}.png"), dpi=160)
    print("saved", f"results/{tag}.png")
