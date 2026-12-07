# quantize-from-scratch: LLM Quantization from Scratch: GPTQ, 3/4/8-bit Weights on Qwen3

**Post-training quantization (PTQ) for large language models implemented from first principles: group-wise integer quantization and GPTQ (second-order, Hessian-aware rounding) applied to Qwen3-0.6B, with perplexity measured at every bit width.**

Shrinks a real LLM (Qwen3-0.6B) to 8, 4 and 3 bits per weight with quantization code written from scratch, then measures how much worse the model got.

![Perplexity vs bits for four quantization methods](results/qwen3-0.6b.png)

At 4 bits the model file is 3.55x smaller. How much quality that costs depends almost entirely on *how* you round: plain min/max rounding raises perplexity by 41%, my from-scratch GPTQ raises it by 7%.

## Highlights

- **4-bit at 3.55x compression:** GPTQ raises perplexity by only 7%, vs 41% for naive min/max rounding at the same size.
- **Methods:** min/max, range search and GPTQ at 3, 4 and 8 bits with group-wise scales.
- **Bit-packed model file:** the packed 4-bit checkpoint reloads to the identical perplexity.
- **Memory math for on-device / edge inference** spelled out for each format.

## Results

Qwen3-0.6B (596M parameters), perplexity on *Alice's Adventures in Wonderland* (36,928 tokens). Lower is better. The original 16-bit model scores 21.81 and takes 1.19 GB.

| Method | 8-bit | 4-bit | 3-bit |
|---|---|---|---|
| Min/max rounding (the basic method) | 21.87 (+0.3%) | 30.84 (+41%) | 317.45 (+1356%) |
| + range search | | 29.39 (+35%) | 72.48 (+232%) |
| + activation-aware range search | | 25.42 (+17%) | 35.53 (+63%) |
| **GPTQ, error compensation** | | **23.37 (+7%)** | **31.28 (+43%)** |
| Size | 0.63 GB (1.88x) | 0.34 GB (3.55x) | 0.26 GB (4.57x) |

Three things stand out:

- **8-bit is free.** +0.3% perplexity for half the memory, with the simplest possible method.
- **At 4 bits the method matters more than the bit count.** GPTQ at 3 bits (31.28) is about as good as naive rounding at 4 bits (30.84), in 22% less space.
- **Naive 3-bit is unusable** (perplexity 317). The same 3 bits with GPTQ give 31.

The sizes are real, not just arithmetic. The 4-bit GPTQ model is written to disk as packed 4-bit codes plus two float16 numbers per group: the file is 0.336 GB, and loading it back gives exactly the same perplexity (23.374).

## How it works

Every weight matrix is cut into groups of 64 consecutive numbers. Each group stores its lowest value and its step size, and every weight becomes a small integer: one of 16 levels at 4 bits, 256 at 8 bits.

```
stored bits per weight = bits + 2 x 16 / 64 = bits + 0.5
```

The four methods differ only in how the rounding is chosen:

1. **Min/max** (`quant.py`): the range is the smallest and largest number in the group.
2. **Range search** (`quant.py`): try tighter ranges and keep the one with the lowest squared error. Clipping one outlier costs a little, but every other weight in the group gets a finer step.
3. **Activation-aware search** (`quant.py`): the same search, but each weight's error is weighted by how large its input usually is on real text. A weight that multiplies a big activation matters more than one that multiplies a near-zero one.
4. **GPTQ** (`gptq.py`): a layer only needs to reproduce its *outputs*, not its weights. GPTQ quantizes one column at a time and, after each one, adjusts the columns it has not reached yet to cancel the error it just made. The adjustment comes from the inverse Hessian of the layer's least-squares objective, built from calibration activations. This is the method from [Frantar et al., 2022](https://arxiv.org/abs/2210.17323), implemented here on the same group-of-64 grid as the other three.

The first three are plain NumPy. GPTQ uses PyTorch for the Cholesky factorization.

## The memory math

Size in bytes is `parameters x bits / 8`. For a 30B-parameter model:

| Format | Bits per weight | Size |
|---|---|---|
| 16-bit original | 16 | 60 GB |
| 8-bit, groups of 64 | 8.5 | 31.9 GB |
| 4-bit, groups of 64 | 4.5 | 16.9 GB |

So a 30B model that needs a server at 16 bits fits on a 32 GB laptop at 4 bits.

## Run it

```bash
pip install -r requirements.txt

python quant.py                                   # quick self-test on random weights
python run.py --model Qwen/Qwen3-0.6B --save gptq-4
python plot.py qwen3-0.6b
```

Both books are included in `data/`. The full run takes about 30 minutes on an Apple-silicon laptop; GPTQ is most of that. `--methods minmax search` skips the two methods that need calibration data.

## What was measured, and what was not

- Every large 2-D table is quantized: all 196 linear layers and the token embedding (which is also the output layer). Norm weights stay at 16 bits. That covers 595.98M of the 596.05M parameters.
- Calibration text (48 x 512 tokens from *The Adventures of Sherlock Holmes*) is a different book from the evaluation text, so GPTQ never sees what it is scored on.
- The embedding has no input activations, so in the activation-aware and GPTQ rows it uses plain range search.
- Hessians come from one pass through the full-precision model. The original GPTQ re-collects them layer by layer after quantizing earlier layers, which should help a little more.
- Only Qwen3-0.6B was run. Small models are the hardest case for quantization, so larger models should lose less at the same bit width, but I have not measured that here.
- Perplexity on one book is a narrow test. It ranks the methods reliably; it does not tell you how a quantized model behaves on your task.

## Files

| File | What it does |
|---|---|
| `quant.py` | Group-wise quantize / dequantize, range search, bit packing |
| `gptq.py` | GPTQ on the same grid |
| `run.py` | Loads the model, runs every method, measures perplexity, writes `results/*.json` |
| `plot.py` | The chart above |

## Resume line

Implemented group-wise 3/4/8-bit weight quantization and GPTQ from scratch in NumPy and PyTorch, cutting a 0.6B-parameter LLM's memory by 3.55x with a 7% perplexity increase (versus 41% for naive rounding at the same size).

## Further reading

- [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization), Maarten Grootendorst
- [GPTQ](https://arxiv.org/abs/2210.17323) and [AWQ](https://arxiv.org/abs/2306.00978)

Project idea from Volkan's "5 ML Projects I'd Build If I Was Actually Cracked". Qwen3 is released by Alibaba under Apache 2.0; both books are public domain via Project Gutenberg.
