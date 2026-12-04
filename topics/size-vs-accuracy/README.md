# Size vs. Accuracy: Companion Code

Code for the **Size vs. Accuracy** topic (`T-size-vs-accuracy`), covering bit budgets, floating-point spacing, `bfloat16` accumulation traps, safetensors byte audits, and naive vs. grouped 1-byte quantization.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [size-vs-accuracy.pdf](size-vs-accuracy.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/size-vs-accuracy/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=pC35mk8Wuqo
- **Watch In Code Companion:** https://www.youtube.com/watch?v=lAnC7XlGjYE
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Track 1: Zero-Dependency Python 3 (`< 0.1 s` each)

```bash
python3 -B patterns.py
python3 -B cents.py
python3 -B sig3.py
python3 -B steps3.py
python3 -B total.py
python3 -B tie3.py
python3 -B onebyte.py
```

| File | Shown In | What It Demonstrates |
|---|---|---|
| `patterns.py` | Study guide | Counts bit patterns across 2, 8, and 16 bits (`4`, `256`, `65,536`) |
| `cents.py` | Study guide | Shows why an evenly spaced 16-bit grid either zeroes tiny weights (`0.01` step) or overflows large weights (`0.0001` step) |
| `sig3.py` | Study guide | Keeps 3 significant digits across 18 orders of magnitude (`0.02%` to `0.15%` error) |
| `steps3.py` | Study guide | Prints floating-point step gaps near `1`, `21`, and `1,000` |
| `total.py` | Study guide | Pure-Python `bfloat16` rounding simulator showing `256 + 1 = 256.0` accumulator stall over 1,000 additions |
| `tie3.py` | Study guide | Shows 3-digit rounding turning a clear winner (`A: 1.004`) into a 3-way tie (`1.0`) |
| `onebyte.py` | **`In code` video** + Study guide | Models naive global 1-byte quantization (`512/1,024` weights zeroed, error `0.269`) vs. per-64 grouped scales (`32/1,024` zeroed, error `0.033`) |

## Track 2: Real-Model Runs (`real-model/`, `LiquidAI/LFM2.5-230M`)

Requires `pip install -r ../../../requirements-real-model.txt` (note: `size.py` needs only `huggingface_hub`, and `ruler.py` needs only `torch` with no weight download):

```bash
cd real-model
python3 size.py
python3 twobyte.py
python3 once.py
python3 tie.py
```

| File | Shown In | Deps | What It Measures |
|---|---|---|---|
| `twobytes.py` | Study guide | `LFM2.5-230M` | Verifies stored weight dtype (`torch.bfloat16`, 2 bytes/weight) |
| `spread.py` | Study guide | `LFM2.5-230M` | Measures real weight distribution (median `0.0155`, layer peak `3.89`, output peak `73.0`) |
| `ruler.py` | Study guide | `torch` only | Measures exact `torch.bfloat16` step spacing via `torch.nextafter` |
| `paris.py` | Study guide | `LFM2.5-230M` | Compares `' Paris'`'s logit in `bfloat16` vs. `float32` |
| `twobyte.py` | **`In code` video** + Study guide | `LFM2.5-230M` | Reproduces precision drift when accumulating a running sum inside 2-byte `bfloat16` |
| `once.py` | **`In code` video** + Study guide | `LFM2.5-230M` | Verifies PyTorch accumulates `bfloat16` matmuls in `float32` and rounds only once at output |
| `answers.py` | Study guide | `LFM2.5-230M` | Compares `float32` vs. `bfloat16` greedy replies on `LFM2.5-230M` |
| `tie.py` | **`In code` video** + Study guide | `LFM2.5-230M` | Reproduces a real `bfloat16` tie flipping greedy argmax |
| `size.py` | **`In code` video** + Study guide | `huggingface_hub` only | Parses `model.safetensors` JSON header directly and reconciles `459 MB` (`bf16`) vs. `919 MB` (`fp32`) vs. `230 MB` (1-byte) |

## Track 3: Data-Gathering & Verification Probes (`probes/`)

| File | Deps | What It Gathers |
|---|---|---|
| `probes/roundcheck.py` | `torch` only | Verifies our pure-Python `bf16` rounding rule matches `torch.bfloat16` on `16,797 / 16,797` test values |
| `probes/fewerbits.py` | `LFM2.5-230M` | Sweeps dropping mantissa bits to locate where output quality breaks |
| `probes/spreadprobe.py` | `LFM2.5-230M` | Quantile census of `LFM2.5-230M` weight magnitudes across layers |
| `probes/ranges.py` | `LFM2.5-230M` | Min/max ranges of weights and activations across every block |
| `probes/ties.py` | `LFM2.5-230M` | Finds vocabulary rows where rounded-once `bfloat16` scores tie |
| `probes/tie_gen.py` | `LFM2.5-230M` | Traces the colors-prompt tie inside `model.generate()` |
| `probes/where.py` | `LFM2.5-230M` | Isolates which layer introduces `' Paris'` logit rounding differences |
| `probes/dtypes.py` | `LFM2.5-230M` | Logs the exact tensor dtype flowing between every layer |
| `probes/edges.py` | `LFM2.5-230M` | Edge-case checks (token IDs cast to `bfloat16` and two-byte boundaries) |
| `probes/f32dot.py` | `LFM2.5-230M` | Float32 vs. `bfloat16` dot-product check on `' Paris'` |
| `probes/checks.py` | `torch` only | Numerical checks backing the chapter's comprehension questions |
| `probes/review05.py` | `LFM2.5-230M` | Additional review-pass verification checks |
| `probes/naive_one_byte_lfm.py` | `LFM2.5-230M` (**unverified / `pending_local_model_run`**) | Experimental global 1-byte uniform weight rounding script on `LFM2.5-230M` (syntax-checked only; no output from this script is cited in the videos or chapter) |
