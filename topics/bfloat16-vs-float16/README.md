# bfloat16 vs. float16: Companion Code

Code for the **bfloat16 vs. float16** topic (`T-bfloat16-vs-float16`), explaining why modern AI models standardize on `bfloat16` even though `float16` has 8x finer step spacing and matched 21 of 21 greedy replies on `LFM2.5-230M`.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [bfloat16-vs-float16.pdf](bfloat16-vs-float16.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/bfloat16-vs-float16/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=oVCFoFab_FM
- **Watch In Code Companion:** https://www.youtube.com/watch?v=i3Dg3yAOHzk
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Track 1: Zero-Dependency Python 3 (`< 0.1 s` each)

```bash
python3 -B bits.py
python3 -B split.py
python3 -B tiny.py
python3 -B grad_cliff.py
```

| File | Shown In | What It Demonstrates |
|---|---|---|
| `bits.py` | **`In code` video** + Study guide | Decodes the raw 16-bit `bfloat16` pattern `1011110100000001` into sign, 8-bit exponent, 7-bit fraction, and exact value |
| `split.py` | **`In code` video** + Study guide | Derives step near `1` (`1/1024` vs. `1/128`) and finite ceiling (`65,504` vs. `3.39e38`) from `(e, f)` bit counts |
| `tiny.py` | Study guide | Halves `1.0` in IEEE `float16` via `struct` until it hits `0`, exposing `5.96e-8` floor and `1e-8 -> 0` underflow |
| `grad_cliff.py` | Study guide | Reproduces the `float16` loss-scaling trap: `1e-8` vanishes unscaled, scaling `x1,000` saves `1e-8` but overflows `100.0 -> inf`, while unscaled `bfloat16` holds both |

## Track 2: Real-Model Runs (`real-model/`, `LiquidAI/LFM2.5-230M`)

Requires `pip install -r ../../../requirements-real-model.txt` (note: `two16.py` needs only `torch` with no weight download):

```bash
cd real-model
python3 two16.py
python3 bits16.py
python3 run16.py
python3 tiny16.py
```

| File | Shown In | Deps | What It Measures |
|---|---|---|---|
| `two16.py` | Study guide | `torch` only | Stores `21.0286` and `70,000` in `bfloat16` vs. `float16` (`70,000 -> inf` in `float16`) |
| `bits16.py` | **`In code` video** + Study guide | `LFM2.5-230M` | Reads the raw 16 bits in memory of `embed_tokens.weight[5242, 0]` (`' Paris'`) |
| `run16.py` | Study guide | `LFM2.5-230M` | Loads `LFM2.5-230M` in `float16` vs. `bfloat16` and compares logits and replies |
| `tiny16.py` | Study guide | `LFM2.5-230M` | Counts real `LFM2.5-230M` weights that underflow to zero when cast to `float16` |

## Track 3: Data-Gathering & Verification Probes (`probes/`)

| File | What It Gathers |
|---|---|
| `probes/f16all.py` | Sweeps max finite activation magnitudes across all layers in `float16` to check overflow headroom |
| `probes/formats.py` | Loads `LFM2.5-230M` in `bfloat16`, `float16`, and `float32` side by side on 5 core prompts |
| `probes/search.py` | Full 21-prompt greedy comparison across `bfloat16`, `float16`, and `float32` behind the "matched 21 of 21 replies" headline |
