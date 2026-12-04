# How the KV Cache Works: Companion Code

Code for the **How the KV Cache Works** topic (`T-how-the-kv-cache-works`), covering recompute vs. cached decode (`3,360 -> 84` tokens), hybrid attention/conv state sizing, and the stale-cache session bug.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [how-the-kv-cache-works.pdf](how-the-kv-cache-works.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/how-the-kv-cache-works/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=O4H1uAj3kAM
- **Watch In Code Companion:** https://www.youtube.com/watch?v=EttVD2AXgPc
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Track 1: Zero-Dependency Python 3 (`< 0.1 s` each)

```bash
python3 -B redo.py
python3 -B lookback.py
python3 -B cache_size.py
python3 -B session.py
```

| File | Shown In | What It Demonstrates |
|---|---|---|
| `redo.py` | **`In code` video** + Study guide | Compares resending everything (`25` ops) against keeping cached state (`7` ops) with identical `[3, 1, 4, 8, 6, 2, 4, 8]` output |
| `lookback.py` | **`In code` video** + Study guide | Contrasts growing attention history (`3 -> 7` slots) against a fixed `K=3` conv window (`3` slots forever) |
| `cache_size.py` | Study guide | Computes exact `LFM2.5-230M` attention KV (`12,288 B/tok`) + conv (`49,152 B` fixed) cache footprints at 28 and 10,000 tokens |
| `session.py` | **`In code` video** + Study guide | Reproduces a length-keyed cache leak (`Spain -> Paris`) and fixes it with per-session ID keys |

## Track 2: Real-Model Runs (`real-model/`, `LiquidAI/LFM2.5-230M`)

Requires `pip install -r ../../../requirements-real-model.txt`:

```bash
cd real-model
python3 saved.py
python3 cache.py
python3 stale.py
```

| File | Shown In | What It Measures on `LFM2.5-230M` |
|---|---|---|
| `saved.py` | **`In code` video** + Study guide | 64-step greedy decode: recompute sends `3,360` tokens vs. cached `84` tokens (`40x` fewer) with bit-identical reply |
| `cache.py` | **`In code` video** + Study guide | Prints live `DynamicCache` shapes step by step: attention keys `(1, 8, 21..28, 64)` vs. fixed conv `(1, 1024, 3)` |
| `stale.py` | **`In code` video** + Study guide | Feeds Spain's last token into France's cache, reproducing real `' Paris'` (`95.2%`) corruption on `LFM2.5-230M` |

## Track 3: Data-Gathering & Verification Probes (`probes/`)

| File | What It Gathers |
|---|---|
| `probes/speed.py` | Wall-clock CPU timing for the 64-step recompute vs. cached decode (`~24.2 s` vs. `~19.3 s` on M4 Pro CPU, showing why `40x` fewer tokens does not mean `40x` faster wall-clock time on short CPU prompts) |
| `probes/probs.py` | Exact top-3 probabilities on France, Spain, and the stale-cache cross-contamination run |
| `probes/attn.py` | Eager-attention weight inspection confirming causal look-back masking |
