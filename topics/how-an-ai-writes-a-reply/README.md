# How an AI Writes a Reply: Companion Code

Code for the **How an AI Writes a Reply** topic (`T-how-an-ai-writes-a-reply`), including every script walked through in the **`In code`** companion video (`2:32`) and the real `LiquidAI/LFM2.5-230M` runs behind the study guide.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [how-an-ai-writes-a-reply.pdf](how-an-ai-writes-a-reply.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/how-an-ai-writes-a-reply/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=plLLBq09NQY
- **Watch In Code Companion:** https://www.youtube.com/watch?v=X3k9aeX1J5Y
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Track 1: Zero-Dependency Python 3 (`< 0.1 s` each)

Run directly from this directory with Python 3 only (no `pip install`, no downloads):

```bash
python3 -B tokens.py
python3 -B softmax.py
python3 -B pick.py
python3 -B temp.py
python3 -B reply_loop.py
python3 -B overflow_check.py
```

| File | Shown In | What It Demonstrates |
|---|---|---|
| `tokens.py` | Study guide | Longest-piece toy tokenizer with automatic `<start>` token on `"The capital of France is"` and `" Parisian"` |
| `softmax.py` | Study guide | Turns scores `[2.0, 1.0, -1.0]` into probabilities (`70.5%`, `25.9%`, `3.5%`) and verifies `+10` shift invariance |
| `pick.py` | Study guide | Compares deterministic greedy picking against seeded weighted random draws over 1,000 samples |
| `temp.py` | **`In code` video** + Study guide | Scales scores by `T = 0.1`, `1.0`, and `2.0`, concentrating probability mass without changing rank order |
| `reply_loop.py` | **`In code` video** + Study guide | Complete 47-line plain-Python next-token generation loop stopping on `STOP_ID = 7` |
| `overflow_check.py` | **`In code` video** + Study guide | Triggers naive `math.exp(21.0 / 0.02)` `OverflowError` and fixes it with max-shifted softmax |

## Track 2: Real-Model Runs (`real-model/`, `LiquidAI/LFM2.5-230M`)

Requires `pip install -r ../../../requirements-real-model.txt` (~460 MB model download on first run):

```bash
cd real-model
python3 ids.py
python3 scores.py
python3 probs.py
python3 mass.py "The capital of France is"
python3 loop.py "What is the capital of France? Answer in one sentence."
python3 sample2.py hot 0
python3 firststep.py
```

*(Note: `mass.py`, `loop.py`, and `sample2.py` also work with zero CLI arguments using their chapter defaults.)*

| File | Shown In | What It Measures on `LFM2.5-230M` |
|---|---|---|
| `ids.py` | Study guide | Real 65,536-token vocabulary IDs for `"The capital of France is"` and `" Parisian"` |
| `scores.py` | Study guide | Runs the same prompt twice to verify deterministic raw logits |
| `probs.py` | Study guide | Real `torch.softmax` top-5 probabilities (`' Paris'` at `95.2%`) |
| `mass.py` | Study guide | Compares sharp factual probability mass vs. flat open-ended prompt probability mass |
| `loop.py` | **`In code` video** + Study guide | Real 40-step PyTorch greedy generation loop stopping on `<\|im_end\|>` (ID `7`) |
| `sample2.py` | Study guide | Compares `greedy`, `shipped`, and `hot` (`T=1.0`) slogan generation with repetition penalty isolated |
| `firststep.py` | Study guide | Step-0 top-k probability shift across temperatures (`0.3`, `1.0`, `2.0`) |

## Track 3: Data-Gathering & Verification Probes (`probes/`)

Reproduces the detailed measurements recorded in the research ledger:

| File | What It Gathers |
|---|---|
| `probes/exact.py` | Bit-exact logit determinism check on repeated forward passes |
| `probes/timing.py` | Per-step wall-clock timing of the uncached recompute loop |
| `probes/loopids.py` | Records exact generated token IDs across every step of the reply loop |
| `probes/dist.py` | Records per-step raw vs. processed top-4 distributions for greedy, shipped, and hot slogan runs |
| `probes/pieces.py` | Inspects real BPE subword pieces on tricky strings (`huggingface_hub` / tokenizer only) |
| `probes/gen.py` | Verifies `model.generate()` greedy parity against the manual loop |
