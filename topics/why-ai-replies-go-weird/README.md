# Why AI Replies Go Weird: Companion Code

Code for the **Why AI Replies Go Weird** topic (`T-why-ai-replies-go-weird`), covering the hidden shell around frozen model weights: missing start tokens, chat templates, shipped generation defaults, and config shape mismatches.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [why-ai-replies-go-weird.pdf](why-ai-replies-go-weird.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/why-ai-replies-go-weird/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=bxzdxS4Gmgg
- **Watch In Code Companion:** https://www.youtube.com/watch?v=DsHAr5fJFyE
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Track 1: Zero-Dependency Python 3 (`< 0.1 s` each)

```bash
python3 -B template_inject.py
python3 -B penalty_flip.py
python3 -B build.py
```

| File | Shown In | What It Demonstrates |
|---|---|---|
| `template_inject.py` | **`In code` video** + Study guide | Shows how chat wrapping inserts control markers `[1, 6, 7, 6]` and how unescaped user input injects fake turn markers |
| `penalty_flip.py` | **`In code` video** + Study guide | Mirrors Hugging Face `logits_process.py` repetition penalty (`score / p` for positive, `score * p` for negative), reproducing the step-6 quote-vs-colon flip |
| `build.py` | **`In code` video** + Study guide | Allocates weight grids from a config dict and catches the exact shape mismatch when `inner` is edited from `4` to `6` |

## Track 2: Real-Model Runs (`real-model/`, `LiquidAI/LFM2.5-230M`)

Requires `pip install -r ../../../requirements-real-model.txt`:

```bash
cd real-model
python3 next.py "The capital of France is"
python3 next.py "The capital of France is" --no-bos
python3 same.py "What is the capital of France? Answer in one sentence."
python3 surround.py
python3 defaults.py
python3 penalty.py
python3 wrongsize.py
```

*(Note: `next.py` and `same.py` also work with zero CLI arguments using their chapter defaults. `surround.py` loads only the tokenizer via `load.py`.)*

| File | Shown In | What It Measures on `LFM2.5-230M` |
|---|---|---|
| `next.py` | **`In code` video** + Study guide | Complete 22-line script contrasting `add_special_tokens=True` vs. `--no-bos` (dropping the start token breaks `' Paris'`) |
| `same.py` | Study guide | Runs the exact same question raw vs. wrapped in the chat template |
| `surround.py` | **`In code` video** + Study guide | Prints the hidden control token IDs inserted by `tok.apply_chat_template(...)` |
| `defaults.py` | Study guide | Prints shipped defaults loaded from `generation_config.json` (`temperature`, `repetition_penalty`, `top_k`) |
| `penalty.py` | Study guide | Reproduces the real step-6 divergence caused by `LFM2.5-230M`'s shipped `repetition_penalty=1.05` |
| `wrongsize.py` | **`In code` video** + Study guide | Modifies `AutoConfig` hidden width and triggers PyTorch's real load-time `RuntimeError` shape mismatch |

## Track 3: Data-Gathering & Verification Probes (`probes/`)

| File | What It Gathers |
|---|---|
| `probes/config.py` | Dumps the key architecture fields from `model.config` |
| `probes/paris_rank.py` | Computes exact probability and rank of `' Paris'` (ID `5242`) with vs. without the BOS token |
| `probes/sample.py` | Compares greedy, shipped, and hot slogan runs before overriding `repetition_penalty` |
| `probes/recompute.py` | Traces step-6 raw vs. penalized candidate scores behind the quote-vs-colon flip |
