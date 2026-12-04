# Inside an AI Model: Companion Code

Code for the **Inside an AI Model** topic (`T-inside-an-ai-model`), covering 3D tensor axes, dotted parameter paths, tied-weight aliasing, frozen weights vs. temporary activations, and three silent PyTorch bugs.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [inside-an-ai-model.pdf](inside-an-ai-model.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/inside-an-ai-model/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=fZnxfQnZ7Fg
- **Watch In Code Companion:** https://www.youtube.com/watch?v=WSoI1D377yQ
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Track 1: Zero-Dependency Python 3 (`< 0.1 s` each)

```bash
python3 -B nested_shapes.py
python3 -B slice_trap.py
python3 -B block_reach.py
python3 -B alias_count.py
python3 -B scratchpad.py
python3 -B verify_counts.py
```

| File | Shown In | What It Demonstrates |
|---|---|---|
| `nested_shapes.py` | **`In code` video** + Study guide | Reads nested Python lists to name all three axes: `(batch, positions, width)` |
| `slice_trap.py` | Study guide | Slices the wrong axis of a `(2, 3)` batch without raising an error |
| `block_reach.py` | Study guide | Contrasts local conv reach (`self + 2`) against full causal attention reach |
| `alias_count.py` | Study guide | Demonstrates tied-weight aliasing (`state_dict` double-counting vs. object identity deduplication) |
| `scratchpad.py` | Study guide | Shows temporary activations scaling with prompt length while stored weights stay fixed |
| `verify_counts.py` | Study guide | Reconciles `LFM2.5-230M`'s `229,693,184` parameters across feed-forward (`47.9%`), embeddings (`29.2%`), and attention (`8.2%`) |

## Track 2: Real-Model Runs (`real-model/`, `LiquidAI/LFM2.5-230M`)

Requires `pip install -r ../../../requirements-real-model.txt`:

```bash
cd real-model
python3 shapes.py
python3 wrong.py
python3 names.py
python3 count.py
python3 readonly.py
python3 activations.py
```

| File | Shown In | What It Measures on `LFM2.5-230M` |
|---|---|---|
| `inside.py` | Study guide | Forward hooks printing tensor shapes across every stage of `LFM2.5-230M` |
| `shapes.py` | **`In code` video** + Study guide | Batches France + Spain prompts (`(2, 6, 1024)` -> logits `(2, 6, 65536)`) |
| `wrong.py` | **`In code` video** + Study guide | Reproduces a silent wrong-axis slice on real batched logits |
| `names.py` | **`In code` video** + Study guide | Prints `132` stored parameter tensor names and shapes via `model.named_parameters()` |
| `params.py` | Study guide | Groups all `229.7M` parameters by block component |
| `count.py` | **`In code` video** + Study guide | Exposes `state_dict()` `296.8M` double-count vs. `parameters()` `229.7M` on tied `embed_tokens`/`lm_head` |
| `stored.py` | Study guide | Proves stored parameters do not change after a forward pass |
| `readonly.py` | **`In code` video** + Study guide | Clones all 132 tensors, runs `model.generate()` 3 times, confirms `torch.equal` on `132/132` tensors |
| `activations.py` | **`In code` video** + Study guide | Sums activation numbers across 125 modules (`1.5M` -> `85.4M` as prompt grows) |

## Track 3: Data-Gathering & Verification Probes (`probes/`)

| File | What It Gathers |
|---|---|
| `probes/m5vals.py` | Captures live intermediate hidden-vector values across blocks |
| `probes/m5vals2.py` | Captures companion JSON/layer statistics across intermediate blocks |
| `probes/names_census.py` | Full 132-line dump of every parameter tensor name, shape, and element count |
| `probes/prec.py` | Verifies parameter and output tensor precision inside `LFM2.5-230M` |
