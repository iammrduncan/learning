# How AI Knows What Words Mean: Companion Code

Code for the **How AI Knows What Words Mean** topic (`T-how-ai-knows-what-words-mean`), covering embeddings, dot products, matrix projections, why PyTorch uses `x @ W.T`, and the silent square-matrix transpose bug.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [how-ai-knows-what-words-mean.pdf](how-ai-knows-what-words-mean.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/how-ai-knows-what-words-mean/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=6vwvsVmgwtc
- **Watch In Code Companion:** https://www.youtube.com/watch?v=3ss_6cK7FIo
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Track 1: Zero-Dependency Python 3 (`< 0.1 s` each)

```bash
python3 -B row_lookup.py
python3 -B text_vs_meaning.py
python3 -B vote_dot.py
python3 -B grid_projection.py
python3 -B count_ops.py
python3 -B matmul_shapes.py
```

| File | Shown In | What It Demonstrates |
|---|---|---|
| `row_lookup.py` | Study guide | Looks up a token's number list by integer ID (`table[id]`) |
| `text_vs_meaning.py` | Study guide | Contrasts literal string matching (`"doctor" == "physician"` is `False`) with vector closeness |
| `vote_dot.py` | Study guide | Breaks down pairwise multiply-and-add votes in a dot product (aligned, zero, opposite) |
| `grid_projection.py` | Study guide | Matrix-vector projection: candidate ranking, narrowing (`3 -> 2`), and widening (`3 -> 4`) |
| `count_ops.py` | Study guide | Counts exact multiply-adds across rows, columns, and tokens |
| `matmul_shapes.py` | **`In code` video** + Study guide | Batch independence, `zip()` silent truncation vs. indexed crash, `list_first` vs. `transpose`, and the `2x2` silent square-matrix flip bug |

## Track 2: Real-Model Runs (`real-model/`, `LiquidAI/LFM2.5-230M`)

Requires `pip install -r ../../../requirements-real-model.txt`:

```bash
cd real-model
python3 rows.py
python3 batch.py
python3 match.py
python3 flip.py
```

| File | Shown In | What It Measures on `LFM2.5-230M` |
|---|---|---|
| `embed.py` | Study guide | Verifies `embed_tokens(ids)` equals `table[ids]` bit-for-bit |
| `vector.py` | Study guide | Prints shape `(1024,)` and sample coordinates for `' Paris'` |
| `pairs.py` | Study guide | Normalized embedding closeness for synonyms (`doctor`/`physician`), capitals, and unrelated words |
| `near.py` | Study guide | Finds nearest neighbors across all 65,536 rows of `embed_tokens.weight` |
| `context.py` | Study guide | Shows how contextual layers move the same word's vector apart in different sentences |
| `dot.py` | Study guide | Captures final vector `h` entering `lm_head` and computes `' Paris'`'s score as one dot product |
| `rank.py` | Study guide | Ranks all 65,536 vocab rows against `h` via dot products (`' Paris'` wins #1) |
| `rows.py` | **`In code` video** + Study guide | Verifies `torch.nn.Linear` stores `(out, in)` and `x @ W.T` matches `layer(x)` |
| `project.py` | Study guide | Traces real feed-forward widening (`1024 -> 2560`) and narrowing (`2560 -> 1024`) |
| `batch.py` | **`In code` video** + Study guide | Proves `(2, 6, 1024)` batched matmul matches single-token runs with zero cross-prompt leakage |
| `match.py` | **`In code` video** + Study guide | Triggers real `RuntimeError` on `x @ w1` without `.T`, then succeeds with `x @ w1.T` |
| `flip.py` | **`In code` video** + Study guide | Transposes one square `(1024, 1024)` weight matrix in block 0: runs without error, silently breaks output |
| `work.py` | Study guide | Sums `in_features * out_features` across all 83 `nn.Linear` layers in `LFM2.5-230M` |

## Track 3: Data-Gathering & Verification Probes (`probes/`)

| File | What It Gathers |
|---|---|
| `probes/simprobe.py` | Full closeness probe table behind `pairs.py`, `near.py`, and `context.py` |
| `probes/cosine.py` | Compares raw dot-product ranking against cosine-normalized ranking |
| `probes/flipeach.py` | Flips every square `(1024, 1024)` matrix across the model one by one and measures reply damage |
| `probes/batch32.py` | Float32 batched vs. single-row equivalence check |
| `probes/f32dot.py` | Float32 precision verification of `' Paris'`'s output dot product |
| `probes/checks.py` | Element-wise and forward-hook verification checks across linear layers |
| `probes/labels.py` | Reads `model.safetensors` header directly to census tensor shapes (`huggingface_hub` only, no `torch`) |
