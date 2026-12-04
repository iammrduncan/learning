# Looped Models: Companion Code & CPU Training Pipelines

Code for the **Looped Models** topic (`T-looped-models`), including **all 8 scripts** walked through in the two-part **`In code`** companion video (`5:09`: Part 1 `M10` and Part 2 `M11`) and the **4 from-scratch pure-Python CPU Transformer training pipelines** behind the topic's experiments.

Every script in this folder runs on **Python 3 standard library only**: no PyTorch, no NumPy, no GPU, and no model weight downloads. All random seeds are fixed, so every accuracy, loss, activation norm, gradient-check error, and byte count reproduces identically on any laptop.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [looped-models.pdf](looped-models.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/looped-models/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=zmgOHKlOelI
- **Watch In Code Companion:** https://www.youtube.com/watch?v=IioUTjl29Sw
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Quickstart

Keep all eight `.py` files in this directory because `loop_failure.py`, `bptt_tradeoff.py`, and `retrofit_existing.py` import the shared Transformer and Adam training engine from `stacked_vs_looped.py`.

Run the four instant mechanics & serving scripts (`< 1 s` total):

```bash
python3 -B hop_loop.py
python3 -B kv_compare.py
python3 -B kv_cache_tradeoff.py
python3 -B engine_kv_remap.py
```

Run all eight scripts including the four CPU Transformer training pipelines (~3.5 minutes total on one CPU core):

```bash
for f in hop_loop.py kv_compare.py kv_cache_tradeoff.py engine_kv_remap.py \
         stacked_vs_looped.py loop_failure.py bptt_tradeoff.py retrofit_existing.py; do
  echo "=== $f ==="
  python3 -B "$f"
done
```

## Script Summary

| Filename | Category | Shown In | What It Trains or Tests | Approx. CPU Time | Verified SHA-256 Prefix |
|---|---|---|---|---:|---|
| `stacked_vs_looped.py` | **CPU Training Pipeline** | **`In code` Pt 1 (`M10`)** | Trains six 608-to-4,304-param Transformers (`1x1`..`1x8` looped vs. `4x1`/`8x1` stacked) on 10-node hop-distance chains | ~64 s | `f45c89f0` |
| `bptt_tradeoff.py` | **CPU Training Pipeline** | **`In code` Pt 2 (`M11`)** | Models BPTT activation VRAM (`R=1..8`) and trains `Looped 1x6` under Full BPTT, fixed Truncated BPTT, and randomized-depth Truncated BPTT | ~63 s | `5c939cd6` |
| `retrofit_existing.py` | **CPU Training Pipeline** | **`In code` Pt 2 (`M11`)** | Pretrains a `Stacked 4x1` checkpoint on 12-node chains (`1..8` hops) and compares four `+25%` continued-uptraining retrofit recipes | ~49 s | `077a0ba5` |
| `loop_failure.py` | **CPU Training + Probes** | **`In code` Pt 1 (`M10`)** | Trains `Looped 1x4` and `Stacked 4x1` via `stacked_vs_looped.py`, then reproduces norm explosion, zero-shot retrofit drift, and over-looping decay | ~34 s | `0a5c2d80` |
| `hop_loop.py` | Mechanics | **`In code` Pt 1 (`M10`)** | Steps one 4x4 weight grid (16 weights) through a 3-hop clue chain to separate stored weights from loop passes | < 0.1 s | `3c034961` |
| `kv_compare.py` | Mechanics | **`In code` Pt 1 (`M10`)** | Calculates BF16 KV-cache budgets for Inkling 2 Mini (5:1 SWA) and GLM-5.4 (reused sparse KV + 128-token local window) | < 0.1 s | `9516e53a` |
| `kv_cache_tradeoff.py` | Mechanics | **`In code` Pt 1 (`M10`)** | Allocates live 2-byte `array('H')` weight & KV buffers and models 24-effective-layer `d=2048` HBM vs. SRAM decode bandwidth | < 0.1 s | `b5f04b82` |
| `engine_kv_remap.py` | Serving Engine | **`In code` Pt 2 (`M11`)** | Reproduces `kv[phys]` overwrite corruption (`89.98` vs. `15.00`) vs. decoupled `kv[slot]` (`24 -> 48`) and GLM-5.4 hybrid ring | < 0.1 s | `a31aff92` |

---

## Part 1: Real CPU Transformer Training Pipelines

These four scripts build and train Pre-RMSNorm + graph-masked QKV self-attention + ReLU feed-forward Transformers (`d = 8`, `d_ff = 16`) from scratch in plain Python using exact analytical backpropagation (verified against numerical finite differences at `eps = 1e-6` before training starts) and Adam with cosine learning-rate decay and gradient clipping (`1.0`).

### `stacked_vs_looped.py` (~64 s)

Trains six models for 450 Adam steps (batch size 12) on 300 synthetic 10-node chains and evaluates them on 120 unseen test chains (hop distances `1..6`, random chance `16.7%`).

- Analytical gradient check passes at `max_err = 4.28e-10`.
- Holding weights fixed at `608` parameters (`1,216 B` at 2 bytes/param), unseen test accuracy rises with loop depth: `33.3%` (`1x1`), `50.0%` (`1x2`), `83.3%` (`1x4`), and `100.0%` (`1x8`).
- `Looped 1x8` (`608` params) ties `Stacked 8x1` (`4,304` params, `7.1x` more total weights and `8.0x` more block weights) at `100.0%` accuracy, identical `4,528 MAC/tok`, and nearly identical CPU latency.

### `bptt_tradeoff.py` (~63 s)

Demonstrates why weight sharing shrinks parameter memory without shrinking training activation memory, and why fixed-depth Truncated BPTT stalls prelude layers unless paired with randomized depth sampling.

- Analytical gradients match finite differences to `2.91e-10` (Full BPTT) and `2.39e-10` (Truncated BPTT, with `grad(W_in) = 0.0`).
- **Part 1 (Activation VRAM at `d=2048, seq=4K`):** Full BPTT grows `5.2x` (`2.44 GB -> 12.70 GB` across `R = 1..8`); Truncated BPTT caps flat (`3.42 GB` at `k_grad = 2`); boundary checkpointing stays `0.41 GB` to `1.12 GB`.
- **Part 2 (`Looped 1x6` training, 450 steps):** Full BPTT hits `100.0%` (`12,096 B`, `g(Win) = 0.826`); fixed Truncated BPTT strands `W_in` (`g(Win) = 0.000`, dropping `Acc@6` to `54.2%` / `29.2%`); randomized depth (`k in 2..6`) + `trunc = 2` restores `g(Win) = 0.469` and recovers `100.0%` while capping activations `3x` smaller (`4,032 B`).
- **Part 3 (Extrapolation `k = 1..24`):** Randomized depth + `trunc = 2` holds `83.3%` at `k = 16` and `66.7%` at `k = 24`.

### `retrofit_existing.py` (~49 s)

Pretrains a standard `Stacked 4x1` Transformer (`1` prelude + `2` core + `1` coda = `2,208` params, 400 steps on 400 12-node chains with `1..8` hops; `100%` on `1..4` hops, capped at `25%` on `5..8` hops -> `62.5%` overall), converts it into a 10-logical-layer looped model (`1 + 2x4 + 1`), and runs `+100` uptraining steps (`+25%` compute) across four recipes:

- Analytical gradient check across backbone, cross-pass gates, and rank-2 LoRA adapters passes at `max_err = 2.69e-10`.
- `Naive Open (g = 1.0, r = 0)`: `3.3x` step-0 norm jump (`7.10 -> 23.55`), stalls at `62.5%`.
- `Closed Gate (g = 0.0, r = 0)`: exact step-0 identity (`7.10`), climbs to `87.5%`.
- `Closed+LoRA (g = 0.0, r = 2)` (`+120` params, `26.4x` fewer than stacking 6 new blocks): exact step-0 identity, hits `100.0%` (`160/160` unseen chains).
- `Looped Scratch (100 steps)`: lags at `50.0%` at equal compute.

### `loop_failure.py` (~34 s)

Trains `Looped 1x4` and `Stacked 4x1` via `stacked_vs_looped.py` and reproduces three controlled failure modes:

1. **Un-normalized residual loop (RMSNorm off):** Goal activation norm explodes from `1.34` (`k=1`) to `366.12` (`k=12`, `0.0%` accuracy) and `34,396.59` (`k=20`).
2. **Zero-shot retrofit of `Stacked 4x1`:** Naive `4x` looping drives coda-entering norm `2.8x` (`8.06 -> 22.47`); a `0.05` gate holds it to `8.78`.
3. **Over-looping past training depth (RMSNorm on):** Pushing `k = 4` (`83.3%`, norm `7.33`) to `k = 24` drifts norm `6.2x` (`45.57`) and drops accuracy to `52.5%`.

*Scope note: All four training scripts run controlled 8-wide single-head graph-masked Transformers on synthetic chains to isolate sequential depth, gradient truncation, and step-0 identity without vocabulary memorization shortcuts. They verify architectural mechanisms rather than frontier LLM benchmarks.*

---

## Part 2: Instant Mechanics & Serving-Engine Scripts (`< 0.1 s` each)

- **`hop_loop.py`:** One 4×4 matrix (`16` weights) solves a 3-hop chain across 3 passes (`48` ops vs. `48` weights for 3 stacked grids).
- **`kv_compare.py`:** Exact BF16 KV-cache totals from published Nov 2026 specs: Inkling 2 Mini (`1.16 GiB` @ 32K, `4.16 GiB` @ 128K, `32.16 GiB` @ 1M via 5:1 SWA vs. `192 GiB` naive full KV) and GLM-5.4 (Pass-2 global KV reuse + 128-token local window).
- **`kv_cache_tradeoff.py`:** Live 2-byte `array('H')` allocations + controlled 24-effective-layer `d=2048` HBM vs. SRAM decode traffic model.
- **`engine_kv_remap.py`:** Physical-to-logical slot decoupling (`24` physical layers -> `48` logical KV slots), reproducing naive `kv[phys]` overwrite error (`89.98` vs. true `15.00`) and fixing it (`0.00` error), plus GLM-5.4 read-only global + 128-slot ring mode.

---

## Checksum Verification

Verify exact parity with the audited runs recorded in `topics/looped-models/research.md`:

```bash
sha256sum -c <<'EOF'
3c034961609adc285fb313107644e99d8ab6b56ffa2fbb10b80067b409a855d0  hop_loop.py
9516e53ac413a96d8198a5d998de961f0ddab1cb2eb8156e0b655d3133aff55a  kv_compare.py
b5f04b82741a528f019360391c609b358be0e73fcfe63d1333bc333bf47acc15  kv_cache_tradeoff.py
f45c89f04fa1a72714cdddce498b340347cb8a7df4245101b2f6826d3af377dc  stacked_vs_looped.py
0a5c2d809ab9014c80e5b1356e293569375a4173ae43b3dfc806117e4c4e1509  loop_failure.py
a31aff921f77a784556535b1a76d1b5d9d237cabdc65c624e99116b7f96aae52  engine_kv_remap.py
5c939cd6228972193799d6ac3cdb0d2dbccebcfb98788320847b21c0e60ef48a  bptt_tradeoff.py
077a0ba5c0e48ca1a4801011c3c0b6c34a30dd6883209eb3f93adfb635018108  retrofit_existing.py
EOF
```
