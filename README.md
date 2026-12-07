# Custom Silicon Book: Learning Materials & Companion Code

Reading guides, study notes, printable PDFs, and runnable code for every standalone topic, **`In code` video**, CPU training experiment, and real-model measurement in the **Custom Silicon Book** series on [Hackers in the Loop](https://hackersintheloop.org/learn/).

Questions, bug reports, or want to share what you built? Join the **[Hackers in the Loop Discord](https://discord.gg/3Qs2uejUf9)**.

## What Is Inside Every Topic Folder

Every folder under `topics/<slug>/` gives you both the reading edition and the runnable code in one place:

- **`reading.md`:** Full standalone reading guide (plain-language walkthrough plus optional **In code** sections).
- **`notes.md`:** Structured study notes: core question, takeaways, video chapter timestamps, lesson summaries, and glossary.
- **`<slug>.pdf`:** Designed printable Washed Guide PDF.
- **Track 1 (`*.py`, 49 scripts):** Pure Python 3 standard library only. Zero `pip install`, zero GPU, zero weight downloads. Includes 45 instant mechanics demos (`< 0.1 s` each) plus **4 complete from-scratch CPU Transformer training pipelines** in [`topics/looped-models/`](topics/looped-models/README.md) (~34 to 64 s each on one CPU core, hand-coded analytical backpropagation verified to `< 5e-10`).
- **Track 2 (`real-model/` and `live-jupyter/`, 54 scripts):** 51 real PyTorch and Hugging Face runs on [`LiquidAI/LFM2.5-230M`](https://huggingface.co/LiquidAI/LFM2.5-230M) pinned to revision `40cb2ad3b3044d5a41eee083a6103c8b523afa45` (~460 MB in `bfloat16`, runs on a laptop CPU or GPU) for Topics 1 through 7, plus 3 live JupyterLab, NumPy, Matplotlib, and `marimo` scripts in [`topics/jupyter/live-jupyter/`](topics/jupyter/README.md) for Topic 9.
- **Track 3 (`probes/`, 40 scripts):** The data-gathering, timing, 21-prompt precision sweep, bit-rounding proof, and diagnostic probes used to measure the empirical numbers cited across Topics 1 through 7.
- **Hands-on workshop notebooks (`notebooks/`):** Interactive `.ipynb` starter and solution notebooks, `training_runs.csv`, and `helpers.py` inside [`topics/jupyter/notebooks/`](topics/jupyter/README.md) for practicing JupyterLab cell by cell.

---

## Quickstart

### 1. Run Track 1 right now (zero dependencies, ~1 to 2 seconds)

Requires Python 3.10+ only:

```bash
python3 -B verify_all.py
```

This syntax-checks all `160` Python files in the repository, runs all `45` fast pure-Python scripts across all 9 topics, verifies the audited SHA-256 hashes for `looped-models` and `jupyter`, and validates all `.ipynb` workshop notebooks (`nbformat 4.5` schema + code-cell compile).

### 2. Run the CPU Transformer training pipelines (~3.5 minutes on 1 core)

Still zero dependencies (pure Python 3 stdlib, deterministic seeds):

```bash
python3 -B verify_all.py --with-training
```

Or run a single training script directly:

```bash
cd topics/looped-models
python3 -B stacked_vs_looped.py   # Trains 6 looped vs. stacked Transformers (~64 s)
python3 -B bptt_tradeoff.py       # Full BPTT vs. Truncated BPTT + random depth (~63 s)
python3 -B retrofit_existing.py   # Retrofits a pretrained 4-layer model 4 ways (~49 s)
python3 -B loop_failure.py        # Reproduces norm blowup, retrofit shock & over-looping (~34 s)
```

### 3. Run Track 2 & Track 3 on `LiquidAI/LFM2.5-230M` (optional)

Create a virtual environment and install PyTorch + Transformers:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-real-model.txt
```

Then run any script from its folder (the local `load.py` shim loads the pinned model lazily via [`shared/load_lfm25.py`](shared/load_lfm25.py)):

```bash
cd topics/how-an-ai-writes-a-reply/real-model
python3 loop.py
```

Note: Two header-only scripts ([`size.py`](topics/size-vs-accuracy/real-model/size.py) and [`labels.py`](topics/how-ai-knows-what-words-mean/probes/labels.py)) need only `huggingface_hub`, and three dtype-check scripts ([`ruler.py`](topics/size-vs-accuracy/real-model/ruler.py), [`two16.py`](topics/bfloat16-vs-float16/real-model/two16.py), and [`roundcheck.py`](topics/size-vs-accuracy/probes/roundcheck.py)) need only `torch` without downloading model weights.

### 4. Launch the Jupyter hands-on workshop (Topic 9, optional)

Install the JupyterLab stack into a virtual environment and open the guided starter and solution notebooks (`01_starter_blank_lab.ipynb`, `02_training_run_analyzer.ipynb`, `training_runs.csv`, and `helpers.py`):

```bash
cd topics/jupyter
python3 -m venv .venv
source .venv/bin/activate
pip install -r live-jupyter/requirements-jupyter.txt
python -m ipykernel install --user --name ai-lab --display-name "Python (ai-lab)"
jupyter lab notebooks
```

---

## Topics Index

Topics are independent and can be studied in any order. The numbering below is the recommended sequence if you are starting from zero:

| # | Topic | Read & Download | Code Tracks (`T1 / T2 / T3`) | Highlights |
|---:|---|---|---:|---|
| 1 | [How an AI Writes a Reply](topics/how-an-ai-writes-a-reply/README.md) | [Read](topics/how-an-ai-writes-a-reply/reading.md) · [Notes](topics/how-an-ai-writes-a-reply/notes.md) · [PDF](topics/how-an-ai-writes-a-reply/how-an-ai-writes-a-reply.pdf) | `6 / 7 / 6` | Tokenization, softmax, temperature, overflow trap, full greedy & sampled reply loops |
| 2 | [Why AI Replies Go Weird](topics/why-ai-replies-go-weird/README.md) | [Read](topics/why-ai-replies-go-weird/reading.md) · [Notes](topics/why-ai-replies-go-weird/notes.md) · [PDF](topics/why-ai-replies-go-weird/why-ai-replies-go-weird.pdf) | `3 / 6 / 4` | Missing BOS token, chat-template injection, shipped repetition penalty flip, config shape crashes |
| 3 | [How AI Knows What Words Mean](topics/how-ai-knows-what-words-mean/README.md) | [Read](topics/how-ai-knows-what-words-mean/reading.md) · [Notes](topics/how-ai-knows-what-words-mean/notes.md) · [PDF](topics/how-ai-knows-what-words-mean/how-ai-knows-what-words-mean.pdf) | `6 / 13 / 7` | Embeddings, dot-product votes, `x @ W.T`, batching independence, silent square-matrix transpose bug |
| 4 | [Inside an AI Model](topics/inside-an-ai-model/README.md) | [Read](topics/inside-an-ai-model/reading.md) · [Notes](topics/inside-an-ai-model/notes.md) · [PDF](topics/inside-an-ai-model/inside-an-ai-model.pdf) | `6 / 9 / 4` | 3D tensor axes, wrong-axis slice bugs, tied-weight `state_dict` double-counting, frozen weights vs. activations |
| 5 | [How the KV Cache Works](topics/how-the-kv-cache-works/README.md) | [Read](topics/how-the-kv-cache-works/reading.md) · [Notes](topics/how-the-kv-cache-works/notes.md) · [PDF](topics/how-the-kv-cache-works/how-the-kv-cache-works.pdf) | `4 / 3 / 3` | Recompute vs. cached decode (`3,360 -> 84` tokens), hybrid conv/attention state, stale-cache corruption |
| 6 | [Size vs. Accuracy](topics/size-vs-accuracy/README.md) | [Read](topics/size-vs-accuracy/reading.md) · [Notes](topics/size-vs-accuracy/notes.md) · [PDF](topics/size-vs-accuracy/size-vs-accuracy.pdf) | `7 / 9 / 13` | Floating-point spacing, `bf16` accumulator stall, safetensors byte audit, naive vs. grouped 1-byte scales |
| 7 | [bfloat16 vs. float16](topics/bfloat16-vs-float16/README.md) | [Read](topics/bfloat16-vs-float16/reading.md) · [Notes](topics/bfloat16-vs-float16/notes.md) · [PDF](topics/bfloat16-vs-float16/bfloat16-vs-float16.pdf) | `4 / 4 / 3` | 16-bit bit-splitting, `float16` gradient underflow/overflow cliff, 21-prompt `bf16` vs. `fp16` sweep |
| 8 | [Looped Models](topics/looped-models/README.md) | [Read](topics/looped-models/reading.md) · [Notes](topics/looped-models/notes.md) · [PDF](topics/looped-models/looped-models.pdf) | **`8 / 0 / 0`** *(4 mechanics + 4 CPU training)* | **Full CPU Transformer training pipelines** (stacked vs. looped, BPTT truncation, 4 retrofit recipes) + Inkling 2 Mini / GLM-5.4 KV budgets & serving-engine slot remapping |
| 9 | [Jupyter](topics/jupyter/README.md) | [Read](topics/jupyter/reading.md) · [Notes](topics/jupyter/notes.md) · [PDF](topics/jupyter/jupyter.pdf) | **`5 / 3 / 0`** *(+ 2 notebooks & `helpers.py`)* | **Hands-on JupyterLab workshop** (starter & 5-cell Training Run Analyzer notebooks, `training_runs.csv`, `%autoreload 2` helpers) + live `ipykernel`/`nbstripout`/`jupytext`/`marimo` & 5 stdlib mechanics scripts |
| | **Total** | **9 Reading Guides + 9 Study Notes + 9 PDFs** | **49 / 54 / 40 (`143` scripts) + 2 notebooks** | + `notebooks/helpers.py`, `shared/load_lfm25.py`, `load.py` shims, and `verify_all.py` (`160` `.py` files checked) |

---

## Repository Layout

```text
.
├── README.md
├── requirements-real-model.txt      # Optional deps for Track 2 & Track 3 (Topics 1-7)
├── verify_all.py                    # Zero-dependency syntax, Track 1, SHA-256 & notebook runner
├── shared/
│   └── load_lfm25.py                # Single pinned lazy loader for LiquidAI/LFM2.5-230M
└── topics/
    └── <slug>/
        ├── README.md                # Topic guide + script quickstart
        ├── reading.md               # Full standalone reading guide
        ├── notes.md                 # Structured study notes & glossary
        ├── <slug>.pdf               # Printable Washed Guide PDF
        ├── *.py                     # Track 1: zero-dependency Python 3 scripts
        ├── notebooks/               # Hands-on .ipynb labs, CSV data & helpers (Topic 9)
        ├── live-jupyter/            # Track 2: live JupyterLab/marimo verification scripts (Topic 9)
        ├── real-model/              # Track 2: LiquidAI/LFM2.5-230M scripts (Topics 1-7)
        └── probes/                  # Track 3: data-gathering & verification probes (Topics 1-7)
```

Inside `topics/looped-models/`, all 8 scripts live directly at the topic root because `loop_failure.py`, `bptt_tradeoff.py`, and `retrofit_existing.py` import the shared Transformer and Adam training code from `stacked_vs_looped.py`.

---

## Reproducibility & Provenance Notes

- **Pinned real model (Topics 1 through 7):** `LiquidAI/LFM2.5-230M` at commit `40cb2ad3b3044d5a41eee083a6103c8b523afa45` (`torch.bfloat16` by default). Original empirical measurements were recorded on Apple M4 Pro CPU (`Python 3.12`, PyTorch, Transformers `5.x`). Minor floating-point differences in the last decimal place or wall-clock timings are normal across different CPUs/GPUs.
- **Deterministic pure-Python runs (all 9 topics):** All 49 Track 1 scripts use fixed random seeds and Python 3 stdlib only, reproducing exact numbers byte-for-byte on any OS.
- **Hands-on Jupyter stack (Topic 9):** Both workshop notebooks (`nbformat 4.5`, outputs stripped) and all 3 `live-jupyter/` scripts were verified live against `jupyterlab 4.6.7`, `ipykernel 7.4.0`, `nbformat 5.11.1`, `nbclient 0.11.0`, `numpy 2.5.5`, `matplotlib 3.11.2`, `nbstripout 0.9.2`, `jupytext 1.19.7`, and `marimo 0.26.1`.
- **One explicitly unverified probe:** [`topics/size-vs-accuracy/probes/naive_one_byte_lfm.py`](topics/size-vs-accuracy/probes/naive_one_byte_lfm.py) is marked `pending_local_model_run` (syntax-checked only; its output is not cited in any video or chapter). Every other script in this repository corresponds to verified runs recorded in the topic research ledgers.

---

## Community

- **Website & Videos:** [hackersintheloop.org/learn/](https://hackersintheloop.org/learn/)
- **Discord:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9) to ask questions, compare local runs, and discuss upcoming topics.
