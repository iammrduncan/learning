# Jupyter: Workshop Notebooks & Companion Code

Companion notebooks, dataset, helper module, and all **8 audited Python scripts** for the **Jupyter** hands-on workshop (`T-jupyter`, scenes `M0` through `M10`).

This folder is organized into three parts so you can start coding inside JupyterLab right away or run standalone verification scripts from a terminal:

- **`notebooks/` (Hands-on JupyterLab workshop):** `training_runs.csv` (the 8-run log with blank `val_acc` on `run_07`), `01_starter_blank_lab.ipynb` (guided blank cells for `M2` through `M8`), `02_training_run_analyzer.ipynb` (the complete 5-cell Training Run Analyzer with outputs cleanly stripped for Git), and `helpers.py` (`load_runs`, `clean_runs`, `score_runs`, and `pass_count` for `%autoreload 2` practice).
- **Track 1 (`*.py`, 5 scripts at topic root):** Pure Python 3 standard library only, zero `pip install`, runs in `< 0.1 s` each.
- **Track 2 (`live-jupyter/`, 3 scripts + `requirements-jupyter.txt`):** Full live-stack scripts that execute real `ipykernel`, `numpy`, `matplotlib`, `nbstripout`, `jupytext`, and `marimo` inside a virtual environment.

<!-- BEGIN-STUDY-LINKS -->
## Reading, Study Notes & PDF

- **Full Reading Guide:** [reading.md](reading.md)
- **Study Notes & Glossary:** [notes.md](notes.md)
- **Printable PDF:** [jupyter.pdf](jupyter.pdf)
- **Web Edition:** https://hackersintheloop.org/learn/topics/jupyter/
- **Watch Full Lesson:** https://www.youtube.com/watch?v=j65noN55Gok
- **Discord Community:** [Join Hackers in the Loop](https://discord.gg/3Qs2uejUf9)
<!-- END-STUDY-LINKS -->

## Quickstart: Launch the Hands-On Workshop in JupyterLab

From this folder (`topics/jupyter/`), create an isolated virtual environment, install the Jupyter stack, register the `Python (ai-lab)` kernel, and open `notebooks/`:

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux (.venv\Scripts\activate on Windows)
pip install -r live-jupyter/requirements-jupyter.txt
python -m ipykernel install --user --name ai-lab --display-name "Python (ai-lab)"
jupyter lab notebooks
```

Inside JupyterLab:
1. Open **`notebooks/01_starter_blank_lab.ipynb`** to type each cell from scratch alongside `M2` through `M8`.
2. Open **`notebooks/02_training_run_analyzer.ipynb`** and click **Kernel -> Restart Kernel and Run All Cells** to verify all 5 cells against `notebooks/training_runs.csv` (`8` raw runs, missing `['run_07']`, `7` valid runs, mean `0.807`, winner `run_04` at `0.91`, `4/7` pass at `0.85`, inline Matplotlib chart).
3. Practice `%autoreload 2` by importing **`notebooks/helpers.py`** (`load_runs`, `clean_runs`, `score_runs`, `pass_count`), editing a return string, and re-running the cell without restarting the kernel.

## Track 1: Zero-Dependency Instant Scripts (`< 0.1 s` each)

Requires Python 3.10+ standard library only (no virtual environment or third-party packages):

```bash
for f in kernel_env_check.py hidden_state_trap.py ipynb_anatomy.py \
         wire_protocol_trace.py reactive_dag_check.py; do
  echo "=== $f ==="
  python3 -B "$f"
done
```

## Track 2: Live Jupyter & marimo Verification Scripts (`live-jupyter/`)

With your `.venv` activated (`pip install -r live-jupyter/requirements-jupyter.txt`), run the live stack scripts:

```bash
python3 -B live-jupyter/tutorial_setup_and_interface.py
python3 -B live-jupyter/experiment_analyzer_project.py
```

`live_jupyter_verify.py` imports `make_loss_plot_png` from `ipynb_anatomy.py` at the topic root and creates temporary IPC kernel sockets in its working directory, so run it from `/tmp` with `PYTHONPATH` pointed at this folder:

```bash
TOPIC_DIR="$(pwd)"
(cd /tmp && PYTHONPATH="$TOPIC_DIR" IPYTHONDIR=/tmp/ipython JUPYTER_CONFIG_DIR=/tmp/jup \
  "$TOPIC_DIR/.venv/bin/python" -B "$TOPIC_DIR/live-jupyter/live_jupyter_verify.py")
```

## Files & Scripts Summary

| Path | Track | Scenes | What It Builds or Verifies | Runtime / Env | Verified SHA-256 Prefix |
|---|---|---|---|---|---|
| `notebooks/training_runs.csv` | Workshop | `M4`–`M6` | 8-run experiment log (`run_01`..`run_08`, blank `val_acc` on `run_07`) | CSV data | n/a |
| `notebooks/01_starter_blank_lab.ipynb` | Workshop | `M2`–`M8` | Guided blank starter notebook (`nbformat 4.5`) for typing every workshop step from scratch | JupyterLab | n/a |
| `notebooks/02_training_run_analyzer.ipynb` | Workshop | `M4`–`M6` | Complete 5-cell Training Run Analyzer (plain loops, NumPy mean `0.807`, winner `run_04` `0.91`, `4/7` pass, inline Matplotlib chart; outputs stripped) | JupyterLab (`numpy`, `matplotlib`) | n/a |
| `notebooks/helpers.py` | Workshop | `M8` | Extracted `load_runs`, `clean_runs`, `score_runs`, and `pass_count` helpers for `%autoreload 2` | Python 3 stdlib | n/a |
| `kernel_env_check.py` | **Track 1** | `M1`, `M8` | Reproduces `!pip` `PATH` mismatch (`ModuleNotFoundError`), `%pip` via `sys.executable`, and stale `sys.modules` caching across upgrades | `< 0.1 s` (stdlib) | `a0ff6f32` |
| `hidden_state_trap.py` | **Track 1** | `M7` | Reproduces ghost-variable `NameError`, silent `4.0x` out-of-order corruption (`10.0` vs. `40.0`), and repeated `Shift+Enter` discount drift | `< 0.1 s` (stdlib) | `753c6ee7` |
| `ipynb_anatomy.py` | **Track 1** | `M8` | Builds a spec-valid `nbformat 4.5` JSON notebook with a real stdlib PNG encoded in Base64 (`+33.3%`) and measures raw vs. stripped vs. `.py` Git diffs | `< 0.1 s` (stdlib) | `5603f180` |
| `wire_protocol_trace.py` | **Track 1** | `M7` | Builds protocol `5.4` 7-frame messages with HMAC-SHA256 signing, traces 7 execution hops, and shows `Control` bypassing `3` queued `Shell` jobs | `< 0.1 s` (stdlib) | `d70a0ebc` |
| `reactive_dag_check.py` | **Track 1** | `M10` | Parses cells with Python `ast` into a dependency DAG contrasting stale imperative cells (`$14.00` off) vs. reactive updates, cycles, and `scores.append(90)` mutation | `< 0.1 s` (stdlib) | `69520571` |
| `live-jupyter/tutorial_setup_and_interface.py` | **Track 2** | `M1`–`M3` | Live `venv` creation, `ipykernel install` (`Python (ai-lab)`), 4-cell starter execution (`2 + 2`, `scores`, `85.7`, Markdown), Tab autocomplete, and `round?` help | `~3.0 s` (`.venv`) | `4d008d1a` |
| `live-jupyter/experiment_analyzer_project.py` | **Track 2** | `M4`–`M8` | Live 5-cell Training Run Analyzer (`27,283 B` PNG / `36,380 B` Base64), hidden-state `target_acc -> min_acc` bug + Restart and Run All, `nbstripout`/`jupytext` diffs, and `%autoreload 2` | `~5.0 s` (`.venv`) | `615a7c6c` |
| `live-jupyter/live_jupyter_verify.py` | **Track 2** | `M7`, `M8`, `M10` | Live `ipykernel` `4.0x` shift, `nbstripout`/`jupytext` round-trip parity, and live `marimo` reactive `.py` check + mutation caveat | `~5.4 s` (`.venv`) | `6dc319fb` |

## Checksum Verification

Verify exact parity across all 5 Track 1 scripts and all 3 Track 2 scripts recorded in `topics/jupyter/research.md`:

```bash
sha256sum -c <<'EOF'
a0ff6f3251d963f26445690808abbf67276ee953120bf628a181686e2df0454e  kernel_env_check.py
753c6ee761bdc2668c350514541ce48a4e9940cac33589683bd28456a2bf0f12  hidden_state_trap.py
5603f18070a401453b5c3eeba9ae2802173241ecf790f177f25e0fe291e72205  ipynb_anatomy.py
d70a0ebcabf27b1c79d5f97937aeb0aa8084d8465eb5b425fc8ae1ea73a13574  wire_protocol_trace.py
695205711c7cc49272b6967d7e44db7d280ecf0ad6462704942bd093a8cdfc46  reactive_dag_check.py
4d008d1af3514f9ccea4e17b8a2980ff3c2ed17a8ca794654884c821ffd00f34  live-jupyter/tutorial_setup_and_interface.py
615a7c6ca73920882c9e9e1ebc47c2bbb575a1406dca98b4995ed87e48cb3355  live-jupyter/experiment_analyzer_project.py
6dc319fbac2e1e3fa62d87e5e38db6f4108265efc45ce2909be5c7a299292a32  live-jupyter/live_jupyter_verify.py
EOF
```
