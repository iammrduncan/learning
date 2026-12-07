# experiment_analyzer_project.py
# End-to-end hands-on Jupyter sample project executed live on ipykernel 7.4
# using plain, beginner-readable Python loops and if checks:
# (1) Load, clean, summarize, and chart an 8-run training log with numpy + matplotlib,
# (2) Reproduce hidden state on the same live notebook and verify Restart & Run All,
# (3) Measure saved .ipynb Base64 plot bloat + live nbstripout / jupytext diffs,
# (4) Extract reusable code into metrics_helper.py and compare sys.modules vs %autoreload 2.
import base64
import copy
import difflib
import os
import tempfile
import time
from pathlib import Path

SAMPLE_CSV = """\
run_id,lr,batch_size,val_acc,train_loss,epochs
run_01,0.001,16,0.78,0.61,10
run_02,0.001,32,0.81,0.54,10
run_03,0.005,16,0.88,0.34,10
run_04,0.005,32,0.91,0.28,10
run_05,0.01,16,0.86,0.39,10
run_06,0.01,32,0.89,0.31,10
run_07,0.05,16,,2.40,10
run_08,0.05,32,0.52,1.45,10
"""


def configure_isolated_env(tmp_root: Path) -> dict[str, str]:
    """Keep Jupyter, IPython, and Matplotlib state inside tmp_root."""
    for env_key, subdir in (
        ("IPYTHONDIR", "ipython"),
        ("JUPYTER_CONFIG_DIR", "jupyter_config"),
        ("JUPYTER_RUNTIME_DIR", "jupyter_runtime"),
        ("JUPYTER_DATA_DIR", "jupyter_data"),
        ("XDG_CONFIG_HOME", "xdg_config"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("MPLCONFIGDIR", "mpl_config"),
    ):
        target = tmp_root / subdir
        target.mkdir(parents=True, exist_ok=True)
        os.environ[env_key] = str(target)

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_root}{os.pathsep}{prev_py}" if prev_py else str(tmp_root)
    return env


def new_ipc_client(nb, tmp_root: Path, sock_name: str):
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    km = KernelManager(kernel_name="python3", transport="ipc", ip=str(tmp_root / sock_name))
    return NotebookClient(
        nb,
        km=km,
        timeout=30,
        record_timing=False,
        resources={"metadata": {"path": str(tmp_root)}},
        extra_arguments=["--Application.log_level=ERROR"],
    )


def diff_stats(old_text: str, new_text: str) -> tuple[int, int]:
    """Return (changed_lines, diff_bytes) for a Git-style unified diff."""
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile="before",
            tofile="after",
            n=1,
        )
    )
    changed = sum(
        1 for ln in lines
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith("+++")
        and not ln.startswith("---")
    )
    return changed, sum(len(ln.encode("utf-8")) for ln in lines)


def build_project_notebook(target_acc: float):
    """Build the beginner-readable 5-cell Training Run Analyzer notebook (nbformat 4.5)."""
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python (ai-lab)",
        "language": "python",
        "name": "ai-lab",
    }
    nb.cells = [
        nbformat.v4.new_markdown_cell(
            "# Training Run Analyzer\n"
            "Load eight overnight training runs, drop any broken run,\n"
            "find the winning setup, and plot accuracy by learning rate.",
            id="proj-md-01",
        ),
        nbformat.v4.new_code_cell(
            "import csv\n"
            "\n"
            "raw_rows = []\n"
            "with open('training_runs.csv', encoding='utf-8') as f:\n"
            "    for row in csv.DictReader(f):\n"
            "        raw_rows.append(row)\n"
            "\n"
            "missing = []\n"
            "for row in raw_rows:\n"
            "    if row['val_acc'] == '':\n"
            "        missing.append(row['run_id'])\n"
            "\n"
            "print(f'Loaded {len(raw_rows)} runs | missing val_acc: {missing}')",
            id="proj-load-02",
        ),
        nbformat.v4.new_code_cell(
            "import numpy as np\n"
            "\n"
            "clean = []\n"
            "for row in raw_rows:\n"
            "    if row['val_acc'] != '':\n"
            "        clean.append({\n"
            "            'run_id': row['run_id'],\n"
            "            'lr': float(row['lr']),\n"
            "            'batch_size': int(row['batch_size']),\n"
            "            'val_acc': float(row['val_acc']),\n"
            "        })\n"
            "\n"
            "scores = []\n"
            "best = clean[0]\n"
            "for row in clean:\n"
            "    scores.append(row['val_acc'])\n"
            "    if row['val_acc'] > best['val_acc']:\n"
            "        best = row\n"
            "\n"
            "avg_acc = np.mean(scores)\n"
            "print(f'Valid runs: {len(clean)} | mean val_acc: {avg_acc:.3f}')\n"
            "print(f\"Best run: {best['run_id']} (lr={best['lr']}, bs={best['batch_size']}, acc={best['val_acc']:.2f})\")",
            id="proj-clean-03",
        ),
        nbformat.v4.new_code_cell(
            f"target_acc = {target_acc}\n"
            "\n"
            "passing = []\n"
            "for row in clean:\n"
            "    if row['val_acc'] >= target_acc:\n"
            "        passing.append(row['run_id'])\n"
            "\n"
            "pass_rate = 100.0 * len(passing) / len(clean)\n"
            "print(f'Target >= {target_acc:.2f}: {len(passing)}/{len(clean)} pass ({pass_rate:.1f}%) -> {passing}')",
            id="proj-filter-04",
        ),
        nbformat.v4.new_code_cell(
            "import matplotlib.pyplot as plt\n"
            "\n"
            "lr_16, acc_16 = [], []\n"
            "lr_32, acc_32 = [], []\n"
            "for row in clean:\n"
            "    if row['batch_size'] == 16:\n"
            "        lr_16.append(row['lr'])\n"
            "        acc_16.append(row['val_acc'])\n"
            "    else:\n"
            "        lr_32.append(row['lr'])\n"
            "        acc_32.append(row['val_acc'])\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=100)\n"
            "ax.plot(lr_16, acc_16, marker='o', label='batch 16')\n"
            "ax.plot(lr_32, acc_32, marker='s', label='batch 32')\n"
            "ax.axhline(target_acc, linestyle='--', color='gray', label=f'target {target_acc:.2f}')\n"
            "ax.set_xscale('log')\n"
            "ax.set_xlabel('Learning rate (log scale)')\n"
            "ax.set_ylabel('Validation accuracy')\n"
            "ax.set_title('Training runs by learning rate')\n"
            "ax.legend()\n"
            "print(f'Plotted target line at {target_acc:.2f}')\n"
            "plt.show()",
            id="proj-chart-05",
        ),
    ]
    nbformat.validate(nb)
    return nb


def execute_nb_clean(nb, tmp_root: Path, env: dict[str, str], sock_name: str):
    client = new_ipc_client(nb, tmp_root, sock_name)
    with client.setup_kernel(env=env):
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                client.execute_cell(cell, idx)
    return nb


def first_png_b64(cell) -> str:
    for out in cell.outputs:
        if out.get("output_type") == "display_data" and "image/png" in out.get("data", {}):
            return out["data"]["image/png"]
    raise RuntimeError("No inline image/png output found on chart cell")


def stream_text(cell) -> str:
    return "\n".join(
        out["text"].strip() for out in cell.outputs if out.get("output_type") == "stream"
    ).strip()


def run_all() -> None:
    import jupytext
    import nbformat
    import nbstripout
    from nbclient.exceptions import CellExecutionError

    with tempfile.TemporaryDirectory(prefix="jupyter_project_") as tmp:
        root = Path(tmp)
        env = configure_isolated_env(root)
        csv_path = root / "training_runs.csv"
        csv_path.write_text(SAMPLE_CSV, encoding="utf-8")

        # PART 1: Build and execute the sample project top-to-bottom
        print("=== PART 1: SAMPLE PROJECT EXECUTION (LIVE IPYKERNEL + NUMPY + MATPLOTLIB) ===")
        nb_085 = build_project_notebook(0.85)
        execute_nb_clean(nb_085, root, env, "proj-clean-ipc")
        for idx in (1, 2, 3, 4):
            cell = nb_085.cells[idx]
            for line in stream_text(cell).splitlines():
                print(f"Cell {idx + 1} [In[{cell.execution_count}]]: {line}")
        chart_b64 = first_png_b64(nb_085.cells[4])
        png_bytes = base64.b64decode(chart_b64)
        print(f"Cell 5 inline output : display_data image/png ({len(png_bytes):,} B PNG -> {len(chart_b64):,} B Base64 text)")

        # PART 2: Hidden state on the exact same live sample project
        print("\n=== PART 2: HIDDEN STATE ON OUR LIVE PROJECT & RESTART AND RUN ALL ===")
        nb_state = build_project_notebook(0.85)
        client_s = new_ipc_client(nb_state, root, "proj-state-ipc")
        with client_s.setup_kernel(env=env):
            for idx in (1, 2, 3, 4):
                client_s.execute_cell(nb_state.cells[idx], idx)
            # Rename target_acc -> min_acc = 0.88 inside Cell 4, without updating Cell 5
            nb_state.cells[3].source = (
                nb_state.cells[3].source
                .replace("target_acc = 0.85", "min_acc = 0.88")
                .replace("target_acc", "min_acc")
            )
            client_s.execute_cell(nb_state.cells[3], 3)
            client_s.execute_cell(nb_state.cells[4], 4)
            c4_cnt = nb_state.cells[3].execution_count
            c5_cnt = nb_state.cells[4].execution_count
            c4_out = stream_text(nb_state.cells[3])
            c5_stale = stream_text(nb_state.cells[4])
        print(f"Edited Cell 4 (min_acc=0.88), ran C4[{c4_cnt}] : {c4_out}")
        print(f"Reran Cell 5 unchanged, C5[{c5_cnt}]           : {c5_stale} (stale target_acc=0.85 in RAM!)")

        fresh_crash = copy.deepcopy(nb_state)
        client_crash = new_ipc_client(fresh_crash, root, "proj-crash-ipc")
        try:
            with client_crash.setup_kernel(env=env):
                for idx in (1, 2, 3, 4):
                    client_crash.execute_cell(fresh_crash.cells[idx], idx)
            print("Restart & Run All (unfixed)              : OK (unexpected)")
        except CellExecutionError as exc:
            print(f"Restart & Run All (unfixed)              : CRASH -> {exc.ename}: {exc.evalue}")

        fresh_fixed = copy.deepcopy(nb_state)
        fresh_fixed.cells[4].source = fresh_fixed.cells[4].source.replace("target_acc", "min_acc")
        client_fix = new_ipc_client(fresh_fixed, root, "proj-fix-ipc")
        with client_fix.setup_kernel(env=env):
            for idx in (1, 2, 3, 4):
                client_fix.execute_cell(fresh_fixed.cells[idx], idx)
            fixed_c4 = stream_text(fresh_fixed.cells[3])
            fixed_c5 = stream_text(fresh_fixed.cells[4])
            badges = [fresh_fixed.cells[i].execution_count for i in (1, 2, 3, 4)]
        print(f"Restart & Run All (fixed, In{badges})  : {fixed_c4} | {fixed_c5}")

        # PART 3: Saved .ipynb bloat + live nbstripout and jupytext on our matplotlib project
        print("\n=== PART 3: SAVED .IPYNB JSON, NBSTRIPOUT & JUPYTEXT ON OUR PROJECT ===")
        nb_088 = build_project_notebook(0.88)
        execute_nb_clean(nb_088, root, env, "proj-088-ipc")

        raw_1 = nbformat.writes(nb_085)
        raw_2 = nbformat.writes(nb_088)
        strip_1 = nbformat.writes(
            nbstripout.strip_output(copy.deepcopy(nb_085), keep_output=False, keep_count=False, keep_id=True)
        )
        strip_2 = nbformat.writes(
            nbstripout.strip_output(copy.deepcopy(nb_088), keep_output=False, keep_count=False, keep_id=True)
        )
        py_1 = jupytext.writes(nb_085, fmt="py:percent")
        py_2 = jupytext.writes(nb_088, fmt="py:percent")

        raw_b = len(raw_1.encode("utf-8"))
        strip_b = len(strip_1.encode("utf-8"))
        py_b = len(py_1.encode("utf-8"))
        raw_lines, raw_diff_b = diff_stats(raw_1, raw_2)
        strip_lines, strip_diff_b = diff_stats(strip_1, strip_2)
        py_lines, py_diff_b = diff_stats(py_1, py_2)

        print(f"Saved sizes (project) : raw={raw_b:,} B | nbstripout={strip_b:,} B (-{100.0 * (raw_b - strip_b) / raw_b:.1f}%) | jupytext .py={py_b:,} B (-{100.0 * (raw_b - py_b) / raw_b:.1f}%)")
        print(f"1-line edit Git diff  : raw={raw_diff_b:,} B ({raw_lines} lines) | nbstripout={strip_diff_b:,} B ({strip_lines} lines) | jupytext .py={py_diff_b:,} B ({py_lines} lines)")

        # PART 4: Extracting reusable code into metrics_helper.py + sys.modules vs %autoreload 2
        print("\n=== PART 4: HELPER .PY MODULE & %AUTORELOAD 2 IN LIVE IPYKERNEL ===")
        helper_path = root / "metrics_helper.py"
        helper_path.write_text(
            "def pass_count(accs, cutoff):\n"
            "    hits = 0\n"
            "    for acc in accs:\n"
            "        if acc >= cutoff:\n"
            "            hits += 1\n"
            "    return f'{hits}/{len(accs)} pass'\n",
            encoding="utf-8",
        )
        nb_mod = nbformat.v4.new_notebook()
        nb_mod.cells = [
            nbformat.v4.new_code_cell("import metrics_helper\nprint(metrics_helper.pass_count([0.78, 0.88, 0.91], 0.85))", id="mod-1"),
            nbformat.v4.new_code_cell("import metrics_helper\nprint(metrics_helper.pass_count([0.78, 0.88, 0.91], 0.85))", id="mod-2"),
            nbformat.v4.new_code_cell("%load_ext autoreload\n%autoreload 2", id="mod-3"),
            nbformat.v4.new_code_cell("print(metrics_helper.pass_count([0.78, 0.88, 0.91], 0.85))", id="mod-4"),
        ]
        client_m = new_ipc_client(nb_mod, root, "proj-mod-ipc")
        with client_m.setup_kernel(env=env):
            client_m.execute_cell(nb_mod.cells[0], 0)
            out_initial = stream_text(nb_mod.cells[0])

            # Edit 1 on disk without %autoreload: Python reuses cached sys.modules entry
            helper_path.write_text(
                "def pass_count(accs, cutoff):\n"
                "    hits = 0\n"
                "    for acc in accs:\n"
                "        if acc >= cutoff:\n"
                "            hits += 1\n"
                "    pct = 100.0 * hits / len(accs)\n"
                "    return f'{hits}/{len(accs)} pass ({pct:.1f}%)'\n",
                encoding="utf-8",
            )
            t1 = time.time() + 2.0
            os.utime(helper_path, (t1, t1))
            client_m.execute_cell(nb_mod.cells[1], 1)
            out_cached = stream_text(nb_mod.cells[1])

            # Enable %autoreload 2, then save Edit 2 to disk
            client_m.execute_cell(nb_mod.cells[2], 2)
            helper_path.write_text(
                "def pass_count(accs, cutoff):\n"
                "    hits = 0\n"
                "    for acc in accs:\n"
                "        if acc >= cutoff:\n"
                "            hits += 1\n"
                "    pct = 100.0 * hits / len(accs)\n"
                "    return f'{hits}/{len(accs)} pass ({pct:.1f}%, cutoff={cutoff:.2f})'\n",
                encoding="utf-8",
            )
            t2 = time.time() + 5.0
            os.utime(helper_path, (t2, t2))
            client_m.execute_cell(nb_mod.cells[3], 3)
            out_reloaded = stream_text(nb_mod.cells[3])

        print(f"Initial import metrics_helper : {out_initial}")
        print(f"After disk edit (sys.modules) : {out_cached} (cached old code!)")
        print(f"After %autoreload 2 + edit    : {out_reloaded}")


if __name__ == "__main__":
    run_all()
