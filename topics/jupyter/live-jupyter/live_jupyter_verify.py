# live_jupyter_verify.py
# Runs the real installed Jupyter and marimo stack in the repository .venv:
# (1) nbformat 5.11 + nbclient + live ipykernel 7.4 executing ghost-variable
#     and out-of-order notebooks vs. fresh Restart & Run All,
# (2) live nbstripout + jupytext (.ipynb <-> .py percent format) byte & diff checks
#     on a real ipykernel-executed Base64 PNG notebook,
# (3) live marimo 0.26 reactive .py parsing, execution, marimo check lint, and
#     live verification of the in-place mutation caveat.
import copy
import difflib
import importlib.metadata as meta
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def configure_writable_env(tmp_root: Path) -> dict[str, str]:
    """Ensure Jupyter, IPython, and marimo config/runtime paths are writable."""
    for env_key, subdir in (
        ("IPYTHONDIR", "ipython"),
        ("JUPYTER_CONFIG_DIR", "jupyter_config"),
        ("JUPYTER_RUNTIME_DIR", "jupyter_runtime"),
        ("JUPYTER_DATA_DIR", "jupyter_data"),
        ("XDG_CONFIG_HOME", "xdg_config"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("XDG_DATA_HOME", "xdg_data"),
    ):
        existing = os.environ.get(env_key)
        target = Path(existing) if existing else (tmp_root / subdir)
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            target = tmp_root / subdir
            target.mkdir(parents=True, exist_ok=True)
        os.environ[env_key] = str(target)

    kernel_env = os.environ.copy()
    kernel_env["PYTHONDONTWRITEBYTECODE"] = "1"
    prev_py = kernel_env.get("PYTHONPATH", "")
    kernel_env["PYTHONPATH"] = f"{SCRIPTS_DIR}{os.pathsep}{prev_py}" if prev_py else str(SCRIPTS_DIR)
    return kernel_env


def diff_stats(old_text: str, new_text: str) -> tuple[int, int]:
    """Count changed (+/-) lines and total bytes in a Git-style unified diff."""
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


def new_ipc_client(nb, kernel_env: dict[str, str]):
    """Build a NotebookClient using IPC transport and ERROR-only kernel logging."""
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    km = KernelManager(kernel_name="python3", transport="ipc")
    client = NotebookClient(
        nb,
        km=km,
        timeout=30,
        record_timing=False,
        extra_arguments=["--Application.log_level=ERROR"],
    )
    return client, kernel_env


def run_live_kernel_traps(kernel_env: dict[str, str]) -> None:
    import nbformat
    from nbclient.exceptions import CellExecutionError

    print("\n=== PART 2: LIVE IPYKERNEL + NBCLIENT + NBFORMAT EXECUTION ===")

    # Case A: Ghost variable passes interactively on live ipykernel, crashes on Restart & Run All
    nb_a = nbformat.v4.new_notebook()
    nb_a.cells = [
        nbformat.v4.new_code_cell("threshold = 0.75", id="c1-thresh"),
        nbformat.v4.new_code_cell("scores = [0.62, 0.81, 0.90, 0.74]", id="c2-scores"),
        nbformat.v4.new_code_cell(
            "passing = [s for s in scores if s >= threshold]\nprint(passing)",
            id="c3-filter",
        ),
    ]
    nbformat.validate(nb_a)

    client_a, env_a = new_ipc_client(nb_a, kernel_env)
    with client_a.setup_kernel(env=env_a):
        for idx in (0, 1, 2):
            client_a.execute_cell(nb_a.cells[idx], idx)
        init_out = nb_a.cells[2].outputs[0]["text"].strip()
        nb_a.cells[0].source = "cutoff = 0.85"
        client_a.execute_cell(nb_a.cells[0], 0)
        client_a.execute_cell(nb_a.cells[2], 2)
        live_out = nb_a.cells[2].outputs[0]["text"].strip()
        c1_cnt = nb_a.cells[0].execution_count
        c3_cnt = nb_a.cells[2].execution_count

    print(f"Case A initial [1,2,3]          : {init_out}")
    print(f"Case A live kernel C1[{c1_cnt}], C3[{c3_cnt}] : {live_out} (stale threshold=0.75 alive in ipykernel RAM)")

    fresh_a = copy.deepcopy(nb_a)
    fresh_client_a, env_fa = new_ipc_client(fresh_a, kernel_env)
    try:
        with fresh_client_a.setup_kernel(env=env_fa):
            for idx in range(len(fresh_a.cells)):
                fresh_client_a.execute_cell(fresh_a.cells[idx], idx)
        print("Case A Restart & Run All        : OK (unexpected)")
    except CellExecutionError as exc:
        print(f"Case A Restart & Run All        : CRASH -> {exc.ename}: {exc.evalue}")

    # Case B: Out-of-order re-run shifts mean_val 4.0x silently with zero error
    nb_b = nbformat.v4.new_notebook()
    nb_b.cells = [
        nbformat.v4.new_code_cell("scale = 2.0\nraw = [10.0, 20.0, 30.0]", id="b1-raw"),
        nbformat.v4.new_code_cell("adjusted = [x * scale for x in raw]", id="b2-adj"),
        nbformat.v4.new_code_cell("mean_val = sum(adjusted) / len(adjusted)\nprint(f'{mean_val:.1f}')", id="b3-mean"),
        nbformat.v4.new_code_cell("scale = 0.5", id="b4-override"),
    ]
    client_b, env_b = new_ipc_client(nb_b, kernel_env)
    with client_b.setup_kernel(env=env_b):
        for idx in (0, 1, 2, 3, 1, 2):
            client_b.execute_cell(nb_b.cells[idx], idx)
        badges = " ".join(f"C{i + 1}[{c.execution_count}]" for i, c in enumerate(nb_b.cells))
        live_mean = float(nb_b.cells[2].outputs[0]["text"].strip())

    fresh_b = copy.deepcopy(nb_b)
    fresh_client_b, env_fb = new_ipc_client(fresh_b, kernel_env)
    with fresh_client_b.setup_kernel(env=env_fb):
        for idx in range(len(fresh_b.cells)):
            fresh_client_b.execute_cell(fresh_b.cells[idx], idx)
        fresh_mean = float(fresh_b.cells[2].outputs[0]["text"].strip())

    print(f"Case B live page badges         : {badges} -> mean_val={live_mean:.1f}")
    print(f"Case B Restart & Run All        : mean_val={fresh_mean:.1f} (OK, {fresh_mean / live_mean:.1f}x larger, zero error)")


def build_and_execute_plot_nb(lr: float, kernel_env: dict[str, str]):
    """Run a real ipykernel notebook that emits a Base64 PNG display_data output."""
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    }
    nb.cells = [
        nbformat.v4.new_markdown_cell(
            "# Loss Curve Check\nCompare convergence across learning rates.",
            id="md-intro-01",
        ),
        nbformat.v4.new_code_cell(f"lr = {lr}\nepochs = 5", id="code-config-02"),
        nbformat.v4.new_code_cell(
            "from IPython.display import Image, display\n"
            "from ipynb_anatomy import make_loss_plot_png\n"
            "png = make_loss_plot_png(320, 200, lr)\n"
            "print(f'lr={lr} png_bytes={len(png)}')\n"
            "display(Image(data=png, format='png'))",
            id="code-plot-03",
        ),
    ]
    client, env = new_ipc_client(nb, kernel_env)
    with client.setup_kernel(env=env):
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                client.execute_cell(cell, idx)
    nbformat.validate(nb)
    return nb


def run_live_git_hygiene(kernel_env: dict[str, str]) -> None:
    import jupytext
    import nbformat
    import nbstripout

    print("\n=== PART 3: LIVE NBSTRIPOUT + JUPYTEXT (.IPYNB <-> .PY) ===")
    nb_before = build_and_execute_plot_nb(0.01, kernel_env)
    nb_after = build_and_execute_plot_nb(0.005, kernel_env)

    raw_before = nbformat.writes(nb_before)
    raw_after = nbformat.writes(nb_after)

    stripped_before_nb = nbstripout.strip_output(
        copy.deepcopy(nb_before), keep_output=False, keep_count=False, keep_id=True
    )
    stripped_after_nb = nbstripout.strip_output(
        copy.deepcopy(nb_after), keep_output=False, keep_count=False, keep_id=True
    )
    stripped_before = nbformat.writes(stripped_before_nb)
    stripped_after = nbformat.writes(stripped_after_nb)

    py_before = jupytext.writes(nb_before, fmt="py:percent")
    py_after = jupytext.writes(nb_after, fmt="py:percent")
    rt_nb = jupytext.reads(py_before, fmt="py:percent")
    rt_sources_match = [c.source for c in rt_nb.cells] == [c.source for c in nb_before.cells]

    raw_b = len(raw_before.encode("utf-8"))
    strip_b = len(stripped_before.encode("utf-8"))
    py_b = len(py_before.encode("utf-8"))
    png_b64_len = len(nb_before.cells[2].outputs[1]["data"]["image/png"])

    raw_ch, raw_diff_b = diff_stats(raw_before, raw_after)
    strip_ch, strip_diff_b = diff_stats(stripped_before, stripped_after)
    py_ch, py_diff_b = diff_stats(py_before, py_after)

    print(f"nbformat.validate(nb)          : OK (nbformat {nb_before.nbformat}.{nb_before.nbformat_minor}, cells={len(nb_before.cells)})")
    print(f"Live ipykernel image/png text  : {png_b64_len:,} B Base64 inside raw .ipynb")
    print(f"File sizes (before edit)       : raw={raw_b:,} B | nbstripout={strip_b:,} B (-{100.0 * (raw_b - strip_b) / raw_b:.1f}%) | jupytext .py={py_b:,} B (-{100.0 * (raw_b - py_b) / raw_b:.1f}%)")
    print(f"1-line edit unified diff       : raw={raw_diff_b:,} B ({raw_ch} lines) | nbstripout={strip_diff_b:,} B ({strip_ch} lines) | jupytext .py={py_diff_b:,} B ({py_ch} lines)")
    print(f"jupytext .py -> .ipynb parity  : cells={len(rt_nb.cells)}, all_sources_match={rt_sources_match}")


def run_live_marimo(tmp_root: Path) -> None:
    import marimo
    from marimo._ast.load import load_app

    print("\n=== PART 4: LIVE MARIMO 0.26 REACTIVE .PY VERIFICATION ===")
    mo_src = (
        "import marimo\n\n"
        f'__generated_with = "{meta.version("marimo")}"\n'
        "app = marimo.App()\n\n\n"
        "@app.cell\n"
        "def _(subtotal, tax_rate):\n"
        "    final_total = round(subtotal * (1.0 + tax_rate), 2)\n"
        '    summary = f"total=${final_total:.2f} (tax={tax_rate:.0%})"\n'
        "    return final_total, summary\n\n\n"
        "@app.cell\n"
        "def _():\n"
        "    tax_rate = 0.15\n"
        "    return (tax_rate,)\n\n\n"
        "@app.cell\n"
        "def _():\n"
        "    items = [50.0, 120.0, 30.0]\n"
        "    subtotal = sum(items)\n"
        "    return items, subtotal\n\n\n"
        'if __name__ == "__main__":\n'
        "    app.run()\n"
    )
    mo_path = tmp_root / "tax_reactive.py"
    mo_path.write_text(mo_src, encoding="utf-8")

    check_ok = subprocess.run(
        [sys.executable, "-m", "marimo", "check", str(mo_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    loaded = load_app(str(mo_path))
    assert loaded is not None
    _, loaded_defs = loaded.run()

    dup_src = (
        "import marimo\n\n"
        f'__generated_with = "{meta.version("marimo")}"\n'
        "app = marimo.App()\n\n\n"
        "@app.cell\n"
        "def _():\n"
        "    tax_rate = 0.08\n"
        "    return (tax_rate,)\n\n\n"
        "@app.cell\n"
        "def _():\n"
        "    tax_rate = 0.15\n"
        "    return (tax_rate,)\n"
    )
    dup_path = tmp_root / "dup_check.py"
    dup_path.write_text(dup_src, encoding="utf-8")
    check_dup = subprocess.run(
        [sys.executable, "-m", "marimo", "check", str(dup_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    dup_first_line = check_dup.stdout.splitlines()[0] if check_dup.stdout else ""

    # Verify marimo's documented in-place object mutation caveat live
    mut_app = marimo.App()

    @mut_app.cell
    def _():
        scores = [10, 20]
        return (scores,)

    @mut_app.cell
    def _(scores):
        avg = sum(scores) / len(scores)
        return (avg,)

    @mut_app.cell
    def _(scores):
        scores.append(90)
        return

    cell_meta = list(mut_app._cell_manager.cell_data())
    m3_defs = sorted(cell_meta[2].cell.defs)
    m3_refs = sorted(cell_meta[2].cell.refs)
    _, mut_defs = mut_app.run()
    true_avg = sum(mut_defs["scores"]) / len(mut_defs["scores"])

    print(f"Scrambled .py size             : {len(mo_src.encode('utf-8'))} B (3 cells, summary placed first)")
    print(f"marimo check (valid .py)       : exit={check_ok.returncode}")
    print(f"load_app().run() result        : final_total={loaded_defs['final_total']:.2f} | {loaded_defs['summary']}")
    print(f"marimo check (duplicate def)   : exit={check_dup.returncode} | {dup_first_line}")
    print(f"Live mutation caveat (M3)      : defs={m3_defs} refs={m3_refs} -> scores={mut_defs['scores']} | avg={mut_defs['avg']:.1f} (true mean={true_avg:.1f})")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="t_jupyter_live_") as td:
        tmp_root = Path(td)
        kernel_env = configure_writable_env(tmp_root)

        print("=== PART 1: LIVE INSTALLED STACK (.VENV) ===")
        pkgs = (
            "jupyterlab",
            "jupyter_server",
            "jupyter_client",
            "ipykernel",
            "ipython",
            "nbformat",
            "nbclient",
            "nbstripout",
            "jupytext",
            "marimo",
        )
        print(f"python         : {sys.version.split()[0]}")
        for pkg in pkgs:
            print(f"{pkg:<14} : {meta.version(pkg)}")

        run_live_kernel_traps(kernel_env)
        run_live_git_hygiene(kernel_env)
        run_live_marimo(tmp_root)
