# tutorial_setup_and_interface.py
# Verifies hands-on JupyterLab setup and daily notebook interface behaviors on
# the live repository .venv stack:
# (1) real virtual-environment creation + ipykernel kernelspec registration (kernel.json),
# (2) live ipykernel 7.4 execution from a blank notebook: 2 + 2 warm-up, shared memory
#     across cells (scores -> average), print() stream vs. last-line execute_result,
#     and a Markdown note cell (# My Experiment Log),
# (3) live Tab autocomplete (complete_request) and Shift+Tab / ? inline help (inspect_request).
import importlib.metadata as meta
import json
import os
import re
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def configure_isolated_env(tmp_root: Path) -> dict[str, str]:
    """Point Jupyter, IPython, and Matplotlib config/runtime dirs into tmp_root."""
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
    return env


def run_setup_demo(tmp_root: Path, env: dict[str, str]) -> None:
    print("=== PART 1: VIRTUAL ENVIRONMENT & KERNELSPEC SETUP ===")
    for pkg in ("jupyterlab", "ipykernel", "nbformat", "nbclient", "numpy", "matplotlib"):
        print(f"installed {pkg:<11}: {meta.version(pkg)}")

    venv_dir = tmp_root / "ai_lab_venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(venv_dir)
    py_path = venv_dir / "bin" / "python"
    print(f"created venv         : <PROJECT_VENV> (pyvenv.cfg={(venv_dir / 'pyvenv.cfg').exists()}, bin/python={py_path.exists()})")

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "ipykernel",
            "install",
            "--prefix",
            str(venv_dir),
            "--name",
            "ai-lab",
            "--display-name",
            "Python (ai-lab)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    redacted_msg = proc.stdout.strip().replace(str(venv_dir), "<PROJECT_VENV>")
    print(f"kernelspec install   : {redacted_msg}")

    kjson_path = venv_dir / "share" / "jupyter" / "kernels" / "ai-lab" / "kernel.json"
    kdata = json.loads(kjson_path.read_text(encoding="utf-8"))
    kdata["argv"][0] = "<ACTIVE_VENV>/bin/python"
    print("generated kernel.json:")
    print(json.dumps({
        "argv": kdata["argv"],
        "display_name": kdata["display_name"],
        "language": kdata["language"],
        "kernel_protocol_version": kdata.get("kernel_protocol_version", ""),
    }, indent=2))


def run_interface_demo(tmp_root: Path, env: dict[str, str]) -> None:
    import nbformat
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    print("\n=== PART 2: FIRST CELLS FROM BLANK, MARKDOWN, AUTOCOMPLETE & INLINE HELP ===")
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_code_cell(
            "2 + 2",
            id="first-math-01",
        ),
        nbformat.v4.new_code_cell(
            "scores = [78, 88, 91]\n"
            'print("Loaded", len(scores), "scores")',
            id="first-scores-02",
        ),
        nbformat.v4.new_code_cell(
            "average = sum(scores) / len(scores)\n"
            "round(average, 1)",
            id="first-avg-03",
        ),
        nbformat.v4.new_markdown_cell(
            "# My Experiment Log\n"
            "- Track three test scores\n"
            "- Formula: $\\text{average} = \\frac{78 + 88 + 91}{3}$",
            id="first-md-04",
        ),
    ]
    nbformat.validate(nb)

    km = KernelManager(kernel_name="python3", transport="ipc", ip=str(tmp_root / "nb-ipc"))
    client = NotebookClient(
        nb,
        km=km,
        timeout=30,
        record_timing=False,
        extra_arguments=["--Application.log_level=ERROR"],
    )
    with client.setup_kernel(env=env):
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                client.execute_cell(cell, idx)

    for idx, cell in enumerate(nb.cells, start=1):
        if cell.cell_type == "markdown":
            first_line = cell.source.splitlines()[0]
            print(f"Cell {idx} [markdown]     : renders formatted notes ({first_line!r})")
        else:
            out0 = cell.outputs[0]
            kind = out0["output_type"]
            val = out0["text"].strip() if kind == "stream" else out0["data"]["text/plain"]
            print(f"Cell {idx} [code, In[{cell.execution_count}]] : {kind} -> {val}")

    # Direct kernel protocol queries for Tab autocomplete and Shift+Tab / ? inline help
    km2 = KernelManager(kernel_name="python3", transport="ipc", ip=str(tmp_root / "help-ipc"))
    km2.start_kernel(env=env, extra_arguments=["--Application.log_level=ERROR"])
    kc = km2.client()
    kc.start_channels()
    try:
        kc.wait_for_ready(timeout=20)
        kc.execute("scores = [78, 88, 91]", reply=True, timeout=20)
        comp_reply = kc.complete("scores.ap", reply=True, timeout=20)
        insp_reply = kc.inspect("round", reply=True, timeout=20)
        plain_doc = ANSI_ESCAPE_RE.sub("", insp_reply["content"]["data"]["text/plain"])
        insp_lines = plain_doc.splitlines()
        sig_line = insp_lines[0]
        doc_line = next(ln.strip() for ln in insp_lines[2:] if ln.strip())
        print(f"Tab autocomplete     : 'scores.ap' -> {comp_reply['content']['matches']}")
        print(f"Inline help (round?) : {sig_line} | {doc_line}")
    finally:
        kc.stop_channels()
        km2.shutdown_kernel(now=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="jupyter_tut_setup_") as tmp:
        root = Path(tmp)
        isolated_env = configure_isolated_env(root)
        run_setup_demo(root, isolated_env)
        run_interface_demo(root, isolated_env)
