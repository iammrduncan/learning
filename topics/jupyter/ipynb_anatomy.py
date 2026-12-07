# ipynb_anatomy.py
# Inspects valid nbformat 4.5 JSON structure, real Base64 PNG output bloat,
# and Git unified-diff noise before vs. after output stripping and .py pairing.
import base64
import copy
import difflib
import json
import math
import re
import struct
import zlib

CELL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_loss_plot_png(width: int, height: int, lr: float) -> bytes:
    """Build a valid RGB PNG loss-curve plot using only the Python stdlib."""
    # Render a grid, shaded gradient backdrop, and exponential decay curve so
    # DEFLATE compression produces a realistic multi-kilobyte raster PNG.
    decay = 2.6 if lr >= 0.01 else 1.7
    rows = []
    for y in range(height):
        row = bytearray([0])  # PNG filter type 0 (None)
        gy = (y % 40 == 0)
        for x in range(width):
            t = x / max(width - 1, 1)
            curve_y = int((0.12 + 0.76 * math.exp(-decay * t)) * (height - 1))
            # Mild deterministic backdrop shading plus thin gridlines
            r = 244 - (x * 13 + y * 7) % 19
            g = 242 - (x * 11 + y * 5) % 17
            b = 234 - (x * 7 + y * 13) % 15
            if gy or (x % 40 == 0):
                r, g, b = 212, 216, 213
            if abs(y - curve_y) <= 2:
                r, g, b = 255, 85, 61  # coral plot curve
            row.extend((r, g, b))
        rows.append(bytes(row))

    raw_scanlines = b"".join(rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    idat = zlib.compress(raw_scanlines, level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    return PNG_MAGIC + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def build_notebook(lr: float, run_offset: int) -> dict:
    """Construct a spec-valid nbformat 4.5 notebook with code, HTML, and PNG outputs."""
    png_bytes = make_loss_plot_png(320, 200, lr)
    png_b64 = base64.b64encode(png_bytes).decode("ascii")
    final_loss = round(0.12 + 0.76 * math.exp(-(2.6 if lr >= 0.01 else 1.7)), 4)

    html_rows = "".join(
        f"<tr><td>{ep}</td><td>{0.12 + 0.76 * math.exp(-(2.6 if lr >= 0.01 else 1.7) * ep / 5):.4f}</td></tr>"
        for ep in range(6)
    )
    html_table = f"<table><tr><th>epoch</th><th>loss</th></tr>{html_rows}</table>"

    return {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "md-intro-01",
                "metadata": {},
                "source": [
                    "# Loss Curve Check\n",
                    "Compare convergence across learning rates.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 1 + run_offset,
                "id": "code-config-02",
                "metadata": {},
                "outputs": [],
                "source": [
                    f"lr = {lr}\n",
                    "epochs = 5\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 2 + run_offset,
                "id": "code-plot-03",
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [f"lr={lr} final_loss={final_loss}\n"],
                    },
                    {
                        "data": {
                            "text/html": [html_table],
                            "text/plain": [f"final_loss={final_loss}"],
                        },
                        "execution_count": 2 + run_offset,
                        "metadata": {},
                        "output_type": "execute_result",
                    },
                    {
                        "data": {
                            "image/png": png_b64,
                            "text/plain": ["<Figure size 320x200 with 1 Axes>"],
                        },
                        "metadata": {},
                        "output_type": "display_data",
                    },
                ],
                "source": [
                    "print(f'lr={lr} final_loss={final_loss}')\n",
                    "plot_loss_curve(lr, epochs)\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (project_venv)",
                "language": "python",
                "name": "project_venv",
            },
            "language_info": {
                "name": "python",
                "version": "3.13.5",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def validate_nbformat_45(nb: dict) -> tuple[bool, int]:
    """Check core nbformat 4.5 schema invariants (version + unique JEP-62 cell IDs)."""
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    seen_ids = set()
    for cell in nb["cells"]:
        cid = cell["id"]
        assert CELL_ID_RE.match(cid), f"invalid cell id: {cid}"
        assert cid not in seen_ids, f"duplicate cell id: {cid}"
        seen_ids.add(cid)
        if cell["cell_type"] == "code":
            assert "execution_count" in cell and "outputs" in cell
    return True, len(seen_ids)


def strip_outputs(nb: dict) -> dict:
    """nbstripout-equivalent cleaner: clear outputs and execution_count."""
    cleaned = copy.deepcopy(nb)
    for cell in cleaned["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return cleaned


def to_percent_py(nb: dict) -> str:
    """Jupytext-style percent-format plain Python export."""
    blocks = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            lines = ["# %% [markdown]"] + [f"# {ln.rstrip()}" for ln in cell["source"]]
            blocks.append("\n".join(lines))
        else:
            lines = ["# %%"] + [ln.rstrip() for ln in cell["source"]]
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def diff_stats(old_text: str, new_text: str) -> tuple[int, int]:
    """Count changed (+/-) lines and total bytes in a Git-style unified diff."""
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile="before",
            tofile="after",
            n=1,
        )
    )
    changed = sum(
        1 for ln in diff_lines
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith("+++")
        and not ln.startswith("---")
    )
    diff_bytes = sum(len(ln.encode("utf-8")) for ln in diff_lines)
    return changed, diff_bytes


if __name__ == "__main__":
    nb_before = build_notebook(lr=0.01, run_offset=0)
    nb_after = build_notebook(lr=0.005, run_offset=2)
    valid, n_cells = validate_nbformat_45(nb_before)

    raw_png = make_loss_plot_png(320, 200, 0.01)
    png_b64 = nb_before["cells"][2]["outputs"][2]["data"]["image/png"]
    b64_overhead_pct = 100.0 * (len(png_b64) - len(raw_png)) / len(raw_png)

    raw_before = json.dumps(nb_before, indent=1) + "\n"
    raw_after = json.dumps(nb_after, indent=1) + "\n"
    stripped_before = json.dumps(strip_outputs(nb_before), indent=1) + "\n"
    stripped_after = json.dumps(strip_outputs(nb_after), indent=1) + "\n"
    py_before = to_percent_py(nb_before)
    py_after = to_percent_py(nb_after)

    raw_bytes = len(raw_before.encode("utf-8"))
    stripped_bytes = len(stripped_before.encode("utf-8"))
    py_bytes = len(py_before.encode("utf-8"))
    source_bytes = sum(
        len("".join(c["source"]).encode("utf-8")) for c in nb_before["cells"]
    )
    output_bytes = raw_bytes - stripped_bytes
    output_share = 100.0 * output_bytes / raw_bytes

    print("=== PART 1: NBFORMAT 4.5 SCHEMA & BASE64 PNG ANATOMY ===")
    print(f"nbformat 4.5 valid: {valid} | cells: {n_cells} | PNG magic ok: {raw_png.startswith(PNG_MAGIC)}")
    print(f"PNG binary: {len(raw_png):,} B -> Base64 JSON text: {len(png_b64):,} B (+{b64_overhead_pct:.1f}% inflation)")
    print(f"Raw .ipynb: {raw_bytes:,} B | cell source only: {source_bytes:,} B ({100.0 * source_bytes / raw_bytes:.1f}%)")
    print(f"Embedded outputs + counts: {output_bytes:,} B ({output_share:.1f}% of file)")
    print(f"Stripped .ipynb: {stripped_bytes:,} B (-{100.0 * (raw_bytes - stripped_bytes) / raw_bytes:.1f}%) | Paired .py: {py_bytes:,} B (-{100.0 * (raw_bytes - py_bytes) / raw_bytes:.1f}%)")

    print("\n=== PART 2: GIT DIFF FOR A 1-LINE CODE EDIT (lr = 0.01 -> 0.005) ===")
    hdr = f"{'Tracked artifact':<24} {'File B':>8} {'Changed lines':>14} {'Diff bytes':>11}"
    print(hdr)
    print("-" * len(hdr))
    for label, before, after in [
        ("Raw .ipynb (w/ outputs)", raw_before, raw_after),
        ("Stripped .ipynb", stripped_before, stripped_after),
        ("Paired percent .py", py_before, py_after),
    ]:
        ch_lines, d_bytes = diff_stats(before, after)
        print(f"{label:<24} {len(before.encode('utf-8')):>8,} {ch_lines:>14} {d_bytes:>11,}")
