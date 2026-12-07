#!/usr/bin/env python3
"""Verify the Custom Silicon Book companion code repository.

Default mode (no external dependencies, runs in ~1-2 seconds):
  1. Syntax-checks (compile) every .py file in the repository (Track 1, 2, 3, helpers).
  2. Executes all fast Track 1 pure-Python stdlib scripts (45 scripts across 9 topics).
  3. Verifies audited SHA-256 checksums for looped-models (8) and jupyter Track 1 (5).
  4. Validates .ipynb notebooks (JSON, nbformat 4.5 schema, stripped outputs, code-cell compile).

Optional flags:
  --with-training   Also execute the 4 pure-Python CPU Transformer training scripts
                    in topics/looped-models/ (~3.5 minutes total on one CPU core).
  --topic <slug>    Verify only a single topic slug (e.g. --topic jupyter).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOPICS_DIR = ROOT / "topics"

# Slow pure-Python CPU Transformer training scripts (~34-64s each on 1 core)
TRAINING_SCRIPTS = {
    "topics/looped-models/stacked_vs_looped.py",
    "topics/looped-models/loop_failure.py",
    "topics/looped-models/bptt_tradeoff.py",
    "topics/looped-models/retrofit_existing.py",
}

# Audited SHA-256 hashes recorded in custom-silicon-book/topics/looped-models/research.md
LOOPED_MODELS_SHA256 = {
    "hop_loop.py": "3c034961609adc285fb313107644e99d8ab6b56ffa2fbb10b80067b409a855d0",
    "kv_compare.py": "9516e53ac413a96d8198a5d998de961f0ddab1cb2eb8156e0b655d3133aff55a",
    "kv_cache_tradeoff.py": "b5f04b82741a528f019360391c609b358be0e73fcfe63d1333bc333bf47acc15",
    "stacked_vs_looped.py": "f45c89f04fa1a72714cdddce498b340347cb8a7df4245101b2f6826d3af377dc",
    "loop_failure.py": "0a5c2d809ab9014c80e5b1356e293569375a4173ae43b3dfc806117e4c4e1509",
    "engine_kv_remap.py": "a31aff921f77a784556535b1a76d1b5d9d237cabdc65c624e99116b7f96aae52",
    "bptt_tradeoff.py": "5c939cd6228972193799d6ac3cdb0d2dbccebcfb98788320847b21c0e60ef48a",
    "retrofit_existing.py": "077a0ba5c0e48ca1a4801011c3c0b6c34a30dd6883209eb3f93adfb635018108",
}

# Audited SHA-256 hashes recorded in custom-silicon-book/topics/jupyter/research.md (Track 1 stdlib)
JUPYTER_SHA256 = {
    "hidden_state_trap.py": "753c6ee761bdc2668c350514541ce48a4e9940cac33589683bd28456a2bf0f12",
    "ipynb_anatomy.py": "5603f18070a401453b5c3eeba9ae2802173241ecf790f177f25e0fe291e72205",
    "kernel_env_check.py": "a0ff6f3251d963f26445690808abbf67276ee953120bf628a181686e2df0454e",
    "reactive_dag_check.py": "695205711c7cc49272b6967d7e44db7d280ecf0ad6462704942bd093a8cdfc46",
    "wire_protocol_trace.py": "d70a0ebcabf27b1c79d5f97937aeb0aa8084d8465eb5b425fc8ae1ea73a13574",
}

AUDITED_SHA256_SUITES: list[tuple[str, dict[str, str]]] = [
    ("looped-models", LOOPED_MODELS_SHA256),
    ("jupyter", JUPYTER_SHA256),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_topic_dirs(only_topic: str | None) -> list[Path]:
    dirs = sorted(p for p in TOPICS_DIR.iterdir() if p.is_dir())
    if only_topic:
        dirs = [p for p in dirs if p.name == only_topic]
        if not dirs:
            raise SystemExit(f"Unknown topic slug: {only_topic!r}")
    return dirs


def validate_notebook(path: Path, failures: list[str]) -> tuple[bool, int]:
    """Validate nbformat 4.5 JSON structure, stripped outputs, and compile all code cells."""
    rel = str(path.relative_to(ROOT))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(f"IPYNB {rel}: invalid JSON ({exc})")
        return False, 0

    if not isinstance(data, dict):
        failures.append(f"IPYNB {rel}: root must be a JSON object")
        return False, 0

    nbformat = data.get("nbformat")
    nbformat_minor = data.get("nbformat_minor")
    if nbformat != 4 or not isinstance(nbformat_minor, int) or nbformat_minor < 5:
        failures.append(
            f"IPYNB {rel}: expected nbformat >= 4.5, got {nbformat!r}.{nbformat_minor!r}"
        )
        return False, 0

    if not isinstance(data.get("metadata"), dict):
        failures.append(f"IPYNB {rel}: missing or invalid metadata object")
        return False, 0

    cells = data.get("cells")
    if not isinstance(cells, list) or not cells:
        failures.append(f"IPYNB {rel}: cells must be a non-empty list")
        return False, 0

    seen_ids: set[str] = set()
    code_cells = 0
    ok = True
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict):
            failures.append(f"IPYNB {rel} cell[{idx}]: must be an object")
            ok = False
            continue

        ctype = cell.get("cell_type")
        if ctype not in {"markdown", "code", "raw"}:
            failures.append(f"IPYNB {rel} cell[{idx}]: invalid cell_type {ctype!r}")
            ok = False
            continue

        cid = cell.get("id")
        if not isinstance(cid, str) or not cid:
            failures.append(f"IPYNB {rel} cell[{idx}]: missing nbformat 4.5 cell id")
            ok = False
        elif cid in seen_ids:
            failures.append(f"IPYNB {rel} cell[{idx}]: duplicate cell id {cid!r}")
            ok = False
        else:
            seen_ids.add(cid)

        src = cell.get("source")
        if isinstance(src, list):
            if not all(isinstance(line, str) for line in src):
                failures.append(f"IPYNB {rel} cell[{idx}]: non-string entry in source list")
                ok = False
                continue
            code_text = "".join(src)
        elif isinstance(src, str):
            code_text = src
        else:
            failures.append(f"IPYNB {rel} cell[{idx}]: invalid source type")
            ok = False
            continue

        if ctype == "code":
            code_cells += 1
            if cell.get("outputs") != [] or cell.get("execution_count") is not None:
                failures.append(
                    f"IPYNB {rel} cell[{idx}] ({cid}): outputs and execution_count must be stripped"
                )
                ok = False
            # Strip IPython magic/shell/help lines if any before pure-Python compile()
            py_lines = [
                ln for ln in code_text.splitlines()
                if not ln.lstrip().startswith(("%", "!", "?")) and not ln.rstrip().endswith("?")
            ]
            try:
                compile("\n".join(py_lines), f"{rel}::cell[{idx}]", "exec")
            except SyntaxError as exc:
                failures.append(f"IPYNB {rel} cell[{idx}] ({cid}): syntax error ({exc})")
                ok = False

    return ok, code_cells


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-training",
        action="store_true",
        help="Also run the 4 looped-models CPU Transformer training scripts (~3.5 min).",
    )
    parser.add_argument(
        "--topic",
        help="Limit checks to one topic slug (e.g. jupyter).",
    )
    args = parser.parse_args()

    topic_dirs = collect_topic_dirs(args.topic)
    failures: list[str] = []

    # 1. Syntax-check every .py file in scope
    py_files = [ROOT / "shared" / "load_lfm25.py", ROOT / "verify_all.py"]
    for td in topic_dirs:
        py_files.extend(sorted(td.rglob("*.py")))

    compiled = 0
    for path in py_files:
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
            compiled += 1
        except SyntaxError as exc:
            failures.append(f"SYNTAX {path.relative_to(ROOT)}: {exc}")
    print(f"[1/4] Syntax check (compile): {compiled}/{len(py_files)} passed")

    # 2. Run Track 1 pure-Python stdlib scripts
    ran = 0
    skipped_training = 0
    t0_all = time.perf_counter()
    for td in topic_dirs:
        # Track 1 scripts live directly in topics/<slug>/*.py
        for script in sorted(td.glob("*.py")):
            rel = str(script.relative_to(ROOT))
            if rel in TRAINING_SCRIPTS and not args.with_training:
                skipped_training += 1
                continue
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-B", script.name],
                cwd=str(td),
                capture_output=True,
                text=True,
                timeout=300,
            )
            dt = time.perf_counter() - t0
            ran += 1
            if proc.returncode != 0 or proc.stderr.strip():
                failures.append(
                    f"RUN {rel} (exit={proc.returncode}, {dt:.2f}s): {proc.stderr.strip()[:200]}"
                )
            elif rel in TRAINING_SCRIPTS:
                print(f"      TRAIN PASS {rel} ({dt:.1f}s)")
    elapsed = time.perf_counter() - t0_all
    print(
        f"[2/4] Track 1 execution: {ran} passed in {elapsed:.2f}s"
        + (f" ({skipped_training} CPU training scripts skipped; pass --with-training to run)" if skipped_training else "")
    )

    # 3. Verify audited SHA-256 hashes (looped-models and jupyter when in scope)
    suite_summaries: list[str] = []
    for slug, manifest in AUDITED_SHA256_SUITES:
        suite_dir = TOPICS_DIR / slug
        if suite_dir not in topic_dirs:
            continue
        matched = 0
        for name, expected in manifest.items():
            target = suite_dir / name
            if not target.is_file():
                failures.append(f"SHA256 topics/{slug}/{name}: missing file")
                continue
            actual = sha256_file(target)
            if actual != expected:
                failures.append(
                    f"SHA256 topics/{slug}/{name}: expected {expected[:12]}, got {actual[:12]}"
                )
            else:
                matched += 1
        suite_summaries.append(f"{slug} {matched}/{len(manifest)}")
    if suite_summaries:
        print(f"[3/4] Audited SHA-256 check: {', '.join(suite_summaries)} matched")
    else:
        print("[3/4] Audited SHA-256 check: skipped (no audited SHA-256 topic in --topic filter)")

    # 4. Validate Jupyter notebooks (.ipynb JSON, nbformat 4.5, stripped outputs, code-cell compile)
    nb_files: list[Path] = []
    for td in topic_dirs:
        nb_files.extend(sorted(td.rglob("*.ipynb")))
    if nb_files:
        nb_passed = 0
        total_code_cells = 0
        for nb_path in nb_files:
            ok, n_code = validate_notebook(nb_path, failures)
            total_code_cells += n_code
            if ok:
                nb_passed += 1
        print(
            f"[4/4] Notebook validation (nbformat 4.5 + compile): "
            f"{nb_passed}/{len(nb_files)} notebooks ({total_code_cells} code cells) passed"
        )
    else:
        print("[4/4] Notebook validation: skipped (no .ipynb files in --topic filter)")

    if failures:
        print("\nFAILURES:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\nALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
