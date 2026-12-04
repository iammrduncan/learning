#!/usr/bin/env python3
"""Verify the Custom Silicon Book companion code repository.

Default mode (no external dependencies, runs in ~1-2 seconds):
  1. Syntax-checks (py_compile) every .py file in the repository (Track 1, 2, 3).
  2. Executes all fast Track 1 pure-Python stdlib scripts (40 scripts across 8 topics).
  3. Verifies audited SHA-256 checksums for all 8 looped-models scripts.

Optional flags:
  --with-training   Also execute the 4 pure-Python CPU Transformer training scripts
                    in topics/looped-models/ (~3.5 minutes total on one CPU core).
  --topic <slug>    Verify only a single topic slug (e.g. --topic looped-models).
"""

from __future__ import annotations

import argparse
import hashlib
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


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_topic_dirs(only_topic: str | None) -> list[Path]:
    dirs = sorted(p for p in TOPICS_DIR.iterdir() if p.is_dir())
    if only_topic:
        dirs = [p for p in dirs if p.name == only_topic]
        if not dirs:
            raise SystemExit(f"Unknown topic slug: {only_topic!r}")
    return dirs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-training",
        action="store_true",
        help="Also run the 4 looped-models CPU Transformer training scripts (~3.5 min).",
    )
    parser.add_argument(
        "--topic",
        help="Limit checks to one topic slug (e.g. how-an-ai-writes-a-reply).",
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
    print(f"[1/3] Syntax check (compile): {compiled}/{len(py_files)} passed")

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
        f"[2/3] Track 1 execution: {ran} passed in {elapsed:.2f}s"
        + (f" ({skipped_training} CPU training scripts skipped; pass --with-training to run)" if skipped_training else "")
    )

    # 3. Verify audited looped-models SHA-256 hashes (when in scope)
    lm_dir = TOPICS_DIR / "looped-models"
    if lm_dir in topic_dirs:
        checked = 0
        for name, expected in LOOPED_MODELS_SHA256.items():
            actual = sha256_file(lm_dir / name)
            checked += 1
            if actual != expected:
                failures.append(
                    f"SHA256 topics/looped-models/{name}: expected {expected[:12]}, got {actual[:12]}"
                )
        print(f"[3/3] Audited SHA-256 check (looped-models): {checked}/{len(LOOPED_MODELS_SHA256)} matched")
    else:
        print("[3/3] Audited SHA-256 check: skipped (looped-models not in --topic filter)")

    if failures:
        print("\nFAILURES:")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\nALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
