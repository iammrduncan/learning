"""Reusable Training Run Analyzer helper functions for M8 (%autoreload 2).

Practice editing this file while a notebook is open in JupyterLab:

    %load_ext autoreload
    %autoreload 2

    import helpers
    raw_rows, missing = helpers.load_runs("training_runs.csv")
    clean = helpers.clean_runs(raw_rows)
    stats = helpers.score_runs(clean, target_acc=0.85)
    print(stats)

Change a return string below, save this file, and re-run your notebook cell
without restarting the kernel to see %autoreload 2 pick up your edit live.
"""

from __future__ import annotations

import csv
from pathlib import Path


def load_runs(csv_path: str | Path = "training_runs.csv") -> tuple[list[dict[str, str]], list[str]]:
    """Read raw training run rows from CSV and list any run IDs missing val_acc."""
    raw_rows: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            raw_rows.append(row)

    missing: list[str] = []
    for row in raw_rows:
        if row["val_acc"] == "":
            missing.append(row["run_id"])

    return raw_rows, missing


def clean_runs(raw_rows: list[dict[str, str]]) -> list[dict]:
    """Drop rows with blank val_acc and convert numeric columns safely."""
    clean: list[dict] = []
    for row in raw_rows:
        if row["val_acc"] != "":
            clean.append(
                {
                    "run_id": row["run_id"],
                    "lr": float(row["lr"]),
                    "batch_size": int(row["batch_size"]),
                    "val_acc": float(row["val_acc"]),
                }
            )
    return clean


def score_runs(clean: list[dict], target_acc: float = 0.85) -> dict:
    """Compute mean accuracy, winning run, and pass rate against target_acc."""
    if not clean:
        raise ValueError("No valid training runs to score.")

    scores: list[float] = []
    best = clean[0]
    passing: list[str] = []

    for row in clean:
        acc = row["val_acc"]
        scores.append(acc)
        if acc > best["val_acc"]:
            best = row
        if acc >= target_acc:
            passing.append(row["run_id"])

    mean_acc = sum(scores) / len(scores)
    pass_rate = 100.0 * len(passing) / len(clean)

    return {
        "valid_count": len(clean),
        "mean_acc": mean_acc,
        "best": best,
        "target_acc": target_acc,
        "passing": passing,
        "pass_rate": pass_rate,
    }


def pass_count(accs: list[float], cutoff: float) -> str:
    """Format a compact pass summary for a list of accuracy scores."""
    hits = 0
    for acc in accs:
        if acc >= cutoff:
            hits += 1
    pct = 100.0 * hits / len(accs) if accs else 0.0
    return f"{hits}/{len(accs)} pass ({pct:.1f}%, cutoff={cutoff:.2f})"
