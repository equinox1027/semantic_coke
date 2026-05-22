#!/usr/bin/env python
"""Keep only the best checkpoint according to a metrics CSV."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def checkpoint_step(path: Path) -> int | None:
    if not path.name.startswith("checkpoint-"):
        return None
    try:
        return int(path.name.split("-")[-1])
    except ValueError:
        return None


def find_checkpoints(checkpoint_dir: Path) -> dict[int, Path]:
    checkpoints = {}
    for path in checkpoint_dir.iterdir():
        if not path.is_dir():
            continue
        step = checkpoint_step(path)
        if step is not None:
            checkpoints[step] = path
    return checkpoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--metric", default="Score")
    parser.add_argument("--delete", action="store_true", help="Actually delete unkept checkpoints.")
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    metrics_csv = Path(args.metrics_csv).expanduser().resolve()
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"checkpoint_dir does not exist: {checkpoint_dir}")
    if not metrics_csv.exists():
        raise FileNotFoundError(f"metrics_csv does not exist: {metrics_csv}")

    metrics = pd.read_csv(metrics_csv)
    if "step" not in metrics.columns:
        raise ValueError("metrics_csv must contain a `step` column.")
    if args.metric not in metrics.columns:
        raise ValueError(f"metrics_csv does not contain metric column: {args.metric}")
    if len(metrics) == 0:
        raise ValueError("metrics_csv is empty.")

    best_row = metrics.sort_values(args.metric, ascending=False).iloc[0]
    best_step = int(best_row["step"])
    checkpoints = find_checkpoints(checkpoint_dir)
    if best_step not in checkpoints:
        raise ValueError(f"Best step {best_step} has no matching checkpoint under {checkpoint_dir}")

    delete_paths = [path for step, path in sorted(checkpoints.items()) if step != best_step]
    summary = {
        "checkpoint_dir": str(checkpoint_dir),
        "metrics_csv": str(metrics_csv),
        "metric": args.metric,
        "best_step": best_step,
        "best_metric": float(best_row[args.metric]),
        "kept_checkpoint": str(checkpoints[best_step]),
        "delete": args.delete,
        "num_deleted": len(delete_paths) if args.delete else 0,
        "num_would_delete": len(delete_paths),
        "unkept_checkpoints": [str(path) for path in delete_paths],
    }

    if args.delete:
        for path in delete_paths:
            shutil.rmtree(path)
        summary_path = checkpoint_dir / "keep_best_checkpoint_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not args.delete:
        print("Dry run only. Re-run with --delete to remove unkept checkpoints.")


if __name__ == "__main__":
    main()
