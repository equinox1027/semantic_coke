#!/usr/bin/env python
"""Merge signal dataframe shards and optionally export a CSV preview."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def write_preview_csv(df: pd.DataFrame, csv_output: Path) -> None:
    preview_df = df.copy()
    preview_df["a"] = preview_df["a"].apply(json.dumps)
    max_responses = int(preview_df["responses"].apply(len).max()) if len(preview_df) else 0
    for idx in range(max_responses):
        preview_df[f"response_{idx}"] = preview_df["responses"].apply(
            lambda responses, i=idx: responses[i] if i < len(responses) else ""
        )

    csv_columns = [
        "id",
        "dataset",
        "source_split",
        "source_index",
        "q",
        "a",
        "pred",
        *[f"response_{idx}" for idx in range(max_responses)],
        "semantic_entropy",
        "cluster_assignment_entropy",
        "regular_entropy",
        "is_correct",
        "max_f1",
        "pred_minprobs",
        "pred_meanprobs",
    ]
    available_columns = [col for col in csv_columns if col in preview_df.columns]
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    preview_df[available_columns].to_csv(csv_output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Input shard pickle files.")
    parser.add_argument("--output", required=True, help="Merged output pickle.")
    parser.add_argument("--csv_output", default=None, help="Optional merged CSV preview.")
    args = parser.parse_args()

    frames = [pd.read_pickle(Path(path).expanduser()) for path in args.inputs]
    merged = pd.concat(frames, ignore_index=True)
    if "source_index" in merged.columns:
        merged = merged.sort_values("source_index", kind="stable").reset_index(drop=True)

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_pickle(output)

    if args.csv_output:
        write_preview_csv(merged, Path(args.csv_output).expanduser().resolve())

    summary = {
        "rows": len(merged),
        "inputs": [str(Path(path).expanduser()) for path in args.inputs],
        "output": str(output),
        "csv_output": str(Path(args.csv_output).expanduser().resolve()) if args.csv_output else None,
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
