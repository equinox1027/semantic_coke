#!/usr/bin/env python
"""Print a small summary of a signal or training dataframe."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Pickle dataframe to inspect.")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    df = pd.read_pickle(Path(args.path).expanduser())
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    for col in ["trainset", "label_source", "is_correct"]:
        if col in df.columns:
            print(f"\n{col}:")
            print(df[col].value_counts(dropna=False))

    preview_cols = [
        col
        for col in ["q", "pred", "output_text", "semantic_entropy", "is_correct", "trainset"]
        if col in df.columns
    ]
    if preview_cols:
        print("\nPreview:")
        print(df[preview_cols].head(args.n).to_string(index=False))


if __name__ == "__main__":
    main()
