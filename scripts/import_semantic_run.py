#!/usr/bin/env python
"""Convert a semantic_uncertainty W&B run directory into a signal dataframe."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_coke.confidence import token_probability_features  # noqa: E402


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def run_files_dir(path: Path) -> Path:
    if (path / "files").exists():
        return path / "files"
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True, help="W&B run directory or its files/ subdirectory.")
    parser.add_argument("--split", default="validation", choices=["validation", "train"])
    parser.add_argument("--output", required=True, help="Output signal dataframe pickle.")
    args = parser.parse_args()

    files_dir = run_files_dir(Path(args.run_dir).expanduser().resolve())
    generations = load_pickle(files_dir / f"{args.split}_generations.pkl")
    uncertainty_path = files_dir / "uncertainty_measures.pkl"
    uncertainty = load_pickle(uncertainty_path) if uncertainty_path.exists() else {}
    measures = uncertainty.get("uncertainty_measures", {})

    rows = []
    ordered_ids = list(generations.keys())
    for pos, example_id in enumerate(ordered_ids):
        item = generations[example_id]
        most_likely = item["most_likely_answer"]
        responses = item.get("responses", [])
        answers = item.get("reference", {}).get("answers", {}).get("text", [])

        row = {
            "id": example_id,
            "source_split": args.split,
            "source_index": pos,
            "q": item["question"],
            "context": item.get("context"),
            "a": answers,
            "pred": most_likely["response"],
            "pred_token_log_likelihoods": most_likely["token_log_likelihoods"],
            "responses": [response[0] for response in responses],
            "response_token_log_likelihoods": [response[1] for response in responses],
            "is_correct": int(most_likely.get("accuracy", 0.0) >= 0.5),
            "max_f1": most_likely.get("accuracy", 0.0),
        }
        row.update(token_probability_features(most_likely["token_log_likelihoods"]))

        if "semantic_ids" in uncertainty and pos < len(uncertainty["semantic_ids"]):
            row["semantic_ids"] = uncertainty["semantic_ids"][pos]
        for key in ["semantic_entropy", "cluster_assignment_entropy", "regular_entropy", "p_false"]:
            values = measures.get(key)
            if values is not None and pos < len(values):
                row[key] = values[pos]
        rows.append(row)

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_pickle(output)
    print(f"Saved {len(df)} rows to {output}")
    print(f"Columns: {df.columns.tolist()}")


if __name__ == "__main__":
    main()
