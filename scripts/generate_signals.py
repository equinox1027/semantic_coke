#!/usr/bin/env python
"""Generate answer samples and semantic-entropy signals from scratch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_coke.entropy import load_entailment_model  # noqa: E402
from semantic_coke.generation import generate_signal_dataframe  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output signal dataframe pickle.")
    parser.add_argument("--csv_output", default=None, help="Optional flattened CSV preview path.")
    parser.add_argument("--dataset", default="trivia_qa")
    parser.add_argument("--split", default="validation", choices=["train", "validation"])
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--random_seed", type=int, default=10)
    parser.add_argument("--model_name", default="Llama-2-7b-chat")
    parser.add_argument("--model_max_new_tokens", type=int, default=50)
    parser.add_argument("--low_temperature", type=float, default=0.1)
    parser.add_argument("--num_generations", type=int, default=10)
    parser.add_argument("--high_temperature", type=float, default=1.0)
    parser.add_argument("--num_few_shot", type=int, default=5)
    parser.add_argument("--entailment_model", default="deberta")
    parser.add_argument("--semantic_repo_path", default=None)
    parser.add_argument("--correctness_mode", default="f1", choices=["f1", "exact", "flexible"])
    parser.add_argument("--correctness_f1_threshold", type=float, default=0.5)
    parser.add_argument("--no_condition_on_question", action="store_true")
    parser.add_argument("--no_strict_entailment", action="store_true")
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of generation shards.")
    parser.add_argument("--shard_id", type=int, default=0, help="Current shard id, 0-indexed.")
    args = parser.parse_args()

    entailment_model = load_entailment_model(
        args.entailment_model,
        semantic_repo_path=args.semantic_repo_path,
    )
    df = generate_signal_dataframe(
        dataset_name=args.dataset,
        split=args.split,
        num_samples=args.num_samples,
        random_seed=args.random_seed,
        model_name=args.model_name,
        model_max_new_tokens=args.model_max_new_tokens,
        num_generations=args.num_generations,
        low_temperature=args.low_temperature,
        temperature=args.high_temperature,
        entailment_model=entailment_model,
        num_few_shot=args.num_few_shot,
        correctness_mode=args.correctness_mode,
        correctness_f1_threshold=args.correctness_f1_threshold,
        condition_on_question=not args.no_condition_on_question,
        strict_entailment=not args.no_strict_entailment,
        semantic_repo_path=args.semantic_repo_path,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
    )

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(output)
    if args.csv_output:
        csv_output = Path(args.csv_output).expanduser().resolve()
        csv_output.parent.mkdir(parents=True, exist_ok=True)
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
        preview_df[available_columns].to_csv(csv_output, index=False)
    summary = {
        "rows": len(df),
        "dataset": args.dataset,
        "split": args.split,
        "model_name": args.model_name,
        "low_temperature": args.low_temperature,
        "high_temperature": args.high_temperature,
        "num_generations": args.num_generations,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "semantic_entropy_mean": float(df["semantic_entropy"].mean()) if len(df) else None,
        "correct_rate": float(df["is_correct"].mean()) if "is_correct" in df and len(df) else None,
        "pickle_output": str(output),
        "csv_output": str(Path(args.csv_output).expanduser().resolve()) if args.csv_output else None,
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(df)} rows to {output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
