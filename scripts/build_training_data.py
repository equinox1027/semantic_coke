#!/usr/bin/env python
"""Build CoKE-compatible known/unknown training data from signal dataframe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_coke.labeling import (  # noqa: E402
    add_semantic_labels_all_labeled,
    add_semantic_labels,
    add_semantic_labels_balanced,
    add_semantic_labels_fixed_counts,
    add_token_probability_labels,
    keep_training_rows,
)
from semantic_coke.preprocessing import tokenize_training_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", required=True, help="Input signal dataframe pickle.")
    parser.add_argument("--output", required=True, help="Output tokenized training dataframe pickle.")
    parser.add_argument("--labeled_output", default=None, help="Optional output for labeled rows before tokenization.")
    parser.add_argument("--tokenizer_name", required=True, help="HF model/tokenizer path.")
    parser.add_argument("--policy", default="semantic", choices=["semantic", "token"])
    parser.add_argument("--selection_policy", default="quantile", choices=["quantile", "all_labeled", "balanced", "fixed_counts"])
    parser.add_argument("--entropy_col", default="semantic_entropy")
    parser.add_argument("--known_quantile", type=float, default=0.2)
    parser.add_argument("--unknown_quantile", type=float, default=0.8)
    parser.add_argument("--target_known_fraction", type=float, default=0.6)
    parser.add_argument("--known_count", type=int, default=1000)
    parser.add_argument("--unknown_count", type=int, default=500)
    parser.add_argument("--known_pick", default="low_entropy", choices=["low_entropy", "high_entropy"])
    parser.add_argument("--unknown_pick", default="high_entropy", choices=["low_entropy", "high_entropy"])
    parser.add_argument(
        "--unknown_candidate_policy",
        default="wrong_only",
        choices=["all_high_or_low_wrong", "wrong_only"],
    )
    parser.add_argument(
        "--unknown_priority",
        default="low_wrong_then_high_entropy",
        choices=["low_wrong_then_high_entropy", "high_entropy"],
    )
    parser.add_argument("--no_include_low_entropy_wrong", action="store_true")
    parser.add_argument("--token_signal_col", default="pred_minprobs")
    parser.add_argument("--token_known_fraction", type=float, default=0.2)
    parser.add_argument("--token_unknown_fraction", type=float, default=0.1)
    parser.add_argument("--unknown_label", default="Unknow")
    parser.add_argument("--max_token", type=int, default=250)
    parser.add_argument("--no_require_correct_for_known", action="store_true")
    parser.add_argument("--no_low_entropy_wrong_to_unknown", action="store_true")
    args = parser.parse_args()

    df = pd.read_pickle(Path(args.signals).expanduser())
    if args.policy == "semantic":
        if args.selection_policy == "quantile":
            labeled = add_semantic_labels(
                df,
                entropy_col=args.entropy_col,
                known_quantile=args.known_quantile,
                unknown_quantile=args.unknown_quantile,
                require_correct_for_known=not args.no_require_correct_for_known,
                low_entropy_wrong_to_unknown=not args.no_low_entropy_wrong_to_unknown,
                unknown_label=args.unknown_label,
            )
        elif args.selection_policy == "balanced":
            labeled = add_semantic_labels_balanced(
                df,
                entropy_col=args.entropy_col,
                known_quantile=args.known_quantile,
                unknown_quantile=args.unknown_quantile,
                target_known_fraction=args.target_known_fraction,
                unknown_candidate_policy=args.unknown_candidate_policy,
                unknown_priority=args.unknown_priority,
                include_low_entropy_wrong=not args.no_include_low_entropy_wrong,
                unknown_label=args.unknown_label,
            )
        elif args.selection_policy == "fixed_counts":
            labeled = add_semantic_labels_fixed_counts(
                df,
                entropy_col=args.entropy_col,
                known_count=args.known_count,
                unknown_count=args.unknown_count,
                known_pick=args.known_pick,
                unknown_pick=args.unknown_pick,
                unknown_label=args.unknown_label,
            )
        else:
            labeled = add_semantic_labels_all_labeled(
                df,
                entropy_col=args.entropy_col,
                require_correct_column=True,
                unknown_label=args.unknown_label,
            )
    else:
        labeled = add_token_probability_labels(
            df,
            signal_col=args.token_signal_col,
            known_fraction=args.token_known_fraction,
            unknown_fraction=args.token_unknown_fraction,
            unknown_label=args.unknown_label,
        )

    train_rows = keep_training_rows(labeled)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    tokenized = tokenize_training_rows(train_rows, tokenizer, max_token=args.max_token)

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenized.to_pickle(output)

    if args.labeled_output:
        labeled_output = Path(args.labeled_output).expanduser().resolve()
        labeled_output.parent.mkdir(parents=True, exist_ok=True)
        labeled.to_pickle(labeled_output)

    summary = {
        "input_rows": len(df),
        "labeled_rows": len(labeled),
        "discard_rows": int((labeled["trainset"] == "discard").sum()) if "trainset" in labeled else 0,
        "selected_rows": len(train_rows),
        "tokenized_rows": len(tokenized),
        "policy": args.policy,
        "selection_policy": args.selection_policy,
        "trainset_counts": tokenized["trainset"].value_counts().to_dict() if len(tokenized) else {},
        "label_source_counts": tokenized["label_source"].value_counts().to_dict() if len(tokenized) else {},
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved tokenized training data to {output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
