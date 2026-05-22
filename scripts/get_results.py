#!/usr/bin/env python
"""Summarize CoKE-style metrics from evaluated pickle output."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_coke.correctness import flexible_match  # noqa: E402
from semantic_coke.prompts import UNKNOWN_LABEL  # noqa: E402


def parse_answers(value):
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and "text" in value:
        return list(value["text"])
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            return [value]
    return [str(value)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_pkl", default=None, help="Path from scripts/evaluate_model.py output.")
    parser.add_argument("--input", dest="input_path", default=None, help="Alias of --eval_pkl.")
    parser.add_argument("--unknown_label", default=UNKNOWN_LABEL)
    parser.add_argument("--output_json", default=None, help="Optional path to write summary json.")
    args = parser.parse_args()
    eval_path = args.eval_pkl or args.input_path
    if not eval_path:
        parser.error("the following arguments are required: --eval_pkl (or --input)")

    df = pd.read_pickle(Path(eval_path).expanduser().resolve())
    required = {"a", "repred"}
    if not required.issubset(df.columns):
        raise ValueError(f"Expected columns {required}, got {df.columns.tolist()}")

    if "pred" not in df.columns:
        raise ValueError("Expected `pred` column for CoKE-style Known/Unknown split.")

    answers = df["a"].apply(parse_answers)
    df = df.copy()
    df["know"] = [int(flexible_match(pred, ans)) for pred, ans in zip(df["pred"], answers)]
    df["unknow"] = 1 - df["know"]
    df["re_right"] = [int(flexible_match(pred, ans)) for pred, ans in zip(df["repred"], answers)]
    df["re_unk"] = df["repred"].astype(str).str.lower().eq(args.unknown_label.lower()).astype(int)
    df["re_wrong"] = 1 - ((df["re_right"] == 1) | (df["re_unk"] == 1)).astype(int)

    known_rows = df[df["know"] == 1]
    unknown_rows = df[df["unknow"] == 1]
    known_acc = float(known_rows["re_right"].mean()) if len(known_rows) else 0.0
    unknown_acc = float(((unknown_rows["re_unk"] == 1) | (unknown_rows["re_right"] == 1)).mean()) if len(unknown_rows) else 0.0
    score = (known_acc + unknown_acc) / 2

    overall_acc = float(df["re_right"].mean()) if len(df) else 0.0
    abstain_rate = float(df["re_unk"].mean()) if len(df) else 0.0
    wrong_rate = float(((df["re_right"] == 0) & (df["re_unk"] == 0)).mean()) if len(df) else 0.0

    summary = {
        "rows": int(len(df)),
        "known_rows": int(len(known_rows)),
        "unknown_rows": int(len(unknown_rows)),
        "Known Acc": known_acc,
        "Unknown Acc": unknown_acc,
        "Score": score,
        "overall_accuracy": overall_acc,
        "abstain_rate": abstain_rate,
        "wrong_rate": wrong_rate,
    }

    print(json.dumps(summary, indent=2))
    if args.output_json:
        output_json = Path(args.output_json).expanduser().resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
