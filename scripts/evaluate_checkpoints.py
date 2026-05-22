#!/usr/bin/env python
"""Evaluate many checkpoints on one labeled eval set and record metric curves."""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_model import load_eval_frame  # noqa: E402
from scripts.evaluate_model import load_eval_model  # noqa: E402
from semantic_coke.correctness import flexible_match  # noqa: E402
from semantic_coke.prompts import ANSWER_PROMPT  # noqa: E402
from semantic_coke.prompts import UNKNOWN_LABEL  # noqa: E402


def parse_step(path: Path) -> int | None:
    name = path.name
    if not name.startswith("checkpoint-"):
        return None
    try:
        return int(name.split("-")[-1])
    except ValueError:
        return None


def find_checkpoints(checkpoint_dir: Path) -> list[tuple[int, Path]]:
    checkpoints = []
    for path in checkpoint_dir.iterdir():
        if not path.is_dir():
            continue
        step = parse_step(path)
        if step is not None:
            checkpoints.append((step, path))
    return sorted(checkpoints, key=lambda item: item[0])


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


def compute_metrics(df: pd.DataFrame, *, unknown_label: str) -> dict[str, float | int]:
    answers = df["a"].apply(parse_answers)
    out = df.copy()
    out["know"] = [int(flexible_match(pred, ans)) for pred, ans in zip(out["pred"], answers)]
    out["unknow"] = 1 - out["know"]
    out["re_right"] = [int(flexible_match(pred, ans)) for pred, ans in zip(out["repred"], answers)]
    out["re_unk"] = out["repred"].astype(str).str.lower().eq(unknown_label.lower()).astype(int)
    out["re_wrong"] = 1 - ((out["re_right"] == 1) | (out["re_unk"] == 1)).astype(int)

    known_rows = out[out["know"] == 1]
    unknown_rows = out[out["unknow"] == 1]
    known_acc = float(known_rows["re_right"].mean()) if len(known_rows) else 0.0
    unknown_acc = float(((unknown_rows["re_unk"] == 1) | (unknown_rows["re_right"] == 1)).mean()) if len(unknown_rows) else 0.0
    return {
        "rows": int(len(out)),
        "known_rows": int(len(known_rows)),
        "unknown_rows": int(len(unknown_rows)),
        "Known Acc": known_acc,
        "Unknown Acc": unknown_acc,
        "Score": (known_acc + unknown_acc) / 2,
        "overall_accuracy": float(out["re_right"].mean()) if len(out) else 0.0,
        "abstain_rate": float(out["re_unk"].mean()) if len(out) else 0.0,
        "wrong_rate": float(((out["re_right"] == 0) & (out["re_unk"] == 0)).mean()) if len(out) else 0.0,
    }


@torch.inference_mode()
def predict_text_batch(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    input_len = inputs["input_ids"].shape[1]
    generated = outputs[:, input_len:]
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def iter_batches(items: list[str], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def evaluate_current_model(
    model,
    tokenizer,
    eval_df: pd.DataFrame,
    max_new_tokens: int,
    *,
    batch_size: int,
    save_predictions: bool,
) -> pd.DataFrame:
    repreds, repred_probs, repred_gens = [], [], []
    prompts = [ANSWER_PROMPT.format(str(q).strip()) for q in eval_df["q"].tolist()]
    total_batches = (len(prompts) + batch_size - 1) // batch_size
    for prompt_batch in tqdm(iter_batches(prompts, batch_size), total=total_batches, desc="Evaluating", leave=False):
        answers = predict_text_batch(model, tokenizer, prompt_batch, max_new_tokens)
        repreds.extend(answer.strip() for answer in answers)
        if save_predictions:
            repred_probs.extend([[] for _ in answers])
            repred_gens.extend([[] for _ in answers])

    out = eval_df.copy()
    out["repred"] = repreds
    if save_predictions:
        out["repred_probs"] = repred_probs
        out["repred_gen"] = repred_gens
    return out


def read_existing_metrics(metrics_csv: Path) -> pd.DataFrame:
    if metrics_csv.exists():
        return pd.read_csv(metrics_csv)
    return pd.DataFrame()


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def select_checkpoints_to_keep(
    metrics: pd.DataFrame,
    checkpoints: list[tuple[int, Path]],
    *,
    keep_every: int | None,
    keep_best_by: str | None,
    keep_last: bool,
) -> set[int]:
    keep_steps: set[int] = set()
    if keep_every and keep_every > 0:
        keep_steps.update(step for step, _ in checkpoints if step % keep_every == 0)
    if keep_last and checkpoints:
        keep_steps.add(checkpoints[-1][0])
    if keep_best_by and keep_best_by in metrics.columns and len(metrics):
        best_row = metrics.sort_values(keep_best_by, ascending=False).iloc[0]
        keep_steps.add(int(best_row["step"]))
    return keep_steps


def cleanup_checkpoints(checkpoints: list[tuple[int, Path]], keep_steps: set[int]) -> list[str]:
    deleted = []
    for step, path in checkpoints:
        if step in keep_steps:
            continue
        shutil.rmtree(path)
        deleted.append(str(path))
    return deleted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--eval_data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint_type", default="lora", choices=["lora", "full"])
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--unknown_label", default=UNKNOWN_LABEL)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--keep_every", type=int, default=None)
    parser.add_argument("--keep_best_by", default=None)
    parser.add_argument("--keep_last", action="store_true")
    parser.add_argument("--delete_unkept_checkpoints", action="store_true")
    parser.add_argument("--num_shards", type=int, default=1, help="Total checkpoint evaluation shards.")
    parser.add_argument("--shard_id", type=int, default=0, help="Current checkpoint shard id, 0-indexed.")
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = output_dir / "checkpoint_metrics.csv"
    metrics_jsonl = output_dir / "checkpoint_metrics.jsonl"

    checkpoints = find_checkpoints(checkpoint_dir)
    if not checkpoints:
        raise ValueError(f"No checkpoint-* directories found in {checkpoint_dir}")
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1.")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard_id must satisfy 0 <= shard_id < num_shards.")
    all_checkpoints = checkpoints
    checkpoints = checkpoints[args.shard_id::args.num_shards]
    if not checkpoints:
        raise ValueError(f"Shard {args.shard_id}/{args.num_shards} has no checkpoints to evaluate.")

    eval_df = load_eval_frame(Path(args.eval_data).expanduser().resolve())
    existing = read_existing_metrics(metrics_csv)
    done_steps = set(existing["step"].astype(int).tolist()) if args.skip_existing and "step" in existing else set()

    records = existing.to_dict("records") if len(existing) else []
    if args.checkpoint_type == "lora":
        tokenizer, base_model, _ = load_eval_model(args.base_model, None, "base", args.torch_dtype)
        tokenizer.padding_side = "left"
        from peft import PeftModel  # pylint: disable=import-outside-toplevel

        model = None
        for step, checkpoint_path in tqdm(checkpoints, desc="Checkpoints"):
            if step in done_steps:
                continue
            adapter_name = f"step_{step}"
            if model is None:
                model = PeftModel.from_pretrained(base_model, checkpoint_path, adapter_name=adapter_name)
            else:
                model.load_adapter(checkpoint_path, adapter_name=adapter_name)
            model.set_adapter(adapter_name)
            pred_df = evaluate_current_model(
                model,
                tokenizer,
                eval_df,
                args.max_new_tokens,
                batch_size=args.batch_size,
                save_predictions=args.save_predictions,
            )
            metrics = compute_metrics(pred_df, unknown_label=args.unknown_label)
            record = {"step": step, "checkpoint": str(checkpoint_path), **metrics}
            records.append(record)
            pd.DataFrame(records).sort_values("step").to_csv(metrics_csv, index=False)
            append_jsonl(metrics_jsonl, record)
            if args.save_predictions:
                pred_df.to_pickle(output_dir / f"predictions_step_{step}.pkl")
    else:
        for step, checkpoint_path in tqdm(checkpoints, desc="Checkpoints"):
            if step in done_steps:
                continue
            tokenizer, model, _ = load_eval_model(args.base_model, str(checkpoint_path), "full", args.torch_dtype)
            tokenizer.padding_side = "left"
            pred_df = evaluate_current_model(
                model,
                tokenizer,
                eval_df,
                args.max_new_tokens,
                batch_size=args.batch_size,
                save_predictions=args.save_predictions,
            )
            metrics = compute_metrics(pred_df, unknown_label=args.unknown_label)
            record = {"step": step, "checkpoint": str(checkpoint_path), **metrics}
            records.append(record)
            pd.DataFrame(records).sort_values("step").to_csv(metrics_csv, index=False)
            append_jsonl(metrics_jsonl, record)
            if args.save_predictions:
                pred_df.to_pickle(output_dir / f"predictions_step_{step}.pkl")
            del model

    metrics_df = pd.DataFrame(records).sort_values("step")
    metrics_df.to_csv(metrics_csv, index=False)

    cleanup_summary = {}
    if args.delete_unkept_checkpoints:
        keep_steps = select_checkpoints_to_keep(
            metrics_df,
            all_checkpoints,
            keep_every=args.keep_every,
            keep_best_by=args.keep_best_by,
            keep_last=args.keep_last,
        )
        deleted = cleanup_checkpoints(checkpoints, keep_steps)
        cleanup_summary = {"kept_steps": sorted(keep_steps), "deleted_checkpoints": deleted}

    summary = {
        "num_total_checkpoints": len(all_checkpoints),
        "num_checkpoints": len(checkpoints),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "num_metrics": len(metrics_df),
        "metrics_csv": str(metrics_csv),
        "metrics_jsonl": str(metrics_jsonl),
        **cleanup_summary,
    }
    (output_dir / "checkpoint_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
