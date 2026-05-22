#!/usr/bin/env python
"""Evaluate checkpoint shards in parallel across multiple GPUs and merge metrics."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_checkpoints.py"


def parse_gpu_ids(value: str) -> list[str]:
    gpu_ids = [item.strip() for item in value.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpu_ids must contain at least one GPU id.")
    return gpu_ids


def parse_step(path: Path) -> int | None:
    if not path.name.startswith("checkpoint-"):
        return None
    try:
        return int(path.name.split("-")[-1])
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


def select_keep_steps(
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
        best = metrics.sort_values(keep_best_by, ascending=False).iloc[0]
        keep_steps.add(int(best["step"]))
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
    parser.add_argument("--gpu_ids", default="0,1,2,3")
    parser.add_argument("--checkpoint_type", default="lora", choices=["lora", "full"])
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--unknown_label", default="Unknow")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument("--keep_every", type=int, default=None)
    parser.add_argument("--keep_best_by", default=None)
    parser.add_argument("--keep_last", action="store_true")
    parser.add_argument("--delete_unkept_checkpoints", action="store_true")
    args = parser.parse_args()

    gpu_ids = parse_gpu_ids(args.gpu_ids)
    checkpoints = find_checkpoints(Path(args.checkpoint_dir).expanduser().resolve())
    if not checkpoints:
        raise ValueError(f"No checkpoint-* directories found in {args.checkpoint_dir}")
    num_shards = min(len(gpu_ids), len(checkpoints))
    gpu_ids = gpu_ids[:num_shards]
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_root = output_dir / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)

    processes = []
    for shard_id, gpu_id in enumerate(gpu_ids):
        shard_dir = shard_root / f"shard_{shard_id}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(EVAL_SCRIPT),
            "--base_model",
            args.base_model,
            "--checkpoint_dir",
            args.checkpoint_dir,
            "--eval_data",
            args.eval_data,
            "--output_dir",
            str(shard_dir),
            "--checkpoint_type",
            args.checkpoint_type,
            "--max_new_tokens",
            str(args.max_new_tokens),
            "--batch_size",
            str(args.batch_size),
            "--torch_dtype",
            args.torch_dtype,
            "--unknown_label",
            args.unknown_label,
            "--num_shards",
            str(num_shards),
            "--shard_id",
            str(shard_id),
        ]
        if args.skip_existing:
            cmd.append("--skip_existing")
        if args.save_predictions:
            cmd.append("--save_predictions")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        log_path = shard_root / f"shard_{shard_id}.log"
        print(f"Launching checkpoint eval shard {shard_id}/{num_shards - 1} on GPU {gpu_id}")
        log_file = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        processes.append((process, log_file, log_path, shard_id))

    failed = []
    for process, log_file, log_path, shard_id in processes:
        return_code = process.wait()
        log_file.close()
        if return_code != 0:
            failed.append((shard_id, return_code, log_path))

    if failed:
        for shard_id, return_code, log_path in failed:
            print(f"Shard {shard_id} failed with code {return_code}. Log: {log_path}", file=sys.stderr)
        raise SystemExit(1)

    frames = []
    for shard_id in range(num_shards):
        metrics_path = shard_root / f"shard_{shard_id}" / "checkpoint_metrics.csv"
        if metrics_path.exists():
            frames.append(pd.read_csv(metrics_path))
    if not frames:
        raise ValueError(f"No shard metrics found under {shard_root}")

    merged = pd.concat(frames, ignore_index=True).sort_values("step").reset_index(drop=True)
    metrics_csv = output_dir / "checkpoint_metrics.csv"
    metrics_jsonl = output_dir / "checkpoint_metrics.jsonl"
    merged.to_csv(metrics_csv, index=False)
    with metrics_jsonl.open("w", encoding="utf-8") as handle:
        for record in merged.to_dict("records"):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    cleanup_summary = {}
    if args.delete_unkept_checkpoints:
        keep_steps = select_keep_steps(
            merged,
            checkpoints,
            keep_every=args.keep_every,
            keep_best_by=args.keep_best_by,
            keep_last=args.keep_last,
        )
        deleted = cleanup_checkpoints(checkpoints, keep_steps)
        cleanup_summary = {"kept_steps": sorted(keep_steps), "deleted_checkpoints": deleted}

    summary = {
        "num_shards": num_shards,
        "num_metrics": len(merged),
        "metrics_csv": str(metrics_csv),
        "metrics_jsonl": str(metrics_jsonl),
        **cleanup_summary,
    }
    (output_dir / "checkpoint_eval_multigpu_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
