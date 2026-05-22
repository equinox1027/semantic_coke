#!/usr/bin/env python
"""Launch sharded signal generation across multiple GPUs and merge outputs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATE_SCRIPT = PROJECT_ROOT / "scripts" / "generate_signals.py"
MERGE_SCRIPT = PROJECT_ROOT / "scripts" / "merge_signal_shards.py"


def parse_gpu_ids(value: str) -> list[str]:
    gpu_ids = [item.strip() for item in value.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpu_ids must contain at least one GPU id.")
    return gpu_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Merged output signal pickle.")
    parser.add_argument("--csv_output", default=None, help="Optional merged CSV preview.")
    parser.add_argument("--gpu_ids", default="0,1,2,3", help="Comma-separated physical GPU ids.")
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
    args = parser.parse_args()

    gpu_ids = parse_gpu_ids(args.gpu_ids)
    num_shards = len(gpu_ids)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = output.parent / f"{output.stem}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = []
    processes = []
    for shard_id, gpu_id in enumerate(gpu_ids):
        shard_path = shard_dir / f"{output.stem}_shard{shard_id}.pkl"
        shard_paths.append(shard_path)
        cmd = [
            sys.executable,
            str(GENERATE_SCRIPT),
            "--dataset",
            args.dataset,
            "--split",
            args.split,
            "--num_samples",
            str(args.num_samples),
            "--random_seed",
            str(args.random_seed),
            "--model_name",
            args.model_name,
            "--model_max_new_tokens",
            str(args.model_max_new_tokens),
            "--low_temperature",
            str(args.low_temperature),
            "--num_generations",
            str(args.num_generations),
            "--high_temperature",
            str(args.high_temperature),
            "--num_few_shot",
            str(args.num_few_shot),
            "--entailment_model",
            args.entailment_model,
            "--correctness_mode",
            args.correctness_mode,
            "--correctness_f1_threshold",
            str(args.correctness_f1_threshold),
            "--num_shards",
            str(num_shards),
            "--shard_id",
            str(shard_id),
            "--output",
            str(shard_path),
        ]
        if args.semantic_repo_path:
            cmd.extend(["--semantic_repo_path", args.semantic_repo_path])
        if args.no_condition_on_question:
            cmd.append("--no_condition_on_question")
        if args.no_strict_entailment:
            cmd.append("--no_strict_entailment")

        log_path = shard_dir / f"{output.stem}_shard{shard_id}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        print(f"Launching shard {shard_id}/{num_shards - 1} on GPU {gpu_id}: {shard_path}")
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

    merge_cmd = [
        sys.executable,
        str(MERGE_SCRIPT),
        "--inputs",
        *[str(path) for path in shard_paths],
        "--output",
        str(output),
    ]
    if args.csv_output:
        merge_cmd.extend(["--csv_output", str(Path(args.csv_output).expanduser().resolve())])
    subprocess.run(merge_cmd, cwd=str(PROJECT_ROOT), check=True)
    print(f"Merged {num_shards} shards into {output}")


if __name__ == "__main__":
    main()
