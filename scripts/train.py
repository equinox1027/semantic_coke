#!/usr/bin/env python
"""Train semantic_coke data with LoRA or full fine-tuning."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import Trainer
from transformers import TrainingArguments

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_coke.modeling import load_tokenizer_model  # noqa: E402


class PickleSFTDataset(Dataset):
    """Dataset wrapper for tokenized pickle rows."""

    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.rows = dataframe.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        input_ids = torch.tensor(row["input_ids"], dtype=torch.long)
        labels = torch.tensor(row["label"], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


@dataclass
class TrainSummary:
    rows: int
    eval_rows: int
    model_id: str
    use_lora: bool
    gradient_checkpointing: bool
    save_only_model: bool
    save_final_model: bool
    output_dir: str
    max_steps: int
    learning_rate: float


def maybe_enable_lora(model, use_lora: bool, lora_r: int, lora_alpha: int, lora_dropout: float):
    if not use_lora:
        return model
    from peft import LoraConfig  # pylint: disable=import-outside-toplevel
    from peft import get_peft_model  # pylint: disable=import-outside-toplevel

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--train_data", required=True, help="Pickle with input_ids and label columns.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device_map", default=None, help="Optional HF device_map, e.g. auto.")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--max_steps", type=int, default=4000)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--save_total_limit", type=int, default=None)
    parser.add_argument("--save_only_model", action="store_true", help="Do not save optimizer/scheduler/rng states.")
    parser.add_argument("--no_save_final_model", action="store_true", help="Skip final trainer.save_model(output_dir).")
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_data", default=None, help="Optional tokenized eval pickle for validation loss.")
    parser.add_argument("--do_eval_loss", action="store_true", help="Evaluate validation loss during training.")
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=3124)
    parser.add_argument("--deepspeed_config", default=None, help="Optional DeepSpeed config json path.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_pickle(Path(args.train_data).expanduser())
    required_cols = {"input_ids", "label"}
    if not required_cols.issubset(train_df.columns):
        raise ValueError(f"Training pickle must contain {required_cols}, got {train_df.columns.tolist()}")

    tokenizer, model, model_id = load_tokenizer_model(
        args.model_name_or_path,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    model = maybe_enable_lora(model, args.use_lora, args.lora_r, args.lora_alpha, args.lora_dropout)

    dataset = PickleSFTDataset(train_df)
    eval_dataset = None
    if args.do_eval_loss:
        if not args.eval_data:
            raise ValueError("--do_eval_loss requires --eval_data.")
        eval_df = pd.read_pickle(Path(args.eval_data).expanduser())
        if not required_cols.issubset(eval_df.columns):
            raise ValueError(f"Eval pickle must contain {required_cols}, got {eval_df.columns.tolist()}")
        eval_dataset = PickleSFTDataset(eval_df)

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if args.do_eval_loss else "no",
        eval_steps=args.eval_steps or args.save_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        bf16=(args.torch_dtype == "bfloat16"),
        fp16=(args.torch_dtype == "float16"),
        report_to="none",
        seed=args.seed,
        deepspeed=args.deepspeed_config,
        dataloader_pin_memory=False,
        ddp_find_unused_parameters=False,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
    )
    trainer.train()

    if not args.no_save_final_model:
        trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = TrainSummary(
        rows=len(train_df),
        eval_rows=len(eval_dataset) if eval_dataset is not None else 0,
        model_id=model_id,
        use_lora=args.use_lora,
        gradient_checkpointing=args.gradient_checkpointing,
        save_only_model=args.save_only_model,
        save_final_model=not args.no_save_final_model,
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
    )
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary.__dict__, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary.__dict__, indent=2))


if __name__ == "__main__":
    main()
