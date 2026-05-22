#!/usr/bin/env python
"""CoKE-style evaluation for base/LoRA/full checkpoints."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from semantic_coke.modeling import clear_generation_max_length  # noqa: E402
from semantic_coke.modeling import load_tokenizer_model  # noqa: E402
from semantic_coke.modeling import resolve_model_id  # noqa: E402
from semantic_coke.prompts import ANSWER_PROMPT  # noqa: E402


def load_eval_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".pkl":
        df = pd.read_pickle(path)
    elif path.suffix == ".json":
        df = pd.read_json(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("eval_data must be .pkl/.json/.csv")

    if "q" not in df.columns:
        if "question" in df.columns:
            df = df.rename(columns={"question": "q"})
        else:
            raise ValueError("eval_data must contain `q` or `question` column.")
    if "a" not in df.columns:
        if "answers" in df.columns:
            df = df.rename(columns={"answers": "a"})
        else:
            raise ValueError("eval_data must contain `a` or `answers` column.")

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

    df["a"] = df["a"].apply(parse_answers)
    return df


def load_eval_model(base_model: str, checkpoint: str | None, checkpoint_type: str, torch_dtype: str):
    if checkpoint_type == "full" and checkpoint is not None:
        model_id = resolve_model_id(checkpoint)
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        except (OSError, ValueError):
            tokenizer = AutoTokenizer.from_pretrained(resolve_model_id(base_model))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype_map[torch_dtype], device_map="auto")
        clear_generation_max_length(model)
        return tokenizer, model, model_id

    tokenizer, model, model_id = load_tokenizer_model(
        base_model,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    if checkpoint and checkpoint_type == "lora":
        from peft import PeftModel  # pylint: disable=import-outside-toplevel

        model = PeftModel.from_pretrained(model, checkpoint)
        clear_generation_max_length(model)
    return tokenizer, model, model_id


@torch.inference_mode()
def predict_with_scores(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
) -> tuple[str, list[float], list[int]]:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    sequence = outputs.sequences[0]
    n_input = inputs["input_ids"].shape[1]
    generated = sequence[n_input:]
    generated_ids = generated.detach().cpu().tolist()

    if outputs.scores:
        scores = model.compute_transition_scores(
            outputs.sequences,
            outputs.scores,
            normalize_logits=True,
        )[0].detach().cpu().tolist()
        token_probs = [float(np.exp(score)) for score in scores[: len(generated_ids)]]
    else:
        token_probs = []

    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, token_probs, generated_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", required=True, help="Base model name or path.")
    parser.add_argument("--eval_data", required=True, help="Input eval dataframe (.pkl/.json/.csv).")
    parser.add_argument("--output", required=True, help="Output evaluated pickle path.")
    parser.add_argument("--checkpoint", default=None, help="Optional LoRA or full checkpoint.")
    parser.add_argument("--checkpoint_type", default="base", choices=["base", "lora", "full"])
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    if args.checkpoint_type == "base":
        checkpoint = None
    else:
        checkpoint = args.checkpoint
        if not checkpoint:
            raise ValueError("checkpoint_type is lora/full but --checkpoint is missing.")

    df = load_eval_frame(Path(args.eval_data).expanduser().resolve())
    tokenizer, model, resolved_model = load_eval_model(
        base_model=args.base_model,
        checkpoint=checkpoint,
        checkpoint_type=args.checkpoint_type,
        torch_dtype=args.torch_dtype,
    )

    repreds, repred_probs, repred_gens = [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        prompt = ANSWER_PROMPT.format(str(row["q"]).strip())
        answer, probs, gen_ids = predict_with_scores(model, tokenizer, prompt, args.max_new_tokens)
        repreds.append(answer)
        repred_probs.append(probs)
        repred_gens.append(gen_ids)

    df_out = df.copy()
    df_out["repred"] = repreds
    df_out["repred_probs"] = repred_probs
    df_out["repred_gen"] = repred_gens
    df_out["eval_model"] = resolved_model
    df_out["checkpoint_type"] = args.checkpoint_type
    df_out["checkpoint"] = checkpoint

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_pickle(output)
    summary = {
        "rows": len(df_out),
        "eval_model": resolved_model,
        "checkpoint_type": args.checkpoint_type,
        "checkpoint": checkpoint,
        "output": str(output),
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
