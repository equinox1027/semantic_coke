"""Convert labeled rows into CoKE-compatible supervised fine-tuning data."""

from __future__ import annotations

import pandas as pd
from transformers import PreTrainedTokenizer

from semantic_coke.prompts import ANSWER_PROMPT


def add_prompt_columns(
    df: pd.DataFrame,
    *,
    prompt_template: str = ANSWER_PROMPT,
) -> pd.DataFrame:
    """Add ``input_text`` from question and keep existing ``output_text``."""

    if "q" not in df.columns:
        raise ValueError("Missing question column q.")
    if "output_text" not in df.columns:
        raise ValueError("Missing output_text column. Run labeling first.")

    out = df.copy()
    out["input_text"] = out["q"].apply(lambda q: prompt_template.format(str(q).strip()))
    return out


def _tokenize_pair(row, tokenizer: PreTrainedTokenizer) -> tuple[list[int], list[int]]:
    input_ids_1 = tokenizer(row["input_text"], add_special_tokens=True).input_ids
    input_ids_2 = tokenizer(str(row["output_text"]), add_special_tokens=False).input_ids
    input_ids_2 = input_ids_2 + [tokenizer.eos_token_id]
    input_ids = input_ids_1 + input_ids_2
    labels = ([-100] * len(input_ids_1)) + input_ids_2
    return input_ids, labels


def tokenize_training_rows(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizer,
    *,
    max_token: int = 250,
    pad_to_max_in_batch: bool = True,
) -> pd.DataFrame:
    """Create CoKE-style ``input_ids`` and ``label`` columns."""

    out = add_prompt_columns(df)
    pairs = out.apply(lambda row: _tokenize_pair(row, tokenizer), axis=1, result_type="expand")
    out["input_ids"] = pairs[0]
    out["label"] = pairs[1]
    out["ids_len"] = out["input_ids"].apply(len)
    out = out[out["ids_len"] <= max_token].copy()

    if pad_to_max_in_batch and len(out) > 0:
        max_len = int(out["ids_len"].max())
        eos_id = tokenizer.eos_token_id
        out["input_ids"] = out["input_ids"].apply(lambda ids: ids + [eos_id] * (max_len - len(ids)))
        out["label"] = out["label"].apply(lambda labels: labels + [-100] * (max_len - len(labels)))

    return out
