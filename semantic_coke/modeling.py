"""Model loading helpers aligned with semantic_uncertainty naming."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer


def clear_generation_max_length(model) -> None:
    """Avoid HF warning when calls pass max_new_tokens explicitly."""

    if getattr(model.generation_config, "max_length", None) is not None:
        model.generation_config.max_length = None


def resolve_model_id(model_name_or_path: str) -> str:
    """Resolve short semantic_uncertainty model names to HF IDs."""

    path = Path(model_name_or_path).expanduser()
    if path.exists():
        return str(path.resolve())

    model_name = model_name_or_path
    if "llama" in model_name.lower():
        if model_name.endswith("-8bit"):
            model_name = model_name[: -len("-8bit")]
        if "Llama-2" in model_name:
            return f"meta-llama/{model_name}-hf"
        return f"huggyllama/{model_name}"
    if "mistral" in model_name.lower():
        if model_name.endswith("-8bit"):
            model_name = model_name[: -len("-8bit")]
        if model_name.endswith("-4bit"):
            model_name = model_name[: -len("-4bit")]
        return f"mistralai/{model_name}"
    if "falcon" in model_name.lower():
        if model_name.endswith("-8bit"):
            model_name = model_name[: -len("-8bit")]
        return f"tiiuae/{model_name}"
    return model_name_or_path


def load_tokenizer_model(
    model_name_or_path: str,
    *,
    torch_dtype: str = "bfloat16",
    device_map: str | None = None,
):
    """Load tokenizer and CausalLM with basic compatibility settings."""

    model_id = resolve_model_id(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(torch_dtype, torch.bfloat16)
    model_kwargs = {"torch_dtype": dtype}
    if device_map:
        model_kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    clear_generation_max_length(model)
    return tokenizer, model, model_id
