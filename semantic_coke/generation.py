"""Generate QA answers and semantic-entropy signals."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
from tqdm import tqdm

from semantic_coke.confidence import token_probability_features
from semantic_coke.correctness import answer_is_correct, max_f1
from semantic_coke.entropy import compute_entropy
from semantic_coke.light_generation import LightGenerator
from semantic_coke.paths import add_semantic_uncertainty_path


def _answers(example: dict[str, Any]) -> list[str]:
    answers = example.get("answers", {}).get("text", [])
    return list(answers or [])


def _make_args(
    *,
    model_name: str,
    model_max_new_tokens: int,
    use_context: bool,
    prompt_type: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_name=model_name,
        model_max_new_tokens=model_max_new_tokens,
        use_context=use_context,
        prompt_type=prompt_type,
    )


def load_semantic_components(
    *,
    model_name: str,
    model_max_new_tokens: int,
    use_context: bool,
    prompt_type: str,
    semantic_repo_path: str | Path | None = None,
):
    """Load the upstream model factory and prompt helpers."""

    add_semantic_uncertainty_path(semantic_repo_path)
    from uncertainty.utils import utils  # pylint: disable=import-outside-toplevel

    args = _make_args(
        model_name=model_name,
        model_max_new_tokens=model_max_new_tokens,
        use_context=use_context,
        prompt_type=prompt_type,
    )
    semantic_model = utils.init_model(args)
    generator = LightGenerator.from_semantic_model(semantic_model)
    return args, utils, generator, utils.get_make_prompt(args)


def build_fewshot_prompt(
    train_dataset,
    *,
    num_few_shot: int,
    random_seed: int,
    brief_prompt: str,
    brief_always: bool,
    make_prompt,
    utils_module,
) -> tuple[str, list[int], str]:
    """Build the same few-shot prompt style used by semantic_uncertainty."""

    answerable_indices, _ = utils_module.split_dataset(train_dataset)
    rng = random.Random(random_seed)
    prompt_indices = rng.sample(answerable_indices, min(num_few_shot, len(answerable_indices)))
    brief = utils_module.BRIEF_PROMPTS[brief_prompt]
    prompt = utils_module.construct_fewshot_prompt_from_indices(
        train_dataset,
        prompt_indices,
        brief,
        brief_always,
        make_prompt,
    )
    return prompt, prompt_indices, brief


def generate_signal_dataframe(
    *,
    dataset_name: str,
    split: str,
    num_samples: int,
    random_seed: int,
    model_name: str,
    model_max_new_tokens: int,
    num_generations: int,
    low_temperature: float,
    temperature: float,
    entailment_model,
    num_few_shot: int = 5,
    brief_prompt: str = "default",
    brief_always: bool = False,
    use_context: bool = False,
    prompt_type: str = "default",
    correctness_mode: str = "f1",
    correctness_f1_threshold: float = 0.5,
    condition_on_question: bool = True,
    strict_entailment: bool = True,
    semantic_repo_path: str | Path | None = None,
    num_shards: int = 1,
    shard_id: int = 0,
) -> pd.DataFrame:
    """Generate multiple answers and compute entropy/correctness signals."""

    add_semantic_uncertainty_path(semantic_repo_path)
    from uncertainty.data.data_utils import load_ds  # pylint: disable=import-outside-toplevel

    train_dataset, validation_dataset = load_ds(dataset_name, add_options=True, seed=random_seed)
    args, utils_module, model, make_prompt = load_semantic_components(
        model_name=model_name,
        model_max_new_tokens=model_max_new_tokens,
        use_context=use_context,
        prompt_type=prompt_type,
        semantic_repo_path=semantic_repo_path,
    )
    del args

    fewshot_prompt, prompt_indices, brief = build_fewshot_prompt(
        train_dataset,
        num_few_shot=num_few_shot,
        random_seed=random_seed,
        brief_prompt=brief_prompt,
        brief_always=brief_always,
        make_prompt=make_prompt,
        utils_module=utils_module,
    )

    if split == "train":
        dataset = train_dataset
    elif split in {"validation", "val"}:
        dataset = validation_dataset
        split = "validation"
    else:
        raise ValueError("split must be 'train' or 'validation'.")

    rng = random.Random(random_seed)
    indices = rng.sample(range(len(dataset)), min(num_samples, len(dataset)))
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1.")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError("shard_id must satisfy 0 <= shard_id < num_shards.")
    indices = indices[shard_id::num_shards]

    rows = []
    for index in tqdm(indices, desc=f"Generating {split} signals"):
        example = dataset[index]
        question = example["question"]
        context = example.get("context")
        answers = _answers(example)

        current_input = make_prompt(context, question, None, brief, brief_always)
        local_prompt = fewshot_prompt + current_input

        most_likely, most_likely_lls = model.predict(local_prompt, temperature=low_temperature)
        responses: list[str] = []
        response_lls: list[list[float]] = []
        for _ in range(num_generations):
            response, token_lls = model.predict(local_prompt, temperature=temperature)
            responses.append(response)
            response_lls.append(token_lls)

        entropy = compute_entropy(
            responses,
            response_lls,
            entailment_model,
            question=question,
            condition_on_question=condition_on_question,
            strict_entailment=strict_entailment,
            example={"question": question, "context": context, "answers": {"text": answers}},
        )
        is_correct = answer_is_correct(
            most_likely,
            answers,
            mode=correctness_mode,
            f1_threshold=correctness_f1_threshold,
        )

        row = {
            "id": example.get("id", str(index)),
            "source_split": split,
            "source_index": index,
            "dataset": dataset_name,
            "q": question,
            "context": context,
            "a": answers,
            "pred": most_likely,
            "pred_token_log_likelihoods": most_likely_lls,
            "responses": responses,
            "response_token_log_likelihoods": response_lls,
            "semantic_ids": entropy.semantic_ids,
            "semantic_entropy": entropy.semantic_entropy,
            "cluster_assignment_entropy": entropy.cluster_assignment_entropy,
            "regular_entropy": entropy.regular_entropy,
            "mean_token_log_likelihoods": entropy.mean_token_log_likelihoods,
            "is_correct": int(is_correct),
            "max_f1": max_f1(most_likely, answers),
            "prompt_indices": prompt_indices,
        }
        row.update(token_probability_features(most_likely_lls))
        rows.append(row)

    return pd.DataFrame(rows)
