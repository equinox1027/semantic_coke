"""Semantic entropy wrappers around the semantic_uncertainty implementation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from semantic_coke.paths import add_semantic_uncertainty_path


@dataclass
class EntropyResult:
    semantic_ids: list[int]
    cluster_assignment_entropy: float
    regular_entropy: float
    semantic_entropy: float
    mean_token_log_likelihoods: list[float]


def load_entailment_model(
    name: str = "deberta",
    *,
    semantic_repo_path: str | Path | None = None,
    strict_cache_only: bool = False,
) -> Any:
    """Create an entailment model compatible with ``get_semantic_ids``."""

    add_semantic_uncertainty_path(semantic_repo_path)

    from uncertainty.uncertainty_measures.semantic_entropy import (  # pylint: disable=import-outside-toplevel
        EntailmentDeberta,
        EntailmentGPT35,
        EntailmentGPT4,
        EntailmentGPT4Turbo,
        EntailmentLlama,
    )

    if name == "deberta":
        return EntailmentDeberta()
    if name == "gpt-3.5":
        return EntailmentGPT35(None, strict_cache_only)
    if name == "gpt-4":
        return EntailmentGPT4(None, strict_cache_only)
    if name == "gpt-4-turbo":
        return EntailmentGPT4Turbo(None, strict_cache_only)
    if "llama" in name.lower():
        return EntailmentLlama(None, strict_cache_only, name)
    raise ValueError(f"Unknown entailment model: {name}")


def _mean_log_likelihoods(token_log_likelihoods: list[list[float]]) -> list[float]:
    out = []
    for token_scores in token_log_likelihoods:
        if not token_scores:
            raise ValueError("Each generation needs at least one token log likelihood.")
        out.append(float(np.mean(token_scores)))
    return out


def compute_entropy(
    responses: list[str],
    token_log_likelihoods: list[list[float]],
    entailment_model: Any,
    *,
    question: str | None = None,
    condition_on_question: bool = True,
    strict_entailment: bool = True,
    example: dict[str, Any] | None = None,
) -> EntropyResult:
    """Compute semantic entropy and related uncertainty scores for one QA item."""

    if len(responses) != len(token_log_likelihoods):
        raise ValueError("responses and token_log_likelihoods must have the same length.")
    if len(responses) == 0:
        raise ValueError("At least one response is required.")

    add_semantic_uncertainty_path()
    from uncertainty.uncertainty_measures.semantic_entropy import (  # pylint: disable=import-outside-toplevel
        cluster_assignment_entropy,
        get_semantic_ids,
        logsumexp_by_id,
        predictive_entropy,
        predictive_entropy_rao,
    )

    responses_for_entailment = responses
    if condition_on_question and question is not None:
        responses_for_entailment = [f"{question} {response}" for response in responses]

    semantic_ids = get_semantic_ids(
        responses_for_entailment,
        model=entailment_model,
        strict_entailment=strict_entailment,
        example=example,
    )
    mean_token_lls = _mean_log_likelihoods(token_log_likelihoods)
    semantic_log_probs = logsumexp_by_id(semantic_ids, mean_token_lls, agg="sum_normalized")

    return EntropyResult(
        semantic_ids=semantic_ids,
        cluster_assignment_entropy=float(cluster_assignment_entropy(semantic_ids)),
        regular_entropy=float(predictive_entropy(mean_token_lls)),
        semantic_entropy=float(predictive_entropy_rao(semantic_log_probs)),
        mean_token_log_likelihoods=mean_token_lls,
    )
