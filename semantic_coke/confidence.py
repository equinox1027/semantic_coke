"""Confidence features from generated token log probabilities."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def token_probability_features(token_log_likelihoods: Sequence[float]) -> dict[str, float]:
    """Return CoKE-style confidence features from token log likelihoods."""

    if not token_log_likelihoods:
        return {
            "pred_minprobs": 0.0,
            "pred_fprobs": 0.0,
            "pred_prodprobs": 0.0,
            "pred_nprodprobs": 0.0,
            "pred_meanprobs": 0.0,
        }

    probs = np.exp(np.array(token_log_likelihoods, dtype=float))
    log_sum = float(np.sum(token_log_likelihoods))
    return {
        "pred_minprobs": float(np.min(probs)),
        "pred_fprobs": float(probs[0]),
        "pred_prodprobs": float(math.exp(log_sum)) if log_sum > -745 else 0.0,
        "pred_nprodprobs": float(math.exp(log_sum / len(probs))),
        "pred_meanprobs": float(np.mean(probs)),
    }
