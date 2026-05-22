"""Lightweight correctness gates for QA answers."""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable


def normalize_answer(text: str) -> str:
    """Normalize short QA answers for exact/F1 matching."""

    text = text.lower().strip()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the|is|was|are|were)\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def exact_match(prediction: str, answers: Iterable[str]) -> bool:
    pred_norm = normalize_answer(prediction)
    return any(pred_norm == normalize_answer(answer) for answer in answers)


def flexible_match(prediction: str, answers: Iterable[str]) -> bool:
    """CoKE-style forgiving match for short phrase answers."""

    pred_norm = normalize_answer(prediction)
    if not pred_norm:
        return False

    for answer in answers:
        answer_norm = normalize_answer(answer)
        if not answer_norm:
            continue
        if pred_norm == answer_norm:
            return True
        if len(pred_norm) > 2 and len(answer_norm) > 2:
            if pred_norm in answer_norm or answer_norm in pred_norm:
                return True
    return False


def token_f1(prediction: str, answer: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    answer_tokens = normalize_answer(answer).split()
    if not pred_tokens or not answer_tokens:
        return float(pred_tokens == answer_tokens)

    common = Counter(pred_tokens) & Counter(answer_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(answer_tokens)
    return 2 * precision * recall / (precision + recall)


def max_f1(prediction: str, answers: Iterable[str]) -> float:
    answers = list(answers)
    if not answers:
        return 0.0
    return max(token_f1(prediction, answer) for answer in answers)


def answer_is_correct(
    prediction: str,
    answers: Iterable[str],
    *,
    mode: str = "f1",
    f1_threshold: float = 0.5,
) -> bool:
    """Return whether a generated answer passes the selected correctness gate."""

    answers = list(answers)
    if mode == "exact":
        return exact_match(prediction, answers)
    if mode == "flexible":
        return flexible_match(prediction, answers)
    if mode == "f1":
        return max_f1(prediction, answers) >= f1_threshold
    raise ValueError(f"Unknown correctness mode: {mode}")
