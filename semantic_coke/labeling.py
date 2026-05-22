"""Known/unknown label policies for semantic entropy signals."""

from __future__ import annotations

import pandas as pd

from semantic_coke.prompts import UNKNOWN_LABEL


def add_semantic_labels(
    df: pd.DataFrame,
    *,
    entropy_col: str = "semantic_entropy",
    known_quantile: float = 0.2,
    unknown_quantile: float = 0.8,
    require_correct_for_known: bool = True,
    low_entropy_wrong_to_unknown: bool = True,
    unknown_label: str = UNKNOWN_LABEL,
) -> pd.DataFrame:
    """Label rows as known/unknown/discard using entropy and correctness."""

    if entropy_col not in df.columns:
        raise ValueError(f"Missing entropy column: {entropy_col}")
    if require_correct_for_known and "is_correct" not in df.columns:
        raise ValueError("require_correct_for_known=True needs an is_correct column.")

    out = df.copy()
    low_cutoff = out[entropy_col].quantile(known_quantile)
    high_cutoff = out[entropy_col].quantile(unknown_quantile)
    low_entropy = out[entropy_col] <= low_cutoff
    high_entropy = out[entropy_col] >= high_cutoff

    if require_correct_for_known:
        correct = out["is_correct"].astype(bool)
        known_mask = low_entropy & correct
        low_wrong_mask = low_entropy & ~correct
    else:
        known_mask = low_entropy
        low_wrong_mask = pd.Series(False, index=out.index)

    unknown_mask = high_entropy
    if low_entropy_wrong_to_unknown:
        unknown_mask = unknown_mask | low_wrong_mask

    out["label_source"] = "discard"
    out.loc[known_mask, "label_source"] = "known_low_entropy_correct"
    out.loc[unknown_mask & ~known_mask, "label_source"] = "unknown_high_entropy_or_low_wrong"

    out["trainset"] = "discard"
    out.loc[out["label_source"].eq("known_low_entropy_correct"), "trainset"] = "know"
    out.loc[out["label_source"].eq("unknown_high_entropy_or_low_wrong"), "trainset"] = "unknow"

    out["output_text"] = None
    out.loc[out["trainset"].eq("know"), "output_text"] = out.loc[out["trainset"].eq("know"), "pred"]
    out.loc[out["trainset"].eq("unknow"), "output_text"] = unknown_label

    out["known_entropy_cutoff"] = float(low_cutoff)
    out["unknown_entropy_cutoff"] = float(high_cutoff)
    return out


def add_semantic_labels_balanced(
    df: pd.DataFrame,
    *,
    entropy_col: str = "semantic_entropy",
    known_quantile: float = 0.2,
    unknown_quantile: float = 0.8,
    target_known_fraction: float = 0.6,
    unknown_candidate_policy: str = "wrong_only",
    unknown_priority: str = "low_wrong_then_high_entropy",
    include_low_entropy_wrong: bool = True,
    unknown_label: str = UNKNOWN_LABEL,
) -> pd.DataFrame:
    """Label rows with a target known/unknown ratio.

    Known rows are fixed as low-entropy and correct.
    Unknown rows are selected from a candidate pool and then capped
    to match the requested known fraction.
    """

    if entropy_col not in df.columns:
        raise ValueError(f"Missing entropy column: {entropy_col}")
    if "is_correct" not in df.columns:
        raise ValueError("Balanced semantic policy needs an is_correct column.")
    if not (0.0 < target_known_fraction < 1.0):
        raise ValueError("target_known_fraction must be between 0 and 1.")
    if unknown_candidate_policy not in {"all_high_or_low_wrong", "wrong_only"}:
        raise ValueError("unknown_candidate_policy must be all_high_or_low_wrong|wrong_only.")
    if unknown_priority not in {"low_wrong_then_high_entropy", "high_entropy"}:
        raise ValueError("unknown_priority must be low_wrong_then_high_entropy|high_entropy.")

    out = df.copy()
    low_cutoff = out[entropy_col].quantile(known_quantile)
    high_cutoff = out[entropy_col].quantile(unknown_quantile)
    low_entropy = out[entropy_col] <= low_cutoff
    high_entropy = out[entropy_col] >= high_cutoff
    correct = out["is_correct"].astype(bool)
    wrong = ~correct

    known_mask = low_entropy & correct
    low_wrong_mask = low_entropy & wrong

    if unknown_candidate_policy == "wrong_only":
        unknown_candidates = high_entropy & wrong
    else:
        unknown_candidates = high_entropy
    if include_low_entropy_wrong:
        unknown_candidates = unknown_candidates | low_wrong_mask
    unknown_candidates = unknown_candidates & ~known_mask

    n_known = int(known_mask.sum())
    target_unknown_count = int(round(n_known * (1.0 - target_known_fraction) / target_known_fraction))
    target_unknown_count = max(target_unknown_count, 0)

    candidate_rows = out.loc[unknown_candidates, [entropy_col]].copy()
    candidate_rows["is_low_wrong"] = low_wrong_mask.loc[candidate_rows.index]
    if unknown_priority == "low_wrong_then_high_entropy":
        candidate_rows = candidate_rows.sort_values(
            by=["is_low_wrong", entropy_col],
            ascending=[False, False],
        )
    else:
        candidate_rows = candidate_rows.sort_values(by=entropy_col, ascending=False)
    selected_unknown_indices = candidate_rows.head(target_unknown_count).index

    out["label_source"] = "discard"
    out.loc[known_mask, "label_source"] = "known_low_entropy_correct"
    out.loc[selected_unknown_indices, "label_source"] = "unknown_balanced_selected"

    out["trainset"] = "discard"
    out.loc[out["label_source"].eq("known_low_entropy_correct"), "trainset"] = "know"
    out.loc[out["label_source"].eq("unknown_balanced_selected"), "trainset"] = "unknow"

    out["output_text"] = None
    out.loc[out["trainset"].eq("know"), "output_text"] = out.loc[out["trainset"].eq("know"), "pred"]
    out.loc[out["trainset"].eq("unknow"), "output_text"] = unknown_label

    out["known_entropy_cutoff"] = float(low_cutoff)
    out["unknown_entropy_cutoff"] = float(high_cutoff)
    out["target_known_fraction"] = float(target_known_fraction)
    out["target_unknown_count"] = int(target_unknown_count)
    return out


def add_semantic_labels_fixed_counts(
    df: pd.DataFrame,
    *,
    entropy_col: str = "semantic_entropy",
    known_count: int = 1000,
    unknown_count: int = 500,
    known_pick: str = "low_entropy",
    unknown_pick: str = "high_entropy",
    unknown_label: str = UNKNOWN_LABEL,
) -> pd.DataFrame:
    """Label rows using fixed counts for know/unknow.

    - know candidates: is_correct == True
    - unknow candidates: is_correct == False

    Selection inside each pool is controlled by entropy ordering.
    """

    if entropy_col not in df.columns:
        raise ValueError(f"Missing entropy column: {entropy_col}")
    if "is_correct" not in df.columns:
        raise ValueError("Fixed-count semantic policy needs an is_correct column.")
    if known_count < 0 or unknown_count < 0:
        raise ValueError("known_count and unknown_count must be >= 0.")
    if known_pick not in {"low_entropy", "high_entropy"}:
        raise ValueError("known_pick must be low_entropy|high_entropy.")
    if unknown_pick not in {"low_entropy", "high_entropy"}:
        raise ValueError("unknown_pick must be low_entropy|high_entropy.")

    out = df.copy()
    correct = out["is_correct"].astype(bool)
    wrong = ~correct

    known_pool = out.loc[correct, [entropy_col]].copy()
    unknown_pool = out.loc[wrong, [entropy_col]].copy()

    known_pool = known_pool.sort_values(entropy_col, ascending=(known_pick == "low_entropy"))
    unknown_pool = unknown_pool.sort_values(entropy_col, ascending=(unknown_pick == "low_entropy"))

    if len(known_pool) < known_count:
        raise ValueError(f"Not enough correct rows for known_count={known_count}. Have {len(known_pool)}.")
    if len(unknown_pool) < unknown_count:
        raise ValueError(f"Not enough wrong rows for unknown_count={unknown_count}. Have {len(unknown_pool)}.")

    known_idx = known_pool.head(known_count).index
    unknown_idx = unknown_pool.head(unknown_count).index.difference(known_idx)
    if len(unknown_idx) < unknown_count:
        raise ValueError("Known/unknown indices overlapped unexpectedly.")

    out["label_source"] = "discard"
    out.loc[known_idx, "label_source"] = f"known_fixed_{known_count}"
    out.loc[unknown_idx, "label_source"] = f"unknown_fixed_{unknown_count}"

    out["trainset"] = "discard"
    out.loc[known_idx, "trainset"] = "know"
    out.loc[unknown_idx, "trainset"] = "unknow"

    out["output_text"] = None
    out.loc[known_idx, "output_text"] = out.loc[known_idx, "pred"]
    out.loc[unknown_idx, "output_text"] = unknown_label

    out["known_entropy_cutoff"] = float(out[entropy_col].quantile(0.2))
    out["unknown_entropy_cutoff"] = float(out[entropy_col].quantile(0.8))
    out["known_count"] = int(known_count)
    out["unknown_count"] = int(unknown_count)
    out["known_pick"] = known_pick
    out["unknown_pick"] = unknown_pick
    return out


def add_semantic_labels_all_labeled(
    df: pd.DataFrame,
    *,
    entropy_col: str = "semantic_entropy",
    require_correct_column: bool = True,
    unknown_label: str = UNKNOWN_LABEL,
) -> pd.DataFrame:
    """Label all rows using correctness as primary signal.

    This policy is useful when you want every item to contribute to training:
    - correct answers -> ``know``
    - incorrect answers -> ``unknow``
    """

    if entropy_col not in df.columns:
        raise ValueError(f"Missing entropy column: {entropy_col}")
    if require_correct_column and "is_correct" not in df.columns:
        raise ValueError("Missing is_correct column for all_labeled policy.")

    out = df.copy()
    correct = out["is_correct"].astype(bool)
    out["trainset"] = "unknow"
    out.loc[correct, "trainset"] = "know"
    out["label_source"] = "all_labeled_correctness_gate"

    out["output_text"] = unknown_label
    out.loc[out["trainset"].eq("know"), "output_text"] = out.loc[out["trainset"].eq("know"), "pred"]

    low_cutoff = out[entropy_col].quantile(0.2)
    high_cutoff = out[entropy_col].quantile(0.8)
    out["known_entropy_cutoff"] = float(low_cutoff)
    out["unknown_entropy_cutoff"] = float(high_cutoff)
    return out


def add_token_probability_labels(
    df: pd.DataFrame,
    *,
    signal_col: str = "pred_minprobs",
    known_fraction: float = 0.2,
    unknown_fraction: float = 0.1,
    unknown_label: str = UNKNOWN_LABEL,
) -> pd.DataFrame:
    """CoKE-style top/bottom split for baseline comparison."""

    if signal_col not in df.columns:
        raise ValueError(f"Missing signal column: {signal_col}")

    out = df.copy()
    out["label_source"] = "discard"
    out["trainset"] = "discard"
    out["output_text"] = None

    n_total = len(out)
    n_known = int(n_total * known_fraction)
    n_unknown = int(n_total * unknown_fraction)

    sorted_desc = out.sort_values(signal_col, ascending=False)
    sorted_asc = out.sort_values(signal_col, ascending=True)
    known_indices = sorted_desc.head(n_known).index
    unknown_indices = sorted_asc.head(n_unknown).index.difference(known_indices)

    out.loc[known_indices, "label_source"] = f"token_top_{known_fraction:g}"
    out.loc[known_indices, "trainset"] = "know"
    out.loc[known_indices, "output_text"] = out.loc[known_indices, "pred"]

    out.loc[unknown_indices, "label_source"] = f"token_bottom_{unknown_fraction:g}"
    out.loc[unknown_indices, "trainset"] = "unknow"
    out.loc[unknown_indices, "output_text"] = unknown_label
    return out


def keep_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows selected for training."""

    if "trainset" not in df.columns:
        raise ValueError("Missing trainset column. Run a label policy first.")
    return df[df["trainset"].isin(["know", "unknow"])].copy()
