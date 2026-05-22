"""Helpers for importing sibling research projects."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEMANTIC_REPO = PROJECT_ROOT.parent / "semantic_uncertainty" / "semantic_uncertainty"


def add_semantic_uncertainty_path(repo_path: str | Path | None = None) -> Path:
    """Make the semantic_uncertainty package importable.

    The upstream repo keeps scripts and the ``uncertainty`` package under the
    nested ``semantic_uncertainty/`` directory, so that directory must be on
    ``sys.path``.
    """

    path = Path(repo_path) if repo_path is not None else DEFAULT_SEMANTIC_REPO
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"semantic_uncertainty path does not exist: {path}")

    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    return path
