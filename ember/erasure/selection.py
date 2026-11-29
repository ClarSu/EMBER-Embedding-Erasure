"""Hyper-parameter selection: which grid / validation row counts as "best".

Pure pandas (no torch), so it can be unit-tested without a model.

The ranking column is decided by the run's settings, never guessed from the
data: ``harmonic_alpaca`` only when Alpaca was evaluated at that stage,
otherwise ``harmonic``. Every candidate must have a value in that column. A
missing value means rows from runs with different evaluation settings were
mixed in one CSV (e.g. Alpaca on vs off), and selection raises instead of
silently ranking a subset or falling back to the first row.

Rows written for no-op cells (e.g. ``delta_embed = 0``) carry explicit zeros,
so they are rankable under either column.
"""
from __future__ import annotations

from typing import List

import pandas as pd

HARMONIC = "harmonic"
HARMONIC_ALPACA = "harmonic_alpaca"

# Tie-breakers after the ranking column (ascending): prefer the smaller edit /
# earlier layer / smaller lr when scores are equal. Columns absent from a
# method's CSV are skipped.
TIEBREAK_COLS: List[str] = [
    "delta_embed",
    "delta_in", "layer_lo_in", "layer_hi_in",
    "delta_out", "layer_lo_out", "layer_hi_out",
    "k_features", "alpha", "lr",
    "layer_lo", "layer_hi", "layer_step",
]


class SelectionError(ValueError):
    """Candidates cannot be ranked consistently (missing scores, no rows)."""


def rank_column(alpaca_evaluated: bool) -> str:
    """Ranking column for a stage: ``harmonic_alpaca`` iff Alpaca was evaluated."""
    return HARMONIC_ALPACA if alpaca_evaluated else HARMONIC


def require_filled(df: pd.DataFrame, column: str, what: str = "candidates") -> None:
    """Raise :class:`SelectionError` unless every row has a numeric ``column``."""
    if column not in df.columns:
        raise SelectionError(f"{what}: no {column!r} column (have {list(df.columns)})")
    values = pd.to_numeric(df[column], errors="coerce")
    missing = int(values.isna().sum())
    if missing:
        raise SelectionError(
            f"{what}: {missing}/{len(df)} rows have no {column!r}. This usually "
            "means rows from runs with different evaluation settings (e.g. Alpaca "
            "on vs off) were mixed in one CSV; use a fresh results_root or "
            "--overwrite instead of ranking a subset.")


def topk(df: pd.DataFrame, k: int, primary: str) -> pd.DataFrame:
    """Top-``k`` rows by ``primary`` (descending) with deterministic tie-breaks."""
    if df.empty:
        return df
    require_filled(df, primary)
    work = df.copy()
    work[primary] = pd.to_numeric(work[primary], errors="coerce")
    tie_cols = [c for c in TIEBREAK_COLS if c in work.columns and c != primary]
    return work.sort_values(by=[primary] + tie_cols,
                            ascending=[False] + [True] * len(tie_cols),
                            kind="mergesort").head(k)


def pick_best_embed_delta(df: pd.DataFrame, primary: str) -> pd.Series:
    """Best EMBER-grid row for one concept, ranked by ``primary``.

    Ties go to the smaller ``delta_embed``. If every row scores exactly 0 on
    ``primary`` (no delta helped), the smallest-delta row is returned with
    ``delta_embed`` forced to 0.0, i.e. the embedding step is skipped.

    ``primary`` must be fully filled. (Previously a missing ``harmonic_alpaca``
    was read as 0, so skipping the LLM judge silently forced delta to 0.)
    """
    work = df.copy()
    work["delta_embed"] = pd.to_numeric(work["delta_embed"], errors="coerce")
    work = work.dropna(subset=["delta_embed"])
    if work.empty:
        raise SelectionError("pick_best_embed_delta: no rows with a valid delta_embed")
    require_filled(work, primary, "EMBER-grid rows")
    work[primary] = pd.to_numeric(work[primary], errors="coerce")
    if (work[primary] == 0.0).all():
        row = work.sort_values(by="delta_embed", kind="mergesort").iloc[0].copy()
        row["delta_embed"] = 0.0
        return row
    return work.sort_values(by=[primary, "delta_embed"], ascending=[False, True],
                            kind="mergesort").iloc[0]


__all__ = [
    "HARMONIC", "HARMONIC_ALPACA", "TIEBREAK_COLS", "SelectionError",
    "rank_column", "require_filled", "topk", "pick_best_embed_delta",
]
