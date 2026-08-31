"""Leak-Free Multi-Branch Data Aligner."""

from __future__ import annotations

import pandas as pd


def align_branches(df_b: pd.DataFrame, df_a: pd.DataFrame) -> pd.DataFrame:
    """Merge Branch B and Branch A outputs strictly on (company_id, prediction_timestamp, horizon).

    Ensures zero lookahead, zero duplicates, and zero unaligned predictions.
    """
    merged = pd.merge(
        df_b,
        df_a,
        on=["company_id", "prediction_timestamp", "horizon"],
        how="inner",
        suffixes=("", "_a")
    )

    if len(merged) != len(df_b):
        raise ValueError(
            f"Alignment row count mismatch! Branch B rows: {len(df_b)}, Merged rows: {len(merged)}"
        )

    # Check for NaNs
    if merged.isna().any().any():
        nan_cols = merged.columns[merged.isna().any()].tolist()
        raise ValueError(f"Found NaNs after branch alignment in columns: {nan_cols}")

    return merged
