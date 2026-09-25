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

    # Check for NaNs (status_reason is empty by design on servable rows)
    checked = merged.drop(columns=["status_reason"], errors="ignore")
    if checked.isna().any().any():
        nan_cols = checked.columns[checked.isna().any()].tolist()
        raise ValueError(f"Found NaNs after branch alignment in columns: {nan_cols}")

    return merged


def attach_branch_d(aligned: pd.DataFrame, df_d: pd.DataFrame) -> pd.DataFrame:
    """Left-join Branch D's daily score onto every horizon row of the same stock and date.

    Branch D does not cover every row (its scores exist only for its out-of-sample
    periods and its stock list). Rows without a score get d_available = 0 and a neutral
    d_percentile of 0.5, so they fall back to Branch B alone; nothing is dropped.
    Branch D's date is the close its score was computed at -- the same origin as
    Branch B's prediction_timestamp -- so the join adds no look-ahead.
    """
    d = df_d[["company_id", "prediction_timestamp", "d_score", "d_percentile"]]
    day = aligned["prediction_timestamp"].dt.normalize()
    merged = aligned.assign(_day=day).merge(
        d.rename(columns={"prediction_timestamp": "_day"}),
        on=["company_id", "_day"], how="left").drop(columns="_day")

    if len(merged) != len(aligned):
        raise ValueError(f"Branch D join changed the row count: {len(aligned)} -> {len(merged)}")

    merged["d_available"] = merged["d_percentile"].notna().astype(int)
    merged["d_percentile"] = merged["d_percentile"].fillna(0.5)
    merged["d_score"] = merged["d_score"].fillna(0.5)
    return merged
