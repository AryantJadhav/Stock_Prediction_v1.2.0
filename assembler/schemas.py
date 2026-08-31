"""Main Assembler Input & Output Schema Validation."""

from __future__ import annotations

import pandas as pd


BRANCH_B_REQUIRED_COLUMNS = [
    "company_id", "prediction_timestamp", "model_version", "horizon",
    "relative_return_q10", "relative_return_q25", "relative_return_q50",
    "relative_return_q75", "relative_return_q90", "uncertainty_iqr",
    "cross_sectional_rank", "cross_sectional_percentile",
    "sector", "liquidity_tercile", "market_regime",
    "model_checksum", "dataset_checksum", "inference_timestamp", "feature_version"
]

ASSEMBLER_OUTPUT_COLUMNS = [
    "company_id", "prediction_timestamp", "horizon",
    "b_cross_sectional_percentile", "b_relative_return_q50", "b_uncertainty_iqr", "b_market_regime",
    "a_prob_up", "a_prob_down", "a_prob_no_trade",
    "composite_confidence", "assembler_decision", "fuzzy_lot_scale",
    "model_version_b", "model_checksum_b", "assembler_version", "inference_timestamp"
]


def validate_branch_b_schema(df: pd.DataFrame) -> dict:
    """Validate Branch B production prediction dataframe schema."""
    missing = [c for c in BRANCH_B_REQUIRED_COLUMNS if c not in df.columns]
    issues = []
    if missing:
        issues.append(f"Missing required Branch B columns: {missing}")

    # Branch B reports EVERY stock in the universe, including ones it cannot serve
    # (fewer daily bars than encoder + horizon, so no window can be formed). Those
    # rows carry status="INSUFFICIENT_HISTORY" and NULL forecasts on purpose -- a
    # sentinel value there would be indistinguishable from a real prediction.
    # The completeness check therefore applies to servable rows only.
    #
    # Backwards compatible: a file written before `status` existed has no such
    # column, and is treated as entirely servable, exactly as before.
    servable = df[df["status"] == "OK"] if "status" in df.columns else df

    nans = servable[BRANCH_B_REQUIRED_COLUMNS].isna().sum().to_dict() if not missing else {}
    has_nan = any(v > 0 for v in nans.values())
    if has_nan:
        issues.append(f"Found NaNs in servable Branch B rows: {nans}")

    unservable = df[df["status"] != "OK"] if "status" in df.columns else df.iloc[0:0]
    return {
        "is_valid": len(issues) == 0,
        "missing_columns": missing,
        "issues": issues,
        "row_count": len(df),
        "servable_row_count": len(servable),
        "unservable_row_count": len(unservable),
        "unservable_companies": sorted(unservable["company_id"].unique().tolist())
                                if len(unservable) else [],
        "status_counts": (df["status"].value_counts().to_dict()
                          if "status" in df.columns else {"OK": len(df)}),
    }
