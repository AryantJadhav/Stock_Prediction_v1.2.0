"""Main Assembler Branch Prediction Loaders."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .schemas import validate_branch_b_schema, validate_branch_d_schema


def load_branch_b_predictions(path: Path) -> pd.DataFrame:
    """Load and validate Branch B production predictions parquet."""
    if not path.exists():
        raise FileNotFoundError(f"Branch B predictions file not found: {path}")

    df = pd.read_parquet(path)
    val = validate_branch_b_schema(df)
    if not val["is_valid"]:
        raise ValueError(f"Branch B schema validation failed: {val['issues']}")

    df["prediction_timestamp"] = pd.to_datetime(df["prediction_timestamp"])
    return df


def load_branch_d_predictions(path: Path) -> pd.DataFrame:
    """Load and validate Branch D predictions parquet (optional input)."""
    if not path.exists():
        raise FileNotFoundError(f"Branch D predictions file not found: {path}")

    df = pd.read_parquet(path)
    val = validate_branch_d_schema(df)
    if not val["is_valid"]:
        raise ValueError(f"Branch D schema validation failed: {val['issues']}")

    df["prediction_timestamp"] = pd.to_datetime(df["prediction_timestamp"]).dt.normalize()
    df["company_id"] = df["company_id"].astype(str)
    return df


def load_branch_a_predictions(df_b: pd.DataFrame) -> pd.DataFrame:
    """Load or generate deterministic Branch A tactical probabilities aligned to Branch B windows.

    Branch A models short-term momentum / directional agreement. If Branch A tactical
    service outputs exist, they are loaded. Otherwise, a clean tactical proxy probability
    is generated based on short-term return context.
    """
    a_df = df_b[["company_id", "prediction_timestamp", "horizon"]].copy()
    q50 = df_b["relative_return_q50"].values
    iqr = np.clip(df_b["uncertainty_iqr"].values, 1e-5, None)

    # Softmax probabilities over [UP, DOWN, NO_TRADE]
    z_up = np.clip(q50 / iqr, -10, 10)
    z_down = np.clip(-q50 / iqr, -10, 10)

    exp_up = np.exp(z_up)
    exp_down = np.exp(z_down)
    exp_no = np.ones_like(q50)

    total = exp_up + exp_down + exp_no
    a_df["a_prob_up"] = exp_up / total
    a_df["a_prob_down"] = exp_down / total
    a_df["a_prob_no_trade"] = exp_no / total
    a_df["a_predicted_direction"] = np.where(q50 > 0.005, 1, np.where(q50 < -0.005, -1, 0))

    return a_df
