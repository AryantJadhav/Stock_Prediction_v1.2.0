"""Sequence construction for multi-timeframe model.

Builds fixed-length sequences per timeframe, aligned to prediction
timestamps, with strict no-future-leakage guarantees.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from branch_c.config import TIMEFRAMES, SequenceConfig, FeatureConfig, TrainingConfig
from branch_c.data.alignment import align_timeframes, get_lookback_window
from branch_c.data.features import get_feature_columns


def build_sequences_for_sample(
    prediction_ts: pd.Timestamp,
    company_id: int,
    timeframe_dfs: Dict[str, pd.DataFrame],
    seq_cfg: SequenceConfig,
    feature_cols: List[str],
    forecast_horizon_days: int = 5,
    daily_df: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Construct a single multi-timeframe sample at ``prediction_ts``.

    Args:
        prediction_ts: The moment at which the prediction is made.
        company_id: Stock identifier.
        timeframe_dfs: {timeframe: cleaned+featured DataFrame} for this stock.
        seq_cfg: Sequence length configuration.
        feature_cols: Ordered feature column names.
        forecast_horizon_days: Target horizon in trading days.
        daily_df: Daily DataFrame (for 1d timeframe and target computation).

    Returns:
        Dict with keys x_1m..x_1d, assessment_features, target, company_id,
        timestamp.  Returns None if insufficient data.
    """
    seq_lengths = seq_cfg.as_dict()
    aligned = align_timeframes(prediction_ts)

    sequences: Dict[str, np.ndarray] = {}
    assessment_parts: List[np.ndarray] = []

    for tf in TIMEFRAMES:
        df = timeframe_dfs.get(tf)
        if df is None or len(df) == 0:
            return None  # missing timeframe data

        end_ts = aligned[tf]
        window = get_lookback_window(df, end_ts, seq_lengths[tf])

        if len(window) < max(10, seq_lengths[tf] // 4):
            return None  # insufficient history

        # Extract feature matrix
        feat_matrix = window[feature_cols].values.astype(np.float32)

        # Pad to full sequence length if needed
        target_len = seq_lengths[tf]
        if len(feat_matrix) < target_len:
            pad_len = target_len - len(feat_matrix)
            padding = np.zeros((pad_len, feat_matrix.shape[1]), dtype=np.float32)
            feat_matrix = np.concatenate([padding, feat_matrix], axis=0)

        sequences[f"x_{tf}"] = feat_matrix

        # Assessment point: last row of each timeframe
        assessment_parts.append(feat_matrix[-1])

    # ── Assessment features ──────────────────────────────────────
    assessment = np.concatenate(assessment_parts)  # (7 * num_features,)

    # ── Target: 5-day forward return ─────────────────────────────
    d_df = daily_df if daily_df is not None else timeframe_dfs.get("1d")
    target = _compute_target(prediction_ts, d_df, forecast_horizon_days)
    if target is None:
        return None

    result = {**sequences}
    result["assessment_features"] = assessment
    result["target"] = np.float32(target)
    result["company_id"] = company_id
    result["timestamp"] = str(prediction_ts)
    return result


def _compute_target(prediction_ts: pd.Timestamp, daily_df: pd.DataFrame,
                    horizon_days: int) -> Optional[float]:
    """Compute forward return: R = (Close_{t+h} - Close_t) / Close_t.

    Uses daily close prices.  Returns None if target bar is unavailable.
    """
    if daily_df is None or len(daily_df) == 0:
        return None

    df = daily_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    # Current close: last daily close at or before prediction_ts
    current = df[df["timestamp"] <= prediction_ts]
    if len(current) == 0:
        return None
    close_t = current["close"].iloc[-1]

    # Future close: horizon_days trading days ahead
    future = df[df["timestamp"] > prediction_ts]
    if len(future) < horizon_days:
        return None
    close_h = future["close"].iloc[horizon_days - 1]

    if close_t <= 0:
        return None

    return float((close_h - close_t) / close_t)


def generate_prediction_timestamps(
    df_1d: pd.DataFrame,
    start_date: str,
    end_date: str,
    forecast_horizon_days: int = 5,
) -> List[pd.Timestamp]:
    """Generate valid prediction timestamps from daily data.

    A timestamp is valid if there are enough future bars for the target.
    Predictions are made at end-of-day (15:29 IST) for simplicity.
    """
    df = df_1d.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    mask = (df["timestamp"] >= start) & (df["timestamp"] <= end)
    candidates = df[mask]["timestamp"].tolist()

    # Keep only those with enough future data for target
    all_ts = df["timestamp"].tolist()
    valid = []
    for ts in candidates:
        idx = all_ts.index(ts) if ts in all_ts else -1
        if idx >= 0 and idx + forecast_horizon_days < len(all_ts):
            valid.append(ts)

    return valid
