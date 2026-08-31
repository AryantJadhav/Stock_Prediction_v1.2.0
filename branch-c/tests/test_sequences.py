"""Tests for multi-timeframe sequence construction and target generation."""
import numpy as np
import pandas as pd
import pytest

from branch_c.config import SequenceConfig, FeatureConfig
from branch_c.data.features import compute_features, get_feature_columns
from branch_c.data.sequences import build_sequences_for_sample, generate_prediction_timestamps


@pytest.fixture
def dummy_tf_data():
    dates = pd.date_range("2024-01-01 09:15", periods=500, freq="15min")
    df = pd.DataFrame({
        "timestamp": dates,
        "open": np.linspace(100, 200, 500),
        "high": np.linspace(101, 201, 500),
        "low": np.linspace(99, 199, 500),
        "close": np.linspace(100.5, 200.5, 500),
        "volume": np.random.randint(100, 1000, 500),
    })
    cfg = FeatureConfig()
    featured = compute_features(df, cfg)

    # Replicate for all 7 timeframes
    timeframes = ["1m", "3m", "5m", "15m", "45m", "1h", "1d"]
    return {tf: featured for tf in timeframes}


def test_build_sequences_sample(dummy_tf_data):
    seq_cfg = SequenceConfig(
        seq_1m=50, seq_3m=40, seq_5m=30, seq_15m=25, seq_45m=20, seq_1h=15, seq_1d=10
    )
    feature_cols = get_feature_columns(FeatureConfig())

    pred_ts = pd.Timestamp("2024-01-03 14:00")
    sample = build_sequences_for_sample(
        prediction_ts=pred_ts,
        company_id=1,
        timeframe_dfs=dummy_tf_data,
        seq_cfg=seq_cfg,
        feature_cols=feature_cols,
        forecast_horizon_days=5,
        daily_df=dummy_tf_data["1d"],
    )

    assert sample is not None
    assert "x_1m" in sample
    assert "x_1d" in sample
    assert sample["x_1m"].shape == (50, 12)
    assert sample["x_1d"].shape == (10, 12)
    assert sample["assessment_features"].shape == (7 * 12,)
    assert isinstance(sample["target"], np.float32)
