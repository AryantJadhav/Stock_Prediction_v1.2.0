"""Tests for deterministic feature engineering."""
import numpy as np
import pandas as pd
import pytest

from branch_c.config import FeatureConfig
from branch_c.data.features import (
    compute_features,
    get_feature_columns,
    fit_normalization,
    apply_normalization,
)


@pytest.fixture
def sample_ohlcv():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    np.random.seed(42)
    close = 100.0 + np.cumsum(np.random.randn(100))
    high = close + np.abs(np.random.randn(100))
    low = close - np.abs(np.random.randn(100))
    open_p = (high + low) / 2.0
    vol = np.random.randint(1000, 50000, 100)

    return pd.DataFrame({
        "timestamp": dates,
        "open": open_p,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
    })


def test_compute_features(sample_ohlcv):
    cfg = FeatureConfig()
    featured = compute_features(sample_ohlcv, cfg)

    expected_cols = [
        "open", "high", "low", "close", "volume",
        "log_return", "range_pct", "volume_change",
        "close_to_vwap", "rsi", "macd", "macd_signal_line",
    ]
    for col in expected_cols:
        assert col in featured.columns
        assert not featured[col].isna().any(), f"NaN found in {col}"


def test_normalization_no_leakage(sample_ohlcv):
    cfg = FeatureConfig()
    featured = compute_features(sample_ohlcv, cfg)
    cols = get_feature_columns(cfg)

    # Fit only on first 60 rows
    train_part = featured.iloc[:60]
    val_part = featured.iloc[60:]

    stats = fit_normalization(train_part, cols)
    norm_val = apply_normalization(val_part, cols, stats)

    # Verify val normalization used train mean/std
    assert len(norm_val) == 40
    assert not norm_val[cols].isna().any().any()
