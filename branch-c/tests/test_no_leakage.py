"""Tests guaranteeing strict chronological integrity and zero future leakage."""
import numpy as np
import pandas as pd
import pytest

from branch_c.config import SequenceConfig, FeatureConfig
from branch_c.data.features import compute_features, get_feature_columns
from branch_c.data.sequences import build_sequences_for_sample


def test_target_not_visible_in_features():
    """Verify that shifting target data does not change the constructed features."""
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    df = pd.DataFrame({
        "timestamp": dates,
        "open": np.linspace(100, 200, 100),
        "high": np.linspace(101, 201, 100),
        "low": np.linspace(99, 199, 100),
        "close": np.linspace(100.5, 200.5, 100),
        "volume": [1000] * 100,
    })

    cfg = FeatureConfig()
    feat_original = compute_features(df, cfg)

    # Now alter future prices (row 60 onwards)
    df_altered = df.copy()
    df_altered.loc[60:, "close"] = df_altered.loc[60:, "close"] * 10.0
    feat_altered = compute_features(df_altered, cfg)

    # Rows 0..59 must be EXACTLY identical (zero future contamination)
    pd.testing.assert_frame_equal(
        feat_original.iloc[:60],
        feat_altered.iloc[:60],
    )
