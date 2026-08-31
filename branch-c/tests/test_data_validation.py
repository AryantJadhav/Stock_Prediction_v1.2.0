"""Tests for OHLCV data validation and cleaning."""
import numpy as np
import pandas as pd
import pytest

from branch_c.data.validation import validate_ohlcv, clean_ohlcv


@pytest.fixture
def clean_df():
    dates = pd.date_range("2024-01-02 09:15", periods=50, freq="1min")
    return pd.DataFrame({
        "timestamp": dates,
        "open": np.linspace(100, 105, 50),
        "high": np.linspace(101, 106, 50),
        "low": np.linspace(99, 104, 50),
        "close": np.linspace(100.5, 105.5, 50),
        "volume": np.random.randint(100, 1000, 50),
    })


def test_clean_df_passes(clean_df):
    report = validate_ohlcv(clean_df, timeframe="1m")
    assert report.passed is True
    assert len(report.issues) == 0


def test_invalid_ohlc_detected(clean_df):
    # Make high < low
    clean_df.loc[0, "high"] = 90.0
    clean_df.loc[0, "low"] = 110.0

    report = validate_ohlcv(clean_df, timeframe="1m")
    assert report.passed is False
    assert report.invalid_ohlc == 1

    cleaned = clean_ohlcv(clean_df, timeframe="1m")
    assert len(cleaned) == len(clean_df) - 1


def test_duplicate_timestamp_detected(clean_df):
    # Add duplicate timestamp
    dup_row = clean_df.iloc[[0]].copy()
    corrupted = pd.concat([clean_df, dup_row])

    report = validate_ohlcv(corrupted, timeframe="1m")
    assert report.passed is False
    assert report.duplicate_timestamps >= 1

    cleaned = clean_ohlcv(corrupted, timeframe="1m")
    assert len(cleaned) == len(clean_df)


def test_out_of_session_detected():
    # Bar at 18:00 (out of session)
    dates = pd.to_datetime(["2024-01-02 09:15", "2024-01-02 18:00"])
    df = pd.DataFrame({
        "timestamp": dates,
        "open": [100, 100], "high": [105, 105],
        "low": [95, 95], "close": [102, 102],
        "volume": [500, 500],
    })
    report = validate_ohlcv(df, timeframe="1m")
    assert report.out_of_session == 1

    cleaned = clean_ohlcv(df, timeframe="1m")
    assert len(cleaned) == 1
