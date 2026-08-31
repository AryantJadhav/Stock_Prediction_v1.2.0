"""Tests for cross-timeframe alignment."""
import pandas as pd
import pytest

from branch_c.data.alignment import (
    latest_completed_bar,
    align_timeframes,
    get_lookback_window,
    verify_no_future_leakage,
)


def test_latest_completed_bar_15m():
    pred_ts = pd.Timestamp("2024-01-02 10:18:00")
    # 09:15 to 10:18 is 63 minutes elapsed. Complete 15m bars: 4 (09:15, 09:30, 09:45, 10:00)
    # The latest completed bar started at 10:00
    bar_start = latest_completed_bar(pred_ts, "15m")
    assert bar_start == pd.Timestamp("2024-01-02 10:00:00")


def test_latest_completed_bar_1h():
    pred_ts = pd.Timestamp("2024-01-02 10:45:00")
    # 09:15 to 10:45 is 90 mins. 1 complete 1h bar (09:15-10:15).
    bar_start = latest_completed_bar(pred_ts, "1h")
    assert bar_start == pd.Timestamp("2024-01-02 09:15:00")


def test_align_timeframes_covers_all_seven():
    pred_ts = pd.Timestamp("2024-01-02 14:00:00")
    aligned = align_timeframes(pred_ts)

    expected = {"1m", "3m", "5m", "15m", "45m", "1h", "1d"}
    assert set(aligned.keys()) == expected
    for tf, ts in aligned.items():
        assert ts <= pred_ts


def test_lookback_window_respects_end_ts():
    dates = pd.date_range("2024-01-02 09:15", periods=100, freq="1min")
    df = pd.DataFrame({"timestamp": dates, "val": range(100)})

    end_ts = pd.Timestamp("2024-01-02 09:45")
    window = get_lookback_window(df, end_ts, seq_len=10)

    assert len(window) == 10
    assert window["timestamp"].max() <= end_ts
    assert window["timestamp"].iloc[-1] == end_ts


def test_no_future_leakage_assertion():
    pred_ts = pd.Timestamp("2024-01-02 12:00:00")
    tf_data = {
        "1m": pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-02 11:59:00")]}),
        "1d": pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-01 15:30:00")]}),
    }
    assert verify_no_future_leakage(pred_ts, tf_data) is True

    # Intentionally corrupt with future data
    tf_data_corrupt = {
        "1m": pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-02 12:05:00")]}),
    }
    with pytest.raises(AssertionError, match="LEAKAGE"):
        verify_no_future_leakage(pred_ts, tf_data_corrupt)
