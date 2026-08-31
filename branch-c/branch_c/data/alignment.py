"""Cross-timeframe timestamp alignment.

At prediction time T, each timeframe may only contribute bars
whose end-timestamp is ≤ T.  Partially completed bars are excluded.

This module computes the latest-available bar for each timeframe
given a prediction timestamp.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import pandas as pd
import numpy as np

from branch_c.config import TIMEFRAMES, NSE_OPEN_HOUR, NSE_OPEN_MIN, NSE_CLOSE_HOUR, NSE_CLOSE_MIN

# Bar durations in minutes (1d handled separately)
_BAR_MINUTES: Dict[str, int] = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "45m": 45, "1h": 60,
}


def latest_completed_bar(prediction_ts: pd.Timestamp,
                         timeframe: str) -> pd.Timestamp:
    """Return the start-timestamp of the latest COMPLETED bar at or before
    ``prediction_ts`` for the given timeframe.

    For daily bars, returns the close of the most recent completed trading day.

    Rules:
      - A bar starting at time S with duration D is "completed" at S + D.
      - We only use a bar if its completion time ≤ prediction_ts.
    """
    if timeframe == "1d":
        # Daily bar is completed at market close (15:30 IST).
        # If prediction_ts is before today's close, use previous day's bar.
        close_time = prediction_ts.normalize() + timedelta(
            hours=NSE_CLOSE_HOUR, minutes=NSE_CLOSE_MIN + 1)
        if prediction_ts < close_time:
            # Previous trading day — simplification: just go back 1 calendar day.
            # The data loader handles weekends/holidays via available bars.
            return (prediction_ts - timedelta(days=1)).normalize()
        return prediction_ts.normalize()

    bar_dur = _BAR_MINUTES[timeframe]
    session_start = prediction_ts.normalize() + timedelta(
        hours=NSE_OPEN_HOUR, minutes=NSE_OPEN_MIN)

    if prediction_ts < session_start:
        # Before market open — use last bar of previous day
        prev_day = (prediction_ts - timedelta(days=1)).normalize()
        prev_close = prev_day + timedelta(hours=NSE_CLOSE_HOUR, minutes=NSE_CLOSE_MIN)
        return _floor_to_bar(prev_close, bar_dur, prev_day)

    # Minutes since session start
    elapsed = (prediction_ts - session_start).total_seconds() / 60.0
    # Number of complete bars
    n_complete = int(elapsed // bar_dur)
    if n_complete < 1:
        # Not even one bar completed today — use previous day
        prev_day = (prediction_ts - timedelta(days=1)).normalize()
        prev_close = prev_day + timedelta(hours=NSE_CLOSE_HOUR, minutes=NSE_CLOSE_MIN)
        return _floor_to_bar(prev_close, bar_dur, prev_day)

    latest_start = session_start + timedelta(minutes=(n_complete - 1) * bar_dur)
    return latest_start


def _floor_to_bar(ts: pd.Timestamp, bar_dur_min: int,
                  day: pd.Timestamp) -> pd.Timestamp:
    session_start = day + timedelta(hours=NSE_OPEN_HOUR, minutes=NSE_OPEN_MIN)
    elapsed = (ts - session_start).total_seconds() / 60.0
    n = max(0, int(elapsed // bar_dur_min))
    if n == 0:
        return session_start
    return session_start + timedelta(minutes=(n - 1) * bar_dur_min)


def align_timeframes(prediction_ts: pd.Timestamp
                     ) -> Dict[str, pd.Timestamp]:
    """For a given prediction timestamp, return the latest completed
    bar timestamp for each of the 7 locked timeframes.

    Returns a dict: {timeframe: latest_bar_timestamp}
    """
    return {tf: latest_completed_bar(prediction_ts, tf) for tf in TIMEFRAMES}


def get_lookback_window(df: pd.DataFrame, end_ts: pd.Timestamp,
                        seq_len: int) -> pd.DataFrame:
    """Extract the most recent ``seq_len`` bars ending at or before ``end_ts``.

    Args:
        df: DataFrame with 'timestamp' column, sorted chronologically.
        end_ts: Latest allowed timestamp (inclusive).
        seq_len: Number of bars to retrieve.

    Returns:
        DataFrame of at most ``seq_len`` rows.
    """
    mask = df["timestamp"] <= end_ts
    eligible = df[mask]
    return eligible.tail(seq_len).reset_index(drop=True)


def verify_no_future_leakage(
    sample_timestamp: pd.Timestamp,
    timeframe_data: Dict[str, pd.DataFrame],
) -> bool:
    """Assert that no timeframe data extends beyond the sample timestamp.

    Raises AssertionError with details if leakage is detected.
    """
    for tf, df in timeframe_data.items():
        if len(df) == 0:
            continue
        max_ts = pd.to_datetime(df["timestamp"]).max()
        assert max_ts <= sample_timestamp, (
            f"LEAKAGE in {tf}: max data timestamp {max_ts} > "
            f"prediction timestamp {sample_timestamp}"
        )
    return True
