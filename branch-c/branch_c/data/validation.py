"""OHLCV data validation — enforces integrity before any model touches it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from branch_c.config import NSE_OPEN_HOUR, NSE_OPEN_MIN, NSE_CLOSE_HOUR, NSE_CLOSE_MIN


@dataclass
class ValidationReport:
    timeframe: str
    company_id: Optional[int]
    total_rows: int
    null_timestamps: int
    duplicate_timestamps: int
    invalid_ohlc: int
    zero_volume: int
    out_of_session: int
    passed: bool
    issues: List[str]


def validate_ohlcv(df: pd.DataFrame, timeframe: str = "unknown",
                   company_id: int | None = None) -> ValidationReport:
    """Validate a single-timeframe, single-stock OHLCV dataframe.

    Expects columns: timestamp, open, high, low, close, volume.
    Returns a ValidationReport; does NOT modify df.
    """
    issues: List[str] = []
    n = len(df)

    # ── Null timestamps ──
    null_ts = int(df["timestamp"].isna().sum())
    if null_ts:
        issues.append(f"{null_ts} null timestamps")

    # ── Duplicate timestamps ──
    dup_ts = int(df["timestamp"].duplicated().sum())
    if dup_ts:
        issues.append(f"{dup_ts} duplicate timestamps")

    # ── Invalid OHLC relationships ──
    inv = 0
    if n > 0:
        o, h, l, c = df["open"], df["high"], df["low"], df["close"]
        bad = (h < l) | (o < l) | (c < l) | (o > h) | (c > h)
        inv = int(bad.sum())
        if inv:
            issues.append(f"{inv} invalid OHLC bars")

    # ── Zero / null volume ──
    zv = int((df["volume"].isna() | (df["volume"] == 0)).sum())
    if zv:
        issues.append(f"{zv} zero/null volume bars")

    # ── Out-of-session bars (for intraday only) ──
    oos = 0
    if timeframe != "1d" and n > 0:
        ts = pd.to_datetime(df["timestamp"])
        session_start = ts.dt.hour * 60 + ts.dt.minute
        open_min = NSE_OPEN_HOUR * 60 + NSE_OPEN_MIN
        close_min = NSE_CLOSE_HOUR * 60 + NSE_CLOSE_MIN
        outside = (session_start < open_min) | (session_start > close_min)
        oos = int(outside.sum())
        if oos:
            issues.append(f"{oos} out-of-session bars")

    passed = len(issues) == 0
    return ValidationReport(
        timeframe=timeframe,
        company_id=company_id,
        total_rows=n,
        null_timestamps=null_ts,
        duplicate_timestamps=dup_ts,
        invalid_ohlc=inv,
        zero_volume=zv,
        out_of_session=oos,
        passed=passed,
        issues=issues,
    )


def clean_ohlcv(df: pd.DataFrame, timeframe: str = "unknown") -> pd.DataFrame:
    """Apply minimal cleaning: drop nulls, duplicates, out-of-session, invalid OHLC.

    Returns a new DataFrame — never modifies in place.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset=["timestamp"], keep="first")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Remove invalid OHLC
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    valid = ~((h < l) | (o < l) | (c < l) | (o > h) | (c > h))
    df = df[valid].reset_index(drop=True)

    # Remove out-of-session for intraday
    if timeframe != "1d":
        ts = df["timestamp"]
        mins = ts.dt.hour * 60 + ts.dt.minute
        open_min = NSE_OPEN_HOUR * 60 + NSE_OPEN_MIN
        close_min = NSE_CLOSE_HOUR * 60 + NSE_CLOSE_MIN
        in_session = (mins >= open_min) & (mins <= close_min)
        df = df[in_session].reset_index(drop=True)

    return df
