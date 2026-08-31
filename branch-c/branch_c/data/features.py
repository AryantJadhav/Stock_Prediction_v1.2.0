"""Feature engineering — deterministic, chronological, no future leakage.

Every feature is computed using ONLY past/current data at each row.
Normalization statistics (mean/std) are fitted on TRAIN split only
and frozen for validation/test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from branch_c.config import FeatureConfig


@dataclass
class NormStats:
    """Per-feature mean and std — fitted on training data only."""
    mean: np.ndarray   # (num_features,)
    std: np.ndarray    # (num_features,)

    def save(self, path: str) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str) -> "NormStats":
        data = np.load(path)
        return cls(mean=data["mean"], std=data["std"])


def compute_features(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Compute all configured features for a single-stock, single-timeframe df.

    Input must have columns: timestamp, open, high, low, close, volume
    Output adds derived feature columns; original columns are preserved.
    All computations are strictly chronological (no lookahead).
    """
    df = df.copy()
    df = df.sort_values("timestamp").reset_index(drop=True)

    o = pd.to_numeric(df["open"], errors="coerce").fillna(100.0).clip(lower=1e-4)
    h = pd.to_numeric(df["high"], errors="coerce").fillna(100.0).clip(lower=1e-4)
    l = pd.to_numeric(df["low"], errors="coerce").fillna(100.0).clip(lower=1e-4)
    c = pd.to_numeric(df["close"], errors="coerce").fillna(100.0).clip(lower=1e-4)
    v = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)

    # ── Log return ────────────────────────────────────────────────
    if cfg.use_log_return:
        c_prev = c.shift(1).bfill().clip(lower=1e-4)
        ret = np.log(c / c_prev)
        df["log_return"] = ret.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # ── Price range % ────────────────────────────────────────────
    if cfg.use_range_pct:
        rng = (h - l) / c.clip(lower=1e-4)
        df["range_pct"] = rng.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # ── Volume change ────────────────────────────────────────────
    if cfg.use_volume_change:
        v_safe = v.clip(lower=1.0)
        v_prev = v_safe.shift(1).bfill().clip(lower=1.0)
        v_chg = np.log(v_safe / v_prev)
        df["volume_change"] = v_chg.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # ── Close-to-VWAP ───────────────────────────────────────────
    if cfg.use_close_to_vwap:
        typical_price = (h + l + c) / 3.0
        cum_tp_vol = (typical_price * v_safe).cumsum()
        cum_vol = v_safe.cumsum().clip(lower=1.0)
        vwap = cum_tp_vol / cum_vol
        vwap_diff = (c - vwap) / c.clip(lower=1e-4)
        df["close_to_vwap"] = vwap_diff.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # ── RSI ──────────────────────────────────────────────────────
    if cfg.use_rsi:
        df["rsi"] = _compute_rsi(c, cfg.rsi_period)

    # ── MACD ─────────────────────────────────────────────────────
    if cfg.use_macd:
        macd_line, signal_line = _compute_macd(
            c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
        df["macd"] = macd_line
        df["macd_signal_line"] = signal_line

    # Final sweep: replace any unexpected inf or NaN
    for col in get_feature_columns(cfg):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], 0.0).fillna(0.0)

    return df


def _compute_rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder's RSI — uses only past data (exponential moving average)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.clip(lower=1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.replace([np.inf, -np.inf], 50.0).fillna(50.0)


def _compute_macd(close: pd.Series, fast: int, slow: int,
                  signal: int) -> Tuple[pd.Series, pd.Series]:
    """MACD line and signal line — EMA-based, no future data."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = (ema_fast - ema_slow).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean().replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return macd_line, signal_line


def get_feature_columns(cfg: FeatureConfig) -> list[str]:
    """Return ordered list of feature column names based on config."""
    cols = ["open", "high", "low", "close", "volume"]
    if cfg.use_log_return:
        cols.append("log_return")
    if cfg.use_range_pct:
        cols.append("range_pct")
    if cfg.use_volume_change:
        cols.append("volume_change")
    if cfg.use_close_to_vwap:
        cols.append("close_to_vwap")
    if cfg.use_rsi:
        cols.append("rsi")
    if cfg.use_macd:
        cols.extend(["macd", "macd_signal_line"])
    return cols


def fit_normalization(df: pd.DataFrame, feature_cols: list[str]) -> NormStats:
    """Compute mean/std from training data only."""
    values = df[feature_cols].values.astype(np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)
    std = np.where((std < 1e-6) | np.isnan(std) | np.isinf(std), 1.0, std)
    mean = np.where(np.isnan(mean) | np.isinf(mean), 0.0, mean)
    return NormStats(mean=mean, std=std)


def apply_normalization(df: pd.DataFrame, feature_cols: list[str],
                        stats: NormStats) -> pd.DataFrame:
    """Z-score normalize using pre-fitted statistics (no data leakage)."""
    df = df.copy()
    values = df[feature_cols].values.astype(np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = (values - stats.mean) / stats.std
    normalized = np.clip(normalized, -10.0, 10.0)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    df[feature_cols] = normalized
    return df
