"""Data-contract schemas for Branch C inputs and outputs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

# ── Required raw columns ──────────────────────────────────────────
RAW_COLUMNS = ["timestamp", "company_id", "open", "high", "low", "close", "volume"]

# ── Feature columns produced per timeframe ────────────────────────
BASE_FEATURES = ["open", "high", "low", "close", "volume"]
DERIVED_FEATURES = [
    "log_return", "range_pct", "volume_change",
    "close_to_vwap", "rsi", "macd", "macd_signal_line",
]
ALL_FEATURES = BASE_FEATURES + DERIVED_FEATURES  # 12 total

# ── Prediction output schema ─────────────────────────────────────
PREDICTION_COLUMNS = [
    "company_id",
    "prediction_timestamp",
    "predicted_return_5d",
    "predicted_direction",
    "memory_similarity_score",
    "model_version",
    "model_checksum",
    "feature_version",
]


@dataclass
class MultiTimeframeSample:
    """A single training/inference sample with all seven timeframe sequences.

    All tensors are NumPy arrays of shape (seq_len_tf, num_features).
    """
    x_1m: np.ndarray
    x_3m: np.ndarray
    x_5m: np.ndarray
    x_15m: np.ndarray
    x_45m: np.ndarray
    x_1h: np.ndarray
    x_1d: np.ndarray
    assessment_features: np.ndarray   # (num_timeframes * num_features,)
    target: float                     # 5-day forward return
    company_id: int
    timestamp: str                    # ISO format

    def as_dict(self) -> Dict[str, object]:
        return {
            "x_1m": self.x_1m, "x_3m": self.x_3m, "x_5m": self.x_5m,
            "x_15m": self.x_15m, "x_45m": self.x_45m,
            "x_1h": self.x_1h, "x_1d": self.x_1d,
            "assessment_features": self.assessment_features,
            "target": self.target,
            "company_id": self.company_id,
            "timestamp": self.timestamp,
        }


def validate_raw_columns(columns: List[str]) -> List[str]:
    """Return list of missing required columns."""
    return [c for c in RAW_COLUMNS if c not in columns]
