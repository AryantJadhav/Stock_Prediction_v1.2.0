"""Leak-safe candle preparation and Gramian Angular Field encoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


CLASS_DOWN = 0
CLASS_NO_TRADE = 1
CLASS_UP = 2
CLASS_NAMES = ("DOWN", "NO_TRADE", "UP")


@dataclass(frozen=True)
class Candle:
    timestamp: str
    close: float


def closes_from_candles(candles: Iterable[Candle], expected_window: int | None = None) -> np.ndarray:
    """Validate a completed, strictly time-ordered candle window."""
    items = list(candles)
    if expected_window is not None and len(items) != expected_window:
        raise ValueError(f"expected exactly {expected_window} candles, got {len(items)}")
    if len(items) < 2:
        raise ValueError("at least two candles are required")
    timestamps = [item.timestamp for item in items]
    if any(left >= right for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("candle timestamps must be strictly increasing")
    closes = np.asarray([item.close for item in items], dtype=np.float64)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("close values must be finite and greater than zero")
    return closes


def window_signal(closes: np.ndarray) -> np.ndarray:
    """Return log returns with an initial zero, using no data outside `closes`."""
    if closes.ndim != 1 or len(closes) < 2:
        raise ValueError("closes must be a one-dimensional array with at least two values")
    returns = np.empty(len(closes), dtype=np.float64)
    returns[0] = 0.0
    returns[1:] = np.diff(np.log(closes))
    return returns


def scale_to_unit_interval(signal: np.ndarray) -> np.ndarray:
    """Map one input window to [-1, 1] for GAF, without global-dataset scaling."""
    low, high = float(signal.min()), float(signal.max())
    if np.isclose(low, high):
        return np.zeros_like(signal, dtype=np.float32)
    scaled = 2.0 * (signal - low) / (high - low) - 1.0
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def gaf_channels(closes: np.ndarray) -> np.ndarray:
    """Create 2 x N x N GASF/GADF channels from one completed price window."""
    x = scale_to_unit_interval(window_signal(closes))
    sin_phi = np.sqrt(np.clip(1.0 - x * x, 0.0, 1.0))
    gasf = np.outer(x, x) - np.outer(sin_phi, sin_phi)
    gadf = np.outer(sin_phi, x) - np.outer(x, sin_phi)
    return np.stack((gasf, gadf), axis=0).astype(np.float32)


def direction_label(current_close: float, future_close: float, threshold: float) -> int:
    """Three-class label; threshold must include estimated trading costs."""
    forward_return = np.log(future_close / current_close)
    if forward_return > threshold:
        return CLASS_UP
    if forward_return < -threshold:
        return CLASS_DOWN
    return CLASS_NO_TRADE


def make_examples(closes: np.ndarray, window_size: int, horizon: int, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Build examples whose labels are strictly after their input windows."""
    if horizon < 1 or window_size < 2:
        raise ValueError("window_size must be >= 2 and horizon must be >= 1")
    last_start = len(closes) - window_size - horizon
    if last_start < 0:
        raise ValueError("not enough candles for one window and its future label")
    images, labels = [], []
    for start in range(last_start + 1):
        end = start + window_size
        images.append(gaf_channels(closes[start:end]))
        labels.append(direction_label(closes[end - 1], closes[end - 1 + horizon], threshold))
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64)
