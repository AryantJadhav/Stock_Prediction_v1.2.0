"""Local no-MySQL smoke test for the TFRecord format and TensorFlow reader."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .tensorflow_training import dataset
from .tfrecord_builder import write_timeframe


def synthetic_ohlcv(days: int = 5) -> pd.DataFrame:
    timestamps, price = [], 1_000.0
    rng = np.random.default_rng(42)
    for day in pd.bdate_range("2025-01-02", periods=days):
        for minute in range(375):
            time = day + pd.Timedelta(hours=9, minutes=15 + minute)
            opening = price
            price *= math_exp(float(rng.normal(0.0, 0.0008)))
            timestamps.append((time, opening, max(opening, price), min(opening, price), price, int(rng.integers(1_000, 20_000))))
    return pd.DataFrame(timestamps, columns=["timestamp", "open", "high", "low", "close", "volume"])


def math_exp(value: float) -> float:
    return float(np.exp(value))


def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="branch-a-sandbox-"))
    try:
        result = write_timeframe(synthetic_ohlcv(), "SANDBOX", "3m", root, 60, 1, 0.001, 100)
        assert result["written"] > 0, result
        batch_images, batch_labels = next(iter(dataset(root / "timeframe=3m" / "split=train", training=False, batch_size=8)))
        assert batch_images.shape[1:] == (60, 60, 2)
        assert batch_labels.shape[0] > 0
        print(f"PASS: {result}; batch={batch_images.shape}")
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
