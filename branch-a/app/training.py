"""Chronological offline training entry point for Branch A."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .features import make_examples
from .model import GafCnn


def train(csv_path: Path, output_path: Path, symbol: str, window_size: int, horizon: int, threshold: float, epochs: int) -> None:
    frame = pd.read_csv(csv_path)
    if not {"timestamp", "close"}.issubset(frame.columns):
        raise ValueError("CSV requires timestamp and close columns")
    frame = frame.sort_values("timestamp", kind="stable")
    if frame["timestamp"].duplicated().any():
        raise ValueError("CSV contains duplicate candle timestamps")
    closes = frame["close"].to_numpy(dtype=np.float64)
    images, labels = make_examples(closes, window_size, horizon, threshold)
    split = int(len(images) * 0.8)
    if split < 1 or len(images) - split < 1:
        raise ValueError("not enough examples after chronological train/validation split")
    train_set = TensorDataset(torch.from_numpy(images[:split]), torch.from_numpy(labels[:split]))
    validation_images, validation_labels = torch.from_numpy(images[split:]), torch.from_numpy(labels[split:])
    model = GafCnn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(train_set, batch_size=64, shuffle=True)
    for _ in range(epochs):
        model.train()
        for batch_images, batch_labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_images), batch_labels)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        accuracy = (model(validation_images).argmax(dim=1) == validation_labels).float().mean().item()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_version": f"branch-a-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "symbol": symbol.upper(), "window_size": window_size,
        "horizon_minutes": horizon, "threshold": threshold,
        "validation_accuracy": accuracy,
    }, output_path)
    print(f"validation_accuracy={accuracy:.4f}; model={output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train(args.csv, args.output, args.symbol, args.window_size, args.horizon, args.threshold, args.epochs)


if __name__ == "__main__":
    main()
