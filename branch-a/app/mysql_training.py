"""Train Branch A directly from a per-symbol MySQL candle table.

This module is separate while the initial Branch A training CLI remains CSV
based. It never writes to MySQL and requires only SELECT permission.
"""

from __future__ import annotations

import argparse
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import mysql.connector
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .features import make_examples
from .model import GafCnn

TABLE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


def load_closes(table: str) -> pd.DataFrame:
    """Load valid, completed minute closes in chronological order."""
    if not TABLE_NAME.fullmatch(table):
        raise ValueError("mysql table must be a simple table identifier")
    required = ("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_DATABASE", "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"missing MySQL configuration: {', '.join(missing)}")
    connection = mysql.connector.connect(
        host=os.environ["BRANCH_A_MYSQL_HOST"],
        port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
        database=os.environ["BRANCH_A_MYSQL_DATABASE"],
        user=os.environ["BRANCH_A_MYSQL_USER"],
        password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
        connection_timeout=10,
    )
    try:
        frame = pd.read_sql(
            f"SELECT record_date AS timestamp, close_price AS close FROM `{table}` "
            "WHERE record_date IS NOT NULL AND close_price > 0 ORDER BY record_date ASC",
            connection,
        )
    finally:
        connection.close()
    if frame.empty:
        raise ValueError(f"no valid candles found in MySQL table {table}")
    if frame["timestamp"].duplicated().any():
        raise ValueError(f"MySQL table {table} contains duplicate record_date values")
    return frame


def train_from_mysql(table: str, output: Path, window_size: int, horizon: int, threshold: float, epochs: int) -> None:
    closes = load_closes(table)["close"].to_numpy(dtype=np.float64)
    images, labels = make_examples(closes, window_size, horizon, threshold)
    split = int(len(images) * 0.8)
    if split < 1 or len(images) - split < 1:
        raise ValueError("not enough examples after chronological train/validation split")
    model = GafCnn()
    loader = DataLoader(TensorDataset(torch.from_numpy(images[:split]), torch.from_numpy(labels[:split])), batch_size=64, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for batch_images, batch_labels in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch_images), batch_labels)
            loss.backward()
            optimizer.step()
    model.eval()
    validation_images, validation_labels = torch.from_numpy(images[split:]), torch.from_numpy(labels[split:])
    with torch.inference_mode():
        accuracy = (model(validation_images).argmax(dim=1) == validation_labels).float().mean().item()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "model_version": f"branch-a-{table.lower()}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "symbol": table.upper(), "window_size": window_size, "horizon_minutes": horizon,
        "threshold": threshold, "validation_accuracy": accuracy,
    }, output)
    print(f"validation_accuracy={accuracy:.4f}; model={output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--threshold", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train_from_mysql(args.table, args.output, args.window_size, args.horizon, args.threshold, args.epochs)


if __name__ == "__main__":
    main()
