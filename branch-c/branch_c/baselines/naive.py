"""Naive / Persistence Baseline for 5-Day Forward Return."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class NaiveBaseline(nn.Module):
    """Predicts zero return (random walk hypothesis) or historical trailing return."""

    def __init__(self, mode: str = "zero"):
        super().__init__()
        self.mode = mode

    def forward(self, batch_inputs: dict) -> dict:
        batch_size = next(iter(batch_inputs.values())).shape[0]
        device = next(iter(batch_inputs.values())).device

        if self.mode == "zero":
            pred = torch.zeros((batch_size, 1), device=device)
        elif self.mode == "trailing":
            # Use last 1d return if available
            x_1d = batch_inputs.get("x_1d")
            if x_1d is not None:
                # Log return column is index 5
                pred = x_1d[:, -1, 5:6]
            else:
                pred = torch.zeros((batch_size, 1), device=device)
        else:
            pred = torch.zeros((batch_size, 1), device=device)

        direction = torch.zeros((batch_size, 3), device=device)
        direction[:, 1] = 1.0  # Neutral class

        return {
            "return_pred": pred,
            "direction_logits": direction,
            "memory_similarity_score": torch.zeros((batch_size, 1), device=device),
        }
