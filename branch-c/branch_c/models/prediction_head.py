"""Prediction head for Branch C.

Emits a forward-return forecast and a 3-class direction for EVERY configured
horizon (3m, 5m, 15m, 30m, 45m, 1h, 1d), not a single 5-day number.

Why one head rather than seven separate models: the horizons share the same
market state, so the fused multi-timeframe representation is common to all of
them. Splitting into independent models would relearn that representation seven
times on the same data. A shared backbone with per-horizon output layers lets
the short horizons -- which have far more signal-to-noise trouble -- benefit
from the representation the long horizons help shape.

The head stays backward compatible: with a single horizon it produces the same
(batch, 1) and (batch, 3) shapes the original emitted.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """Multi-layer MLP prediction head with per-horizon outputs.

    Input:  Fused multi-timeframe memory representation (batch, input_dim)
    Output:
      - return_pred: (batch, n_horizons) continuous forward return per horizon
      - direction_logits: (batch, n_horizons, 3) logits (Down, Neutral, Up)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] | None = None,
        dropout: float = 0.3,
        n_horizons: int = 1,
        n_classes: int = 3,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]
        self.n_horizons = int(n_horizons)
        self.n_classes = int(n_classes)

        layers: List[nn.Module] = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(curr_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            curr_dim = h_dim

        self.backbone = nn.Sequential(*layers)

        # One output unit per horizon, sharing the backbone above.
        self.return_head = nn.Linear(curr_dim, self.n_horizons)
        self.direction_head = nn.Linear(curr_dim, self.n_horizons * self.n_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, input_dim)

        Returns:
            return_pred: (batch, n_horizons)
            direction_logits: (batch, n_horizons, 3)
        """
        feat = self.backbone(x)
        return_pred = self.return_head(feat)
        direction_logits = self.direction_head(feat).view(
            -1, self.n_horizons, self.n_classes)
        if self.n_horizons == 1:
            # Single-horizon callers (the baselines, and every checkpoint from
            # before multi-horizon) expect (batch, 3), not (batch, 1, 3).
            # Keeping the extra axis would silently change their contract.
            direction_logits = direction_logits.squeeze(1)
        return return_pred, direction_logits
