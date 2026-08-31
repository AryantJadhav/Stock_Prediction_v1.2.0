"""Prediction head for Branch C.

Outputs the 5-day forward return forecast as well as auxiliary directional logits.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """Multi-layer MLP prediction head.

    Input:  Fused multi-timeframe memory representation (batch, input_dim)
    Output:
      - return_pred: (batch, 1) continuous 5-day forward return
      - direction_logits: (batch, 3) classification logits (Down, Neutral, Up)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] | None = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64]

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

        # Primary head: Continuous forward return
        self.return_head = nn.Linear(curr_dim, 1)

        # Auxiliary head: 3-class direction (0: Down, 1: Flat/Neutral, 2: Up)
        self.direction_head = nn.Linear(curr_dim, 3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, input_dim)

        Returns:
            return_pred: (batch, 1)
            direction_logits: (batch, 3)
        """
        feat = self.backbone(x)
        ret = self.return_head(feat)
        direction = self.direction_head(feat)
        return ret, direction
