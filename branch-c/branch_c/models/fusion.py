"""Gated multi-timeframe fusion module.

Combines the memory vectors from each of the 7 timeframe encoders.
Applies a learnable gating mechanism to dynamically control the
contribution of each temporal scale.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedTimeframeFusion(nn.Module):
    """Gated fusion across multi-timeframe memory vectors.

    Input:  Concatenated memory tensor of shape (batch, num_timeframes * hidden_dim)
    Output: Fused representation of shape (batch, fusion_hidden_dim)
    """

    def __init__(
        self,
        input_dim: int,
        fusion_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.fusion_dim = fusion_dim

        # Feature transformation
        self.transform = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Gating gate
        self.gate = nn.Sequential(
            nn.Linear(input_dim, fusion_dim),
            nn.Sigmoid(),
        )

        # Output projection with residual connection if dims match
        self.out_proj = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, concatenated_memories: torch.Tensor) -> torch.Tensor:
        """
        Args:
            concatenated_memories: (batch, num_timeframes * hidden_dim)

        Returns:
            fused: (batch, fusion_dim)
        """
        h = self.transform(concatenated_memories)
        g = self.gate(concatenated_memories)
        gated = h * g
        out = self.out_proj(gated)
        return out
