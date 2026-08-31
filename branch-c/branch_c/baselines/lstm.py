"""Standard Single-Timeframe LSTM Baseline."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from branch_c.config import ModelConfig
from branch_c.models.timeframe_encoder import TimeframeEncoder
from branch_c.models.prediction_head import PredictionHead


class SingleTimeframeLSTM(nn.Module):
    """Standard LSTM baseline using only a single timeframe (default: '1d')."""

    def __init__(self, cfg: ModelConfig, target_timeframe: str = "1d"):
        super().__init__()
        self.target_timeframe = target_timeframe
        self.encoder = TimeframeEncoder(
            input_dim=cfg.encoder_input_dim,
            hidden_dim=cfg.encoder_hidden_dim,
            num_layers=cfg.encoder_num_layers,
            dropout=cfg.encoder_dropout,
            bidirectional=cfg.encoder_bidirectional,
        )
        self.head = PredictionHead(
            input_dim=cfg.encoder_hidden_dim,
            hidden_dims=cfg.head_hidden_dims,
            dropout=cfg.head_dropout,
        )

    def forward(self, batch_inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        key = f"x_{self.target_timeframe}"
        if key not in batch_inputs:
            # Fallback to any available timeframe
            key = [k for k in batch_inputs if k.startswith("x_")][0]

        x = batch_inputs[key]
        _, last_h = self.encoder(x)
        ret, direction = self.head(last_h)

        return {
            "return_pred": ret,
            "direction_logits": direction,
            "memory_similarity_score": torch.zeros_like(ret),
        }
