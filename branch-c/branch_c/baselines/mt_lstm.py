"""Multi-Timeframe LSTM Baseline WITHOUT Transductive Memory."""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from branch_c.config import ModelConfig, TIMEFRAMES
from branch_c.models.timeframe_encoder import TimeframeEncoder
from branch_c.models.fusion import GatedTimeframeFusion
from branch_c.models.prediction_head import PredictionHead


class MultiTimeframeLSTM(nn.Module):
    """Multi-Timeframe LSTM baseline with standard last-hidden pooling
    and gated fusion, but WITHOUT transductive memory re-weighting.

    Used to isolate the exact value added by the Transductive LSTM mechanism.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.timeframes = list(TIMEFRAMES)
        self.num_timeframes = len(self.timeframes)

        self.encoders = nn.ModuleDict({
            tf: TimeframeEncoder(
                input_dim=cfg.encoder_input_dim,
                hidden_dim=cfg.encoder_hidden_dim,
                num_layers=cfg.encoder_num_layers,
                dropout=cfg.encoder_dropout,
                bidirectional=cfg.encoder_bidirectional,
            )
            for tf in self.timeframes
        })

        concatenated_dim = cfg.encoder_hidden_dim * self.num_timeframes
        self.fusion = GatedTimeframeFusion(
            input_dim=concatenated_dim,
            fusion_dim=cfg.fusion_hidden_dim,
            dropout=cfg.fusion_dropout,
        )

        self.head = PredictionHead(
            input_dim=cfg.fusion_hidden_dim,
            hidden_dims=cfg.head_hidden_dims,
            dropout=cfg.head_dropout,
        )

    def forward(self, batch_inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        last_hidden_list: List[torch.Tensor] = []

        for tf in self.timeframes:
            key = f"x_{tf}"
            x_tf = batch_inputs[key]
            _, last_h = self.encoders[tf](x_tf)
            last_hidden_list.append(last_h)

        concatenated = torch.cat(last_hidden_list, dim=-1)
        fused = self.fusion(concatenated)
        ret, direction = self.head(fused)

        return {
            "return_pred": ret,
            "direction_logits": direction,
            "memory_similarity_score": torch.zeros_like(ret),
            "fused_representation": fused,
        }
