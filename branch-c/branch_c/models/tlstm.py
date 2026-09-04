"""Full Multi-Timeframe Transductive LSTM (TLSTM) Architecture for Branch C.

Assembles:
  1. 7 Independent Timeframe Encoders (1m, 3m, 5m, 15m, 45m, 1h, 1d)
  2. Multi-Timeframe Transductive Memory conditioned on the current assessment point
  3. Gated Timeframe Fusion Layer
  4. Prediction Head for 5-Day Forward Return
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from branch_c.config import ModelConfig, TIMEFRAMES
from branch_c.models.timeframe_encoder import TimeframeEncoder
from branch_c.models.transductive_memory import MultiTimeframeTransductiveMemory
from branch_c.models.fusion import GatedTimeframeFusion
from branch_c.models.prediction_head import PredictionHead


class MultiTimeframeTLSTM(nn.Module):
    """Complete Branch C Multi-Timeframe Transductive LSTM Model.

    Inputs expected as a dict of timeframe tensors:
      - 'x_1m':  (batch, seq_len_1m, input_dim)
      - 'x_3m':  (batch, seq_len_3m, input_dim)
      - 'x_5m':  (batch, seq_len_5m, input_dim)
      - 'x_15m': (batch, seq_len_15m, input_dim)
      - 'x_45m': (batch, seq_len_45m, input_dim)
      - 'x_1h':  (batch, seq_len_1h, input_dim)
      - 'x_1d':  (batch, seq_len_1d, input_dim)
      - 'assessment_features': (batch, num_timeframes * input_dim)

    Outputs:
      - 'return_pred': (batch, 1) continuous 5-day return
      - 'direction_logits': (batch, 3) classification logits
      - 'memory_weights': List of 7 weight tensors (batch, seq_len_i)
      - 'mean_similarity': (batch, 1) average cosine similarity / confidence score
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.timeframes = list(TIMEFRAMES)
        self.num_timeframes = len(self.timeframes)

        # ── 1. Independent Encoders per Timeframe ───────────────────────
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

        # ── 2. Assessment Point Projection & Transductive Memory ───────
        assessment_dim = self.num_timeframes * cfg.encoder_input_dim
        self.transductive_memory = MultiTimeframeTransductiveMemory(
            hidden_dim=cfg.encoder_hidden_dim,
            assessment_dim=assessment_dim,
            num_timeframes=self.num_timeframes,
            projection_dim=cfg.memory_projection_dim,
            eta=cfg.locality_eta,
        )

        # ── 3. Gated Multi-Timeframe Fusion ────────────────────────────
        concatenated_memory_dim = cfg.encoder_hidden_dim * self.num_timeframes
        self.fusion = GatedTimeframeFusion(
            input_dim=concatenated_memory_dim,
            fusion_dim=cfg.fusion_hidden_dim,
            dropout=cfg.fusion_dropout,
        )

        # ── 4. Prediction Head ─────────────────────────────────────────
        # n_horizons comes from ModelConfig.output_dim so a checkpoint's head
        # shape is recorded alongside its weights; the TrainingConfig horizon
        # list is what sets it at build time.
        self.head = PredictionHead(
            input_dim=cfg.fusion_hidden_dim,
            hidden_dims=cfg.head_hidden_dims,
            dropout=cfg.head_dropout,
            n_horizons=int(getattr(cfg, "output_dim", 1) or 1),
        )

    def forward(
        self,
        batch_inputs: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        """Execute full Branch-C TLSTM forward pass.

        Args:
            batch_inputs: Dictionary containing 'x_{tf}' for each timeframe
                          and 'assessment_features'.

        Returns:
            Dictionary with 'return_pred', 'direction_logits',
            'memory_weights', and 'fused_representation'.
        """
        hidden_states_list: List[torch.Tensor] = []

        # 1. Temporal encoding across all 7 timeframes
        for tf in self.timeframes:
            key = f"x_{tf}"
            if key not in batch_inputs:
                raise KeyError(f"Missing required timeframe input tensor: {key}")
            x_tf = batch_inputs[key]
            h_states, _ = self.encoders[tf](x_tf)
            hidden_states_list.append(h_states)

        # 2. Transductive memory retrieval
        assessment = batch_inputs["assessment_features"]
        fused_memories, all_weights = self.transductive_memory(
            hidden_states_list, assessment
        )

        # 3. Gated fusion
        fused_rep = self.fusion(fused_memories)

        # 4. Prediction
        return_pred, direction_logits = self.head(fused_rep)

        # Average memory similarity metric (for assembler confidence score)
        # Higher maximum weight corresponds to stronger localized regime match
        sim_scores = [w.max(dim=-1, keepdim=True)[0] for w in all_weights]
        mean_sim = torch.stack(sim_scores, dim=0).mean(dim=0)

        return {
            "return_pred": return_pred,
            "direction_logits": direction_logits,
            "memory_weights": all_weights,
            "fused_representation": fused_rep,
            "memory_similarity_score": mean_sim,
        }
