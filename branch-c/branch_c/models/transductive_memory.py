"""Transductive Memory Module.

Implements the core T-LSTM mechanism from:
  Karevan & Suykens (2020), "Transductive LSTM for time-series prediction"
  Peivandizadeh et al. (2024), IEEE Access

The transductive modification operates at the MEMORY RETRIEVAL level:
historical hidden states are re-weighted by their cosine similarity to
the current assessment-point representation, governed by the locality
parameter η (eta).

This is NOT standard attention.  Key differences:
  1. Weights are based on COSINE SIMILARITY (not learned query-key dot-product)
  2. The locality parameter η controls sharpness (not learned temperature)
  3. The assessment point represents the CURRENT market state (not a learned query)
  4. The mechanism implements the TRANSDUCTIVE PRINCIPLE: samples similar to the
     current test point receive higher influence

Mathematical formulation:
    Given:
      H = {h_1, h_2, ..., h_T}  — historical hidden states from LSTM encoder
      x_assess                   — assessment point feature vector
      η                          — locality parameter (hyperparameter)

    Compute:
      α_t = exp(η · cos_sim(h_t, h_assess)) / Σ_j exp(η · cos_sim(h_j, h_assess))

    where:
      h_assess = W_proj · x_assess  (project assessment to hidden space)
      cos_sim(a, b) = (a · b) / (||a|| · ||b||)

    Output:
      m = Σ_t α_t · h_t  (memory-weighted representation)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransductiveMemory(nn.Module):
    """Transductive memory re-weighting for a single timeframe.

    Takes historical hidden states and an assessment-point vector,
    computes cosine-similarity-based transductive weights, and
    returns the similarity-weighted memory representation.
    """

    def __init__(self, hidden_dim: int, assessment_dim: int,
                 projection_dim: int = 64, eta: float = 10.0):
        """
        Args:
            hidden_dim:     Dimension of LSTM hidden states.
            assessment_dim: Dimension of the assessment-point vector.
            projection_dim: Shared projection space for similarity.
            eta:            Locality parameter — controls transductive focus.
                            η=0 → uniform weighting (standard LSTM).
                            η→∞ → only the most similar state contributes.
        """
        super().__init__()
        self.eta = eta
        self.projection_dim = projection_dim

        # Project hidden states and assessment point into shared space
        self.proj_hidden = nn.Linear(hidden_dim, projection_dim, bias=False)
        self.proj_assess = nn.Linear(assessment_dim, projection_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor,
                assessment: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_dim) — from LSTM encoder
            assessment:    (batch, assessment_dim) — current market state

        Returns:
            memory:     (batch, hidden_dim) — transductively-weighted memory
            weights:    (batch, seq_len) — transductive weights (for inspection)
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape

        # Project to shared space
        h_proj = self.proj_hidden(hidden_states)     # (batch, seq_len, proj_dim)
        a_proj = self.proj_assess(assessment)        # (batch, proj_dim)

        # Compute cosine similarity between each hidden state and assessment
        # h_proj: (batch, seq_len, proj_dim)
        # a_proj: (batch, 1, proj_dim) after unsqueeze
        a_proj = a_proj.unsqueeze(1)                 # (batch, 1, proj_dim)

        # Cosine similarity with numerical stability
        h_norm = F.normalize(h_proj, p=2, dim=-1, eps=1e-6)   # (batch, seq_len, proj_dim)
        a_norm = F.normalize(a_proj, p=2, dim=-1, eps=1e-6)   # (batch, 1, proj_dim)
        cos_sim = (h_norm * a_norm).sum(dim=-1)               # (batch, seq_len)
        cos_sim = torch.clamp(cos_sim, -1.0, 1.0)

        # Transductive weights: softmax(η · cos_sim)
        weights = F.softmax(self.eta * cos_sim, dim=-1)  # (batch, seq_len)

        # Weighted sum of hidden states
        # weights: (batch, seq_len, 1)  ×  hidden_states: (batch, seq_len, hidden_dim)
        memory = torch.bmm(
            weights.unsqueeze(1),      # (batch, 1, seq_len)
            hidden_states              # (batch, seq_len, hidden_dim)
        ).squeeze(1)                   # (batch, hidden_dim)

        return memory, weights


class MultiTimeframeTransductiveMemory(nn.Module):
    """Apply transductive memory independently to each timeframe,
    then concatenate the resulting memory vectors.

    This preserves each timeframe's temporal resolution while allowing
    the assessment point to independently query each temporal scale.
    """

    def __init__(self, hidden_dim: int, assessment_dim: int,
                 num_timeframes: int = 7, projection_dim: int = 64,
                 eta: float = 10.0):
        super().__init__()
        self.num_timeframes = num_timeframes

        # One transductive memory module per timeframe
        self.memories = nn.ModuleList([
            TransductiveMemory(hidden_dim, assessment_dim, projection_dim, eta)
            for _ in range(num_timeframes)
        ])

        self.output_dim = hidden_dim * num_timeframes

    def forward(self, timeframe_hidden_states: list[torch.Tensor],
                assessment: torch.Tensor
                ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            timeframe_hidden_states: List of 7 tensors, each (batch, seq_len_i, hidden_dim)
            assessment:              (batch, assessment_dim) — shared assessment point

        Returns:
            fused_memory:  (batch, hidden_dim * 7) — concatenated memory vectors
            all_weights:   List of 7 weight tensors for inspection
        """
        memories = []
        all_weights = []

        for i, mem_module in enumerate(self.memories):
            h_states = timeframe_hidden_states[i]
            memory, weights = mem_module(h_states, assessment)
            memories.append(memory)
            all_weights.append(weights)

        fused_memory = torch.cat(memories, dim=-1)
        return fused_memory, all_weights
