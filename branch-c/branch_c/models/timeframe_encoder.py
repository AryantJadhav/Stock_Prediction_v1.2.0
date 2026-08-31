"""Per-timeframe LSTM encoder.

Each of the 7 locked timeframes gets its own encoder instance so that
it can learn temporal dynamics at its native resolution.  The encoders
share the same architecture class but have independent weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TimeframeEncoder(nn.Module):
    """LSTM encoder for a single timeframe's bar sequence.

    Input:  (batch, seq_len, input_dim)
    Output: hidden_states (batch, seq_len, hidden_dim)
            last_hidden   (batch, hidden_dim)
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2,
                 dropout: float = 0.2, bidirectional: bool = False):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.directions = 2 if bidirectional else 1

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )

        self.output_dim = hidden_dim * self.directions

        # Project bidirectional output to hidden_dim if needed
        if bidirectional:
            self.out_proj = nn.Linear(self.output_dim, hidden_dim)
        else:
            self.out_proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            hidden_states: (batch, seq_len, hidden_dim) — all timestep states
            last_hidden:   (batch, hidden_dim) — final hidden state
        """
        # Project input
        x = self.input_proj(x)

        # LSTM forward
        outputs, (h_n, c_n) = self.lstm(x)

        # Project outputs
        hidden_states = self.out_proj(outputs)

        # Last hidden state from top layer
        if self.directions == 2:
            last_hidden = torch.cat([h_n[-2], h_n[-1]], dim=-1)
            last_hidden = self.out_proj(last_hidden)
        else:
            last_hidden = h_n[-1]

        return hidden_states, last_hidden
