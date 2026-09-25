"""TRNet-style two-layer GCN (Patel, Jariwala & Chattopadhyay, MoSICom 2023).

    H1 = ReLU(A_hat H0 W0 + b0)    16 units
    H2 = ReLU(A_hat H1 W1 + b1)    32 units
    logit = H2 w + c               one per node

H0 is each node's window of standardised returns. A_hat is the frozen,
normalised adjacency for the fold; it is a non-persistent buffer, so a
checkpoint holds only weights and the graph is saved once per fold alongside.
Passing the identity as A_hat turns this into the same network with every
relation removed -- the no-graph control.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


class TRNetGCN(nn.Module):
    def __init__(self, lag: int, a_hat: sp.spmatrix | np.ndarray,
                 hidden: tuple[int, int] = (16, 32)):
        super().__init__()
        dense = a_hat.toarray() if sp.issparse(a_hat) else np.asarray(a_hat)
        self.register_buffer("a_hat", torch.as_tensor(dense, dtype=torch.float32),
                             persistent=False)
        self.w0 = nn.Linear(lag, hidden[0], bias=False)
        self.b0 = nn.Parameter(torch.zeros(hidden[0]))
        self.w1 = nn.Linear(hidden[0], hidden[1], bias=False)
        self.b1 = nn.Parameter(torch.zeros(hidden[1]))
        self.head = nn.Linear(hidden[1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, nodes, lag] -> logits [batch, nodes]."""
        h = torch.relu(self.a_hat @ self.w0(x) + self.b0)
        h = torch.relu(self.a_hat @ self.w1(h) + self.b1)
        return self.head(h).squeeze(-1)
