"""Relational GCN for Branch D v2: TRNet's two layers (16, 32), extended R-GCN style.

    h_i' = ReLU( W_self h_i + b + sum_r softplus(g_r) * sum_j A_r[i, j] W_r h_j )

- `W_self` is the fix for v1's failure: a stock's own signal passes straight through
  instead of being averaged away with ~90 neighbours.
- One weight matrix and one gate per relation type: the model learns how much each
  relation is worth, and the learned gates are reported as a finding.
- A_r[i, j] > 0 means j sends to i, so directed relations (heavyweight -> peers,
  macro -> stock) stay one-way.
- `relation_mask` zeroes a relation at inference, for occlusion tests.
Relations are non-persistent buffers: a checkpoint holds weights only.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn


class RelationalGCN(nn.Module):
    def __init__(self, in_dim: int, relations: dict[str, sp.spmatrix | np.ndarray] | None,
                 hidden: tuple[int, int] = (16, 32)):
        super().__init__()
        self.relation_names = tuple(relations or {})
        mats = [m.toarray() if sp.issparse(m) else np.asarray(m) for m in (relations or {}).values()]
        adj = torch.as_tensor(np.stack(mats), dtype=torch.float32) if mats else torch.zeros(0, 1, 1)
        self.register_buffer("adj", adj, persistent=False)
        self.register_buffer("relation_mask", torch.ones(len(mats)), persistent=False)

        dims = (in_dim, *hidden)
        r = len(mats)
        self.self_lin = nn.ModuleList(nn.Linear(dims[k], dims[k + 1]) for k in range(len(hidden)))
        self.rel_w = nn.ParameterList(nn.Parameter(torch.empty(r, dims[k], dims[k + 1]))
                                      for k in range(len(hidden)))
        self.gate = nn.ParameterList(nn.Parameter(torch.zeros(r)) for _ in hidden)
        for w in self.rel_w:
            for i in range(r):
                nn.init.xavier_uniform_(w[i])
        self.head = nn.Linear(hidden[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, nodes, features] -> logits [batch, nodes]."""
        h = x
        for k, lin in enumerate(self.self_lin):
            out = lin(h)
            if self.adj.shape[0]:
                g = F.softplus(self.gate[k]) * self.relation_mask
                msg = torch.einsum("bnf,rfo->rbno", h, self.rel_w[k])
                agg = torch.einsum("rnm,rbmo->rbno", self.adj, msg)
                out = out + torch.einsum("r,rbno->bno", g, agg)
            h = torch.relu(out)
        return self.head(h).squeeze(-1)

    def relation_gates(self) -> dict[str, list[float]]:
        """softplus(gate) per relation, one value per layer."""
        return {name: [float(F.softplus(g[i])) for g in self.gate]
                for i, name in enumerate(self.relation_names)}
