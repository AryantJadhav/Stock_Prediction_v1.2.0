"""Turn a panel into the tensors one fold trains and evaluates on."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

from branch_d.data.features import Panel, direction_labels, fit_scale, log_returns, standardise


@dataclass
class FoldTensors:
    x: torch.Tensor          # [D, N, lag]; x[t] is the window ending at t, zero if incomplete
    y: torch.Tensor          # [D, N]; 1 up / 0 down next session
    mask: torch.Tensor       # [D, N]; stock node, complete window, and a label
    scale: np.ndarray        # [N]; training-period return volatility per node


def build_tensors(panel: Panel, lag: int, clip: float, train_positions: np.ndarray,
                  device: torch.device | str = "cpu") -> FoldTensors:
    returns = log_returns(panel.close)
    scale = fit_scale(returns, train_positions)
    z = standardise(returns, scale, clip)
    finite = np.isfinite(z)
    windows = sliding_window_view(np.where(finite, z, 0.0).astype(np.float32), lag, axis=0)
    complete = sliding_window_view(finite, lag, axis=0).all(axis=-1)

    n_dates, n_nodes = z.shape
    x = np.zeros((n_dates, n_nodes, lag), dtype=np.float32)
    x[lag - 1:] = windows * complete[..., None]
    valid = np.zeros((n_dates, n_nodes), dtype=bool)
    valid[lag - 1:] = complete

    y = direction_labels(panel.close)
    mask = valid & np.isfinite(y) & ~panel.is_macro[None, :]
    return FoldTensors(x=torch.from_numpy(x).to(device),
                       y=torch.from_numpy(np.nan_to_num(y).astype(np.float32)).to(device),
                       mask=torch.from_numpy(mask).to(device), scale=scale)
