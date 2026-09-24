"""Training on bars: BCE on scored stock-bars, checkpoint = best validation cross-sectional AUC."""
from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import torch
from torch import nn

from branch_d.evaluation.metrics import xs_auc_per_bar
from branch_d.training.bar_dataset import BarTensors, make_batch
from branch_d.training.trainer import TrainResult, seed_everything


@torch.no_grad()
def predict_bars(model: nn.Module, t: BarTensors, positions: np.ndarray,
                 batch: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(probabilities, labels, scored) as [P, N] arrays."""
    model.eval()
    dev = t.ret.device
    ps, ys, ms = [], [], []
    for i in range(0, len(positions), batch):
        pos = torch.as_tensor(positions[i:i + batch], device=dev)
        x, y, m = make_batch(t, pos)
        ps.append(torch.sigmoid(model(x)).cpu().numpy())
        ys.append(y.cpu().numpy())
        ms.append(m.cpu().numpy())
    if not ps:
        n = t.ret.shape[1]
        return np.empty((0, n)), np.empty((0, n)), np.empty((0, n), bool)
    return np.concatenate(ps), np.concatenate(ys), np.concatenate(ms)


def mean_xs_auc(p: np.ndarray, y: np.ndarray, m: np.ndarray, min_stocks: int = 20) -> float | None:
    if len(p) == 0:
        return None
    a = xs_auc_per_bar(torch.from_numpy(p), torch.from_numpy(y), torch.from_numpy(m), min_stocks).numpy()
    return float(np.nanmean(a)) if np.isfinite(a).any() else None


def train_bar_model(make_model: Callable[[], nn.Module], t: BarTensors, train_pos: np.ndarray,
                    val_pos: np.ndarray, *, seed: int, device: torch.device, lr: float = 1e-3,
                    weight_decay: float = 0.0, batch_bars: int = 64, max_epochs: int = 30,
                    patience: int = 5, max_bars_per_epoch: int = 20_000,
                    min_stocks: int = 20) -> TrainResult:
    seed_everything(seed)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    best = TrainResult(state=copy.deepcopy(model.state_dict()), best_epoch=0, best_val_auc=None)
    stale = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        take = min(max_bars_per_epoch, len(train_pos))
        order = rng.choice(train_pos, size=take, replace=False)
        losses = []
        for i in range(0, len(order), batch_bars):
            x, y, m = make_batch(t, torch.as_tensor(order[i:i + batch_bars], device=device))
            if not m.any():
                continue
            loss = loss_fn(model(x)[m], y[m])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = mean_xs_auc(*predict_bars(model, t, val_pos), min_stocks=min_stocks)
        best.history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else None,
                             "val_xs_auc": val})
        if val is not None and (best.best_val_auc is None or val > best.best_val_auc + 1e-5):
            best.state = copy.deepcopy(model.state_dict())
            best.best_epoch, best.best_val_auc, stale = epoch, val, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best
