"""Training loop: BCE on masked stock nodes, Adam, checkpoint = best validation AUC."""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from torch import nn

from branch_d.config import TrainConfig
from branch_d.evaluation.metrics import auc_or_none
from branch_d.training.dataset import FoldTensors


@dataclass
class TrainResult:
    state: dict
    best_epoch: int
    best_val_auc: float | None
    history: list[dict] = field(default_factory=list)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model: nn.Module, tensors: FoldTensors, positions: np.ndarray,
            batch: int = 64) -> np.ndarray:
    """Up-probabilities, [len(positions), N]."""
    model.eval()
    out = []
    for i in range(0, len(positions), batch):
        idx = torch.as_tensor(positions[i:i + batch], device=tensors.x.device)
        out.append(torch.sigmoid(model(tensors.x[idx])).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, tensors.x.shape[1]))


def masked_targets(tensors: FoldTensors, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = torch.as_tensor(positions, device=tensors.x.device)
    return tensors.y[idx].cpu().numpy(), tensors.mask[idx].cpu().numpy()


def train_model(make_model: Callable[[], nn.Module], tensors: FoldTensors,
                train_pos: np.ndarray, val_pos: np.ndarray, cfg: TrainConfig,
                seed: int, device: torch.device) -> TrainResult:
    seed_everything(seed)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                           weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    y_val, m_val = masked_targets(tensors, val_pos)

    best = TrainResult(state=copy.deepcopy(model.state_dict()), best_epoch=0, best_val_auc=None)
    stale = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = rng.permutation(train_pos)
        losses = []
        for i in range(0, len(order), cfg.batch_dates):
            idx = torch.as_tensor(order[i:i + cfg.batch_dates], device=device)
            mask = tensors.mask[idx]
            if not mask.any():
                continue
            loss = loss_fn(model(tensors.x[idx])[mask], tensors.y[idx][mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        p_val = predict(model, tensors, val_pos)
        val_auc = auc_or_none(y_val[m_val], p_val[m_val])
        best.history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                             "val_auc": val_auc})
        if val_auc is not None and (best.best_val_auc is None or val_auc > best.best_val_auc + 1e-5):
            best.state = copy.deepcopy(model.state_dict())
            best.best_epoch, best.best_val_auc, stale = epoch, val_auc, 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    return best
