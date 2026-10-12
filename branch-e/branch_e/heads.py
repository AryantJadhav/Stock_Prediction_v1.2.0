"""Small classifiers on top of FinBERT features: crash (1) vs not (0).

- plain:  binary cross-entropy (the "lazy" baseline the synopsis warns about)
- combo:  Combo Loss (Taghanaki et al., 2019) = a * class-weighted cross-entropy
          + (1 - a) * Dice loss on the crash class -- gives the rare class more weight

The checkpoint kept is the epoch with the best VALIDATION average precision; the test
period is never looked at during training.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from branch_e.metrics import average_precision
from branch_e.settings import SETTINGS, Settings


class Head(nn.Module):
    def __init__(self, n_in: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # logit of "crash"
        return self.net(x).squeeze(-1)


def dice_loss(logits: torch.Tensor, y: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    return 1 - (2 * (p * y).sum() + smooth) / (p.sum() + y.sum() + smooth)


def combo_loss(logits, y, pos_weight: float, alpha: float) -> torch.Tensor:
    ce = nn.functional.binary_cross_entropy_with_logits(
        logits, y, pos_weight=torch.as_tensor(pos_weight, device=logits.device))
    return alpha * ce + (1 - alpha) * dice_loss(logits, y)


def plain_loss(logits, y, **_) -> torch.Tensor:
    return nn.functional.binary_cross_entropy_with_logits(logits, y)


LOSSES = {"plain": plain_loss, "combo": combo_loss}


@dataclass
class Trained:
    model: Head
    best_epoch: int
    best_val_ap: float
    history: list


def predict(model: nn.Module, x: np.ndarray, device, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.sigmoid(model(torch.as_tensor(x[i:i + batch], device=device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_head(kind: str, x_tr, y_tr, x_va, y_va, groups_va, seed: int, device,
               s: Settings = SETTINGS) -> Trained:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Head(x_tr.shape[1], s.hidden, s.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    pos = float(y_tr.mean())
    loss_fn = LOSSES[kind]
    xt = torch.as_tensor(x_tr, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    best, best_ap, best_epoch, history, bad = None, -1.0, -1, [], 0
    for epoch in range(1, s.epochs + 1):
        model.train()
        for idx in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // s.batch)):
            i = torch.as_tensor(idx, device=device)
            loss = loss_fn(model(xt[i]), yt[i], pos_weight=(1 - pos) / max(pos, 1e-6), alpha=s.combo_alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ap = average_precision(predict(model, x_va, device), y_va, groups_va)
        history.append(ap)
        if ap > best_ap:
            best, best_ap, best_epoch, bad = copy.deepcopy(model.state_dict()), ap, epoch, 0
        else:
            bad += 1
            if bad >= s.patience:
                break
    model.load_state_dict(best)
    return Trained(model, best_epoch, best_ap, history)
