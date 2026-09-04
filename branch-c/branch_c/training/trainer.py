"""Trainer class for Branch C Transductive LSTM."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from scipy.stats import spearmanr

from branch_c.config import BranchCConfig
from branch_c.training.callbacks import EarlyStopping
from branch_c.training.checkpoint import save_checkpoint

logger = logging.getLogger(__name__)


class BranchCTrainer:
    """End-to-end trainer for Branch C models."""

    def __init__(
        self,
        model: nn.Module,
        cfg: BranchCConfig,
        device: Optional[torch.device] = None,
        direction_class_weights: Optional[Sequence[float]] = None,
    ):
        self.model = model
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Loss functions
        # Huber loss for returns (robust against fat-tailed financial returns)
        self.criterion_return = nn.SmoothL1Loss(beta=0.01)
        # Cross entropy for 3-class direction, class-WEIGHTED.
        #
        # Unweighted, this head collapsed to two classes: NO_TRADE is only 9.5%
        # of the training split and sits BETWEEN the two majority classes, so
        # its feature distribution overlaps both. Plain cross-entropy therefore
        # minimises loss by never making it the argmax -- the model predicted
        # NO_TRADE zero times in 89,340 test samples despite 10,033 true cases,
        # and balanced accuracy sat below three-class chance.
        #
        # Inverse-frequency weights make a missed NO_TRADE cost proportionally
        # more than a missed UP or DOWN, which is what lets the minority class
        # win an argmax at all. Weights are computed from the TRAIN split only
        # and passed in; nothing here is fitted on validation or test.
        # Weights may be flat (one vector, single-horizon) or nested (one row
        # per horizon). _multi_horizon_loss selects the right row per horizon,
        # so they are stored rather than baked into one criterion.
        self.criterion_direction = nn.CrossEntropyLoss()
        if direction_class_weights is None:
            self.direction_class_weights = None
        else:
            rows = list(direction_class_weights)
            if rows and isinstance(rows[0], (list, tuple)):
                self.direction_class_weights = [[float(x) for x in row] for row in rows]
            else:
                self.direction_class_weights = [float(x) for x in rows]

        # Optimizer & Scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=0.5,
            patience=3,
        )

        # Callbacks
        self.early_stopping = EarlyStopping(
            patience=cfg.training.patience,
            mode="max",
        )

        # Mixed precision
        self.use_amp = cfg.training.mixed_precision and self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def _multi_horizon_loss(self, pred_ret, pred_dir, targets, dir_targets, mask):
        """Masked losses summed over horizons.

        `mask` is 1 where a horizon was actually measurable for that sample and
        0 where it was not -- a 60-minute move that would have crossed the
        session close, say. Multiplying by the mask and dividing by its sum
        means an unmeasurable horizon contributes nothing, rather than being
        trained toward zero as an unmasked loss would silently do.

        Class weights are PER HORIZON: at 3 minutes almost nothing moves more
        than 0.5% so NO_TRADE dominates, while at 1 day the classes are far more
        even. One shared weight vector would over-correct the short horizons and
        under-correct the long ones.
        """
        # Accept both contracts: (batch, 3) from a single-horizon head and
        # (batch, n_horizons, 3) from a multi-horizon one.
        if pred_dir.dim() == 2:
            pred_dir = pred_dir.unsqueeze(1)
        if pred_ret.dim() == 1:
            pred_ret = pred_ret.unsqueeze(1)
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)
        if dir_targets.dim() == 1:
            dir_targets = dir_targets.unsqueeze(1)
        if mask.dim() == 1:
            mask = mask.unsqueeze(1)

        denom = mask.sum().clamp(min=1.0)
        ret_elem = torch.nn.functional.smooth_l1_loss(
            pred_ret, targets, beta=0.01, reduction="none")
        loss_ret = (ret_elem * mask).sum() / denom

        n_h = pred_dir.shape[1]
        loss_dir = pred_dir.new_zeros(())
        for h in range(n_h):
            w = None
            if self.direction_class_weights is not None:
                w = self._weight_tensor(h, pred_dir.device)
            elem = torch.nn.functional.cross_entropy(
                pred_dir[:, h, :], dir_targets[:, h], weight=w, reduction="none")
            loss_dir = loss_dir + (elem * mask[:, h]).sum() / mask[:, h].sum().clamp(min=1.0)
        loss_dir = loss_dir / max(n_h, 1)
        return loss_ret, loss_dir

    def _weight_tensor(self, horizon_index: int, device):
        w = self.direction_class_weights
        row = w[horizon_index] if isinstance(w[0], (list, tuple)) else w
        return torch.tensor(list(row), dtype=torch.float32, device=device)

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_ret_loss = 0.0
        total_dir_loss = 0.0
        num_batches = len(dataloader)

        for batch in dataloader:
            # Move batch to device
            batch_dev = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            targets = batch_dev["target"]
            dir_targets = batch_dev["direction_target"]

            self.optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                outputs = self.model(batch_dev)
                pred_ret = outputs["return_pred"]
                pred_dir = outputs["direction_logits"]

                pred_ret = torch.nan_to_num(pred_ret, nan=0.0, posinf=0.0, neginf=0.0)
                pred_dir = torch.nan_to_num(pred_dir, nan=0.0, posinf=0.0, neginf=0.0)

                mask = batch_dev.get("target_mask")
                if mask is None:
                    mask = torch.ones_like(targets)
                loss_ret, loss_dir = self._multi_horizon_loss(
                    pred_ret, pred_dir, targets, dir_targets, mask)
                loss = loss_ret + 0.2 * loss_dir

            if self.use_amp:
                self.scaler.scale(loss).backward()
                if self.cfg.training.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.training.gradient_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.cfg.training.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.training.gradient_clip
                    )
                self.optimizer.step()

            total_loss += loss.item()
            total_ret_loss += loss_ret.item()
            total_dir_loss += loss_dir.item()

        return {
            "train_loss": total_loss / max(1, num_batches),
            "train_ret_loss": total_ret_loss / max(1, num_batches),
            "train_dir_loss": total_dir_loss / max(1, num_batches),
        }

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate on validation or test DataLoader."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        correct_directions = 0
        total_samples = 0
        horizon_correct = np.zeros(64, dtype=np.int64)
        horizon_total = np.zeros(64, dtype=np.int64)

        with torch.no_grad():
            for batch in dataloader:
                batch_dev = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                targets = batch_dev["target"]
                dir_targets = batch_dev["direction_target"]

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    outputs = self.model(batch_dev)
                    pred_ret = outputs["return_pred"]
                    pred_dir = outputs["direction_logits"]

                    mask = batch_dev.get("target_mask")
                    if mask is None:
                        mask = torch.ones_like(targets)
                    loss_ret, loss_dir = self._multi_horizon_loss(
                        pred_ret, pred_dir, targets, dir_targets, mask)
                    loss = loss_ret + 0.2 * loss_dir

                total_loss += loss.item() * targets.size(0)

                # Checkpoint selection reads val_ic, and IC only means something
                # within a single horizon -- pooling all six would mix a 3-minute
                # move with a 1-day one. The LAST horizon (1d) is the reference,
                # matching what the previous single-horizon runs measured, and
                # per-horizon metrics are reported separately below.
                m = mask.bool()
                ref = -1
                sel = m[:, ref]
                if sel.any():
                    all_preds.extend(pred_ret[sel, ref].float().cpu().numpy())
                    all_targets.extend(targets[sel, ref].float().cpu().numpy())

                pred_classes = pred_dir.argmax(dim=-1)
                correct_directions += ((pred_classes == dir_targets) & m).sum().item()
                total_samples += targets.size(0)
                hc = ((pred_classes == dir_targets) & m).sum(dim=0).cpu().numpy()
                ht = m.sum(dim=0).cpu().numpy()
                horizon_correct[:len(hc)] += hc
                horizon_total[:len(ht)] += ht

        all_preds_arr = np.nan_to_num(np.array(all_preds, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        all_targets_arr = np.nan_to_num(np.array(all_targets, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        valid_mask = ~np.isnan(all_preds_arr) & ~np.isnan(all_targets_arr) & ~np.isinf(all_preds_arr) & ~np.isinf(all_targets_arr)
        if valid_mask.sum() > 0:
            clean_preds = all_preds_arr[valid_mask]
            clean_targets = all_targets_arr[valid_mask]
            mae = float(np.mean(np.abs(clean_preds - clean_targets)))
            rmse = float(np.sqrt(np.mean((clean_preds - clean_targets) ** 2)))
        else:
            mae = 0.0
            rmse = 0.0

        # Information Coefficient (Spearman Rank Correlation)
        if len(clean_preds) > 10 and np.std(clean_preds) > 1e-8 and np.std(clean_targets) > 1e-8:
            ic, _ = spearmanr(clean_preds, clean_targets)
            ic = float(0.0 if (np.isnan(ic) or np.isinf(ic)) else ic)
        else:
            ic = 0.0

        n_h = int((horizon_total > 0).sum())
        dir_acc = float(horizon_correct[:n_h].sum() / max(1, horizon_total[:n_h].sum()))

        metrics = {
            "val_loss": total_loss / max(1, total_samples),
            "val_mae": mae,
            "val_rmse": rmse,
            "val_ic": ic,
            "val_direction_acc": dir_acc,
        }
        # Per-horizon accuracy, so a head that works at 1d but not at 3m is
        # visible rather than averaged away.
        for h in range(n_h):
            metrics[f"val_dir_acc_h{h}"] = float(
                horizon_correct[h] / max(1, horizon_total[h]))
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        artifact_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Run full training loop with early stopping and checkpointing."""
        out_dir = Path(artifact_dir or self.cfg.artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        history: List[Dict[str, Any]] = []
        best_metric = -float("inf")
        best_checkpoint_path = None
        best_checksum = None

        logger.info(
            "Starting Branch C training on %s (epochs=%d, batch_size=%d)",
            self.device,
            self.cfg.training.max_epochs,
            self.cfg.training.batch_size,
        )

        start_time = time.time()

        for epoch in range(1, self.cfg.training.max_epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            current_score = val_metrics[self.cfg.training.checkpoint_metric]
            self.scheduler.step(current_score)

            epoch_log = {
                "epoch": epoch,
                **train_metrics,
                **val_metrics,
                "lr": self.optimizer.param_groups[0]["lr"],
            }
            history.append(epoch_log)

            logger.info(
                "Epoch %02d | Loss: %.4f | Val MAE: %.4f | Val IC: %.4f | Val DirAcc: %.2f%%",
                epoch,
                train_metrics["train_loss"],
                val_metrics["val_mae"],
                val_metrics["val_ic"],
                val_metrics["val_direction_acc"] * 100,
            )

            # Checkpoint on improvement
            improved = self.early_stopping(current_score)
            if improved:
                best_metric = current_score
                ckpt_path, checksum = save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=val_metrics,
                    config_dict=self.cfg.to_dict(),
                    output_dir=out_dir,
                    filename="model.ckpt",
                )
                best_checkpoint_path = ckpt_path
                best_checksum = checksum

            if self.early_stopping.early_stop:
                logger.info("Early stopping triggered at epoch %d", epoch)
                break

        elapsed = time.time() - start_time

        return {
            "history": history,
            "best_metric": best_metric,
            "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path else None,
            "best_checksum": best_checksum,
            "elapsed_seconds": elapsed,
            "epochs_trained": len(history),
        }
