"""Trainer class for Branch C Transductive LSTM."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    ):
        self.model = model
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Loss functions
        # Huber loss for returns (robust against fat-tailed financial returns)
        self.criterion_return = nn.SmoothL1Loss(beta=0.01)
        # Cross entropy for 3-class direction
        self.criterion_direction = nn.CrossEntropyLoss()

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

                loss_ret = self.criterion_return(pred_ret, targets)
                loss_dir = self.criterion_direction(pred_dir, dir_targets)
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

        with torch.no_grad():
            for batch in dataloader:
                batch_dev = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                targets = batch_dev["target"]
                dir_targets = batch_dev["direction_target"]

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    outputs = self.model(batch_dev)
                    pred_ret = outputs["return_pred"]
                    pred_dir = outputs["direction_logits"]

                    loss_ret = self.criterion_return(pred_ret, targets)
                    loss_dir = self.criterion_direction(pred_dir, dir_targets)
                    loss = loss_ret + 0.2 * loss_dir

                total_loss += loss.item() * targets.size(0)
                all_preds.extend(pred_ret.squeeze(-1).cpu().numpy())
                all_targets.extend(targets.squeeze(-1).cpu().numpy())

                pred_classes = pred_dir.argmax(dim=-1)
                correct_directions += (pred_classes == dir_targets).sum().item()
                total_samples += targets.size(0)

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

        dir_acc = float(correct_directions / max(1, total_samples))

        return {
            "val_loss": total_loss / max(1, total_samples),
            "val_mae": mae,
            "val_rmse": rmse,
            "val_ic": ic,
            "val_direction_acc": dir_acc,
        }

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
