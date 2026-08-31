"""Ablation studies for Branch C."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from branch_c.config import TIMEFRAMES, BranchCConfig
from branch_c.evaluation.metrics import calculate_financial_metrics


def run_timeframe_ablation(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Perform zero-out ablation on each timeframe to isolate its marginal contribution.

    Configurations evaluated:
      - All 7 timeframes (baseline)
      - Drop 1m
      - Drop 3m
      - Drop 5m
      - Drop 15m
      - Drop 45m
      - Drop 1h
      - Drop 1d
    """
    model.eval()
    results: Dict[str, Dict[str, float]] = {}

    configs = ["all_7_timeframes"] + [f"drop_{tf}" for tf in TIMEFRAMES]

    for cfg_name in configs:
        all_preds = []
        all_actuals = []

        with torch.no_grad():
            for batch in test_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                targets = batch_dev["target"]

                # If dropping a timeframe, zero out its input tensor
                if cfg_name.startswith("drop_"):
                    dropped_tf = cfg_name.replace("drop_", "")
                    batch_dev[f"x_{dropped_tf}"] = torch.zeros_like(batch_dev[f"x_{dropped_tf}"])

                outputs = model(batch_dev)
                all_preds.extend(outputs["return_pred"].squeeze(-1).cpu().numpy())
                all_actuals.extend(targets.squeeze(-1).cpu().numpy())

        results[cfg_name] = calculate_financial_metrics(all_preds, all_actuals)

    return results


def run_model_ablation(
    models: Dict[str, nn.Module],
    test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Compare performance across all models (Naive, Single-TF LSTM, MT-LSTM, TLSTM)."""
    results: Dict[str, Dict[str, float]] = {}

    for model_name, model in models.items():
        model.eval()
        all_preds = []
        all_actuals = []

        with torch.no_grad():
            for batch in test_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                targets = batch_dev["target"]

                outputs = model(batch_dev)
                all_preds.extend(outputs["return_pred"].squeeze(-1).cpu().numpy())
                all_actuals.extend(targets.squeeze(-1).cpu().numpy())

        results[model_name] = calculate_financial_metrics(all_preds, all_actuals)

    return results
