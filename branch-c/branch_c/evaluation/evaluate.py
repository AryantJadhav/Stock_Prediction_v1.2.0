"""Evaluation runner for Branch C."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from branch_c.evaluation.metrics import calculate_financial_metrics


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate a trained model against test DataLoader and save artifacts."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    all_preds: list[float] = []
    all_actuals: list[float] = []
    all_similarity_scores: list[float] = []
    all_timestamps: list[str] = []

    with torch.no_grad():
        for batch in test_loader:
            batch_dev = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            targets = batch_dev["target"]

            outputs = model(batch_dev)
            # Multi-horizon models emit (batch, n_horizons). This legacy
            # evaluator is single-horizon by construction, so it scores the
            # REFERENCE horizon (the last one, 1d) rather than pooling six
            # different quantities into one correlation. Per-horizon numbers
            # come from the cross-sectional evaluator, not here.
            rp = outputs["return_pred"]
            if rp.dim() > 1 and rp.shape[-1] > 1:
                rp = rp[..., -1]
            preds = rp.reshape(-1).cpu().numpy()
            sims = outputs["memory_similarity_score"].squeeze(-1).cpu().numpy()

            all_preds.extend(preds)
            tg = targets
            if tg.dim() > 1 and tg.shape[-1] > 1:
                tg = tg[..., -1]          # same reference horizon as preds
            all_actuals.extend(tg.reshape(-1).cpu().numpy())
            all_similarity_scores.extend(sims)

            if "timestamp" in batch:
                all_timestamps.extend(batch["timestamp"])

    metrics = calculate_financial_metrics(
        all_preds,
        all_actuals,
        timestamps=all_timestamps if len(all_timestamps) == len(all_preds) else None,
    )
    metrics["mean_memory_similarity"] = float(np.mean(all_similarity_scores)) if all_similarity_scores else 0.0

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        metrics_file = out_path / "test_metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)

        # Markdown report
        report_md = f"""# Branch C — Test Set Evaluation Report

- **Date Evaluated:** {np.datetime64('now')}
- **Sample Count:** {metrics.get('sample_count', 0)}
- **MAE:** {metrics.get('mae', 0.0):.6f}
- **RMSE:** {metrics.get('rmse', 0.0):.6f}
- **Directional Accuracy:** {metrics.get('directional_accuracy_pct', 0.0):.2f}%
- **Rank IC:** {metrics.get('rank_ic', 0.0):.4f}
- **IC IR:** {metrics.get('ic_ir', 0.0):.4f}
- **IC t-stat:** {metrics.get('ic_t_stat', 0.0):.2f}
- **Positive IC Days:** {metrics.get('pct_positive_ic_days', 0.0):.1f}%
- **Top-Bottom Quintile Spread:** {metrics.get('top_bottom_quintile_spread', 0.0):.4f}
- **Mean Memory Similarity Score:** {metrics.get('mean_memory_similarity', 0.0):.4f}
"""
        with open(out_path / "evaluation_report.md", "w") as f:
            f.write(report_md)

    return metrics
