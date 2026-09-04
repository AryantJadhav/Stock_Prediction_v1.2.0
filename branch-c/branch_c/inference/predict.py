"""Production inference pipeline for Branch C.

Loads a frozen/validated checkpoint, runs multi-timeframe prediction across
available stocks, generates an immutable Parquet predictions file and
a JSON provenance sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from branch_c.config import BranchCConfig, load_config
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.training.checkpoint import load_checkpoint, compute_file_sha256
from branch_c.training.dataset import (
    MultiTimeframeDataset,
    LazyMultiTimeframeDataset,
    collate_multi_timeframe,
)
from branch_c.cli import prepare_lazy_multi_timeframe_datasets

logger = logging.getLogger(__name__)


def run_production_inference(
    model_checkpoint_path: str | Path,
    dataset: Dataset | List[Dict[str, Any]],
    output_dir: str | Path,
    config: Optional[BranchCConfig] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 256,
    num_workers: int = 2,
) -> Tuple[Path, Path]:
    """Execute production batch inference and write Parquet + JSON metadata.

    Returns:
        (parquet_path, json_metadata_path)
    """
    ckpt_path = Path(model_checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = config or BranchCConfig()
    # Head width must match the checkpoint's horizon count, or load_state_dict
    # fails on a shape mismatch. Read it from the checkpoint itself rather than
    # assuming the config matches the weights on disk.
    _probe = torch.load(model_checkpoint_path, map_location="cpu", weights_only=False)
    _state = _probe.get("model_state_dict", _probe.get("state_dict", _probe))
    _w = _state.get("head.return_head.weight")
    if _w is not None:
        cfg.model.output_dim = int(_w.shape[0])
    model = MultiTimeframeTLSTM(cfg.model)
    model.to(device)
    load_checkpoint(ckpt_path, model, device=device)
    model.to(device)
    model.eval()

    model_checksum = compute_file_sha256(ckpt_path)

    ds = dataset if isinstance(dataset, Dataset) else MultiTimeframeDataset(dataset)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if device.type == "cuda" else 0,
        pin_memory=True if device.type == "cuda" else False,
        collate_fn=collate_multi_timeframe,
    )

    pred_returns: List[float] = []
    pred_directions: List[str] = []
    pred_sims: List[float] = []
    stock_ids: List[str] = []
    timestamps: List[str] = []

    direction_labels = {0: "DOWN", 1: "NO_TRADE", 2: "UP"}

    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating Branch C predictions"):
            batch_dev = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            outputs = model(batch_dev)

            rets = outputs["return_pred"].squeeze(-1).cpu().numpy()
            dirs = outputs["direction_logits"].argmax(dim=-1).cpu().numpy()
            sims = outputs["memory_similarity_score"].squeeze(-1).cpu().numpy()

            pred_returns.extend(rets.tolist() if isinstance(rets, np.ndarray) else [float(rets)])
            pred_directions.extend([direction_labels[int(d)] for d in (dirs if hasattr(dirs, "__iter__") else [dirs])])
            pred_sims.extend(sims.tolist() if isinstance(sims, np.ndarray) else [float(sims)])

            if "stock_id" in batch:
                stock_ids.extend(batch["stock_id"])
            if "timestamp" in batch:
                timestamps.extend(batch["timestamp"])

    pred_df = pd.DataFrame({
        "company_id": stock_ids if len(stock_ids) == len(pred_returns) else ["UNKNOWN"] * len(pred_returns),
        "prediction_timestamp": timestamps if len(timestamps) == len(pred_returns) else [None] * len(pred_returns),
        "predicted_return_5d": np.round(pred_returns, 6),
        "predicted_direction": pred_directions,
        "memory_similarity_score": np.round(pred_sims, 4),
        "model_version": cfg.experiment_name,
        "model_checksum": model_checksum,
        "feature_version": "v1.0",
    })

    parquet_file = out_path / "branch_c_predictions.parquet"
    pred_df.to_parquet(parquet_file, index=False)

    meta = {
        "model_name": "Multi-Timeframe Transductive LSTM",
        "model_version": cfg.experiment_name,
        "model_checksum": model_checksum,
        "prediction_count": len(pred_df),
        "prediction_timestamp_min": str(min(timestamps)) if timestamps else None,
        "prediction_timestamp_max": str(max(timestamps)) if timestamps else None,
        "parquet_sha256": compute_file_sha256(parquet_file),
    }

    meta_file = out_path / "branch_c_predictions.meta.json"
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Saved %d Branch C predictions to %s", len(pred_df), parquet_file)
    print(f"\nSaved {len(pred_df)} Branch C predictions to {parquet_file}")
    print(f"Metadata written to {meta_file}")
    return parquet_file, meta_file


def main():
    parser = argparse.ArgumentParser(description="Branch C Production Inference Engine")
    parser.add_argument("--checkpoint", required=True, help="Path to model.ckpt")
    parser.add_argument("--output-dir", required=True, help="Directory to save predictions")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--data-root", default=None, help="Path to data directory")
    parser.add_argument("--limit-stocks", type=int, default=None, help="Limit number of stocks")
    parser.add_argument("--feature-cache", default=None,
                        help="Prebuilt memmap feature cache directory; without it "
                             "the in-memory path needs ~22.7 GB of RAM")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_root:
        cfg.data.data_root = args.data_root

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Loaded Branch C config: {cfg.experiment_name}")
    print(f"Target checkpoint: {args.checkpoint}")
    print(f"Output directory: {args.output_dir}")

    _, _, test_ds = prepare_lazy_multi_timeframe_datasets(
        cfg, limit_stocks=args.limit_stocks,
        feature_cache=getattr(args, 'feature_cache', None))
    run_production_inference(
        model_checkpoint_path=args.checkpoint,
        dataset=test_ds,
        output_dir=args.output_dir,
        config=cfg,
        device=device,
        batch_size=cfg.training.batch_size,
    )


if __name__ == "__main__":
    main()
