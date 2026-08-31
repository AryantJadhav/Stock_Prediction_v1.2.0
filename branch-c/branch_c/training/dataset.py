"""High-Performance PyTorch Dataset & DataLoader for Multi-Timeframe Samples.

Supports:
  1. LazyMultiTimeframeDataset: On-the-fly zero-copy tensor slicing from in-memory
     per-stock feature matrices (< 2GB RAM for 527 stocks, instant indexing).
  2. MultiTimeframeDataset: In-memory dictionary list (for unit tests / small samples).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import bisect
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from branch_c.config import TIMEFRAMES, SequenceConfig


class LazyMultiTimeframeDataset(Dataset):
    """Memory-efficient, zero-copy PyTorch Dataset for large multi-timeframe corpora.

    Stores continuous per-stock feature arrays in memory (~1.5GB total for 527 stocks),
    and slices lookback sequences on-the-fly inside __getitem__.
    """

    def __init__(
        self,
        stock_data: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]],
        sample_indices: List[Tuple[str, np.datetime64, float, int]],
        seq_cfg: SequenceConfig,
    ):
        """
        Args:
            stock_data: {stock: {tf: (timestamps_array, feature_matrix)}}
            sample_indices: List of (stock_id, prediction_timestamp, target, direction_target)
            seq_cfg: Sequence length configuration per timeframe
        """
        self.stock_data = stock_data
        self.sample_indices = sample_indices
        self.seq_lens = seq_cfg.as_dict()

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        stock, pred_ts, target_val, dir_class = self.sample_indices[idx]
        stock_tfs = self.stock_data[stock]

        item: Dict[str, torch.Tensor] = {}
        assessment_parts: List[np.ndarray] = []

        for tf in TIMEFRAMES:
            target_seq_len = self.seq_lens[tf]
            tf_ts_arr, tf_feats = stock_tfs[tf]

            # Binary search for the latest bar at or before pred_ts
            # bisect_right returns insertion point
            end_pos = bisect.bisect_right(tf_ts_arr, pred_ts)

            if end_pos <= 0:
                # No data available before timestamp, return zeros
                feat_matrix = np.zeros((target_seq_len, tf_feats.shape[1]), dtype=np.float32)
            else:
                start_pos = max(0, end_pos - target_seq_len)
                slice_data = tf_feats[start_pos:end_pos]

                if len(slice_data) < target_seq_len:
                    pad_len = target_seq_len - len(slice_data)
                    padding = np.zeros((pad_len, tf_feats.shape[1]), dtype=np.float32)
                    feat_matrix = np.concatenate([padding, slice_data], axis=0)
                else:
                    feat_matrix = slice_data

            feat_matrix = np.nan_to_num(feat_matrix, nan=0.0, posinf=0.0, neginf=0.0)
            item[f"x_{tf}"] = torch.from_numpy(feat_matrix).float()
            assessment_parts.append(feat_matrix[-1])

        item["assessment_features"] = torch.from_numpy(
            np.nan_to_num(np.concatenate(assessment_parts), nan=0.0, posinf=0.0, neginf=0.0)
        ).float()

        clean_target = 0.0 if (np.isnan(target_val) or np.isinf(target_val)) else float(np.clip(target_val, -0.9, 2.0))
        item["target"] = torch.tensor([clean_target], dtype=torch.float32)
        item["direction_target"] = torch.tensor(dir_class, dtype=torch.long)
        item["timestamp"] = str(pred_ts)
        item["stock_id"] = str(stock)

        return item


class MultiTimeframeDataset(Dataset):
    """In-memory dictionary list dataset (used for unit tests and small sample testing)."""

    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]

        item: Dict[str, Any] = {}
        for tf in TIMEFRAMES:
            key = f"x_{tf}"
            x_arr = sample[key]
            item[key] = torch.from_numpy(x_arr).float()

        item["assessment_features"] = torch.from_numpy(
            sample["assessment_features"]
        ).float()

        target_val = float(sample["target"])
        item["target"] = torch.tensor([target_val], dtype=torch.float32)

        # Direction class: 0: Down (< -0.5%), 1: Neutral (-0.5% to +0.5%), 2: Up (> +0.5%)
        threshold = 0.005
        if target_val > threshold:
            direction_class = 2
        elif target_val < -threshold:
            direction_class = 0
        else:
            direction_class = 1
        item["direction_target"] = torch.tensor(direction_class, dtype=torch.long)

        if "timestamp" in sample:
            item["timestamp"] = str(sample["timestamp"])
        if "company_id" in sample:
            item["stock_id"] = str(sample["company_id"])

        return item


def collate_multi_timeframe(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for multi-timeframe batching."""
    keys = batch[0].keys()
    collated: Dict[str, Any] = {}

    for key in keys:
        val0 = batch[0][key]
        if isinstance(val0, torch.Tensor):
            collated[key] = torch.stack([b[key] for b in batch], dim=0)
        else:
            collated[key] = [b[key] for b in batch]

    return collated


def create_dataloaders(
    train_samples: Dataset | List[dict],
    val_samples: Dataset | List[dict],
    test_samples: Optional[Dataset | List[dict]] = None,
    batch_size: int = 256,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Create PyTorch DataLoaders for train, val, and test splits."""
    train_ds = train_samples if isinstance(train_samples, Dataset) else MultiTimeframeDataset(train_samples)
    val_ds = val_samples if isinstance(val_samples, Dataset) else MultiTimeframeDataset(val_samples)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_multi_timeframe,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_multi_timeframe,
    )

    test_loader = None
    if test_samples is not None:
        test_ds = test_samples if isinstance(test_samples, Dataset) else MultiTimeframeDataset(test_samples)
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_multi_timeframe,
        )

    return train_loader, val_loader, test_loader
