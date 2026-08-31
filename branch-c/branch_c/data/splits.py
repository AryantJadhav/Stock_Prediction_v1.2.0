"""Chronological train / validation / test splitting with embargo."""
from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from branch_c.config import SplitConfig


def split_by_date(
    timestamps: List[pd.Timestamp],
    cfg: SplitConfig,
) -> Dict[str, List[int]]:
    """Assign each index to train/val/test/embargo based on its timestamp.

    Returns dict with keys 'train', 'val', 'test', each mapping to a
    list of integer indices into ``timestamps``.
    Embargo indices are excluded from all splits.
    """
    train_end = pd.Timestamp(cfg.train_end)
    val_start = pd.Timestamp(cfg.val_start)
    val_end = pd.Timestamp(cfg.val_end)
    test_start = pd.Timestamp(cfg.test_start)

    indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    for i, ts in enumerate(timestamps):
        ts = pd.Timestamp(ts)
        if ts <= train_end:
            indices["train"].append(i)
        elif ts >= val_start and ts <= val_end:
            indices["val"].append(i)
        elif ts >= test_start:
            indices["test"].append(i)
        # else: embargo period — excluded

    return indices


def validate_split(indices: Dict[str, List[int]],
                   timestamps: List[pd.Timestamp]) -> Dict[str, str]:
    """Validate chronological ordering and no overlap between splits."""
    report: Dict[str, str] = {}

    for split_name, idxs in indices.items():
        if not idxs:
            report[f"{split_name}_empty"] = "WARNING: split is empty"
            continue
        split_ts = [pd.Timestamp(timestamps[i]) for i in idxs]
        report[f"{split_name}_count"] = str(len(idxs))
        report[f"{split_name}_start"] = str(min(split_ts))
        report[f"{split_name}_end"] = str(max(split_ts))

    # Check no overlap
    if indices["train"] and indices["val"]:
        train_max = max(pd.Timestamp(timestamps[i]) for i in indices["train"])
        val_min = min(pd.Timestamp(timestamps[i]) for i in indices["val"])
        gap = (val_min - train_max).days
        report["train_val_gap_days"] = str(gap)
        if gap < 1:
            report["LEAKAGE_train_val"] = "CRITICAL: train/val overlap detected"

    if indices["val"] and indices["test"]:
        val_max = max(pd.Timestamp(timestamps[i]) for i in indices["val"])
        test_min = min(pd.Timestamp(timestamps[i]) for i in indices["test"])
        gap = (test_min - val_max).days
        report["val_test_gap_days"] = str(gap)
        if gap < 1:
            report["LEAKAGE_val_test"] = "CRITICAL: val/test overlap detected"

    return report
