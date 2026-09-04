"""High-Performance PyTorch Dataset & DataLoader for Multi-Timeframe Samples.

Supports:
  1. LazyMultiTimeframeDataset: On-the-fly zero-copy tensor slicing from in-memory
     per-stock feature matrices (< 2GB RAM for 527 stocks, instant indexing).
  2. MultiTimeframeDataset: In-memory dictionary list (for unit tests / small samples).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import bisect
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from branch_c.config import TIMEFRAMES, SequenceConfig


def _raise_fd_limit(headroom: int = 4096) -> None:
    """Raise the open-file soft limit to cover one memmap pair per timeframe.

    The cache holds 2 arrays x 7 timeframes per stock, so a 528-stock corpus
    needs ~7,400 descriptors -- well past the usual 1024 soft limit, and the
    failure (OSError 24) lands mid-epoch inside a DataLoader worker rather than
    at startup. Raising it here means callers cannot forget to; the soft limit
    moves up to the hard limit without privileges, and workers inherit it.

    No-op on Windows, which has no RLIMIT_NOFILE.
    """
    try:
        import resource
    except ImportError:  # Windows
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = min(hard, max(soft, 65536 + headroom))
    if want > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ValueError, OSError):
            pass  # best effort: a low limit surfaces as OSError 24 with context


# Bar durations in nanoseconds. A bar is only usable once start + span has
# elapsed, because its timestamp marks the START of the period it covers.
# "1d" spans the whole session, so the current day's daily bar is never
# admissible at an intraday moment.
TIMEFRAME_SPAN_NS = {
    "1m": np.timedelta64(1, "m").astype("timedelta64[ns]"),
    "3m": np.timedelta64(3, "m").astype("timedelta64[ns]"),
    "5m": np.timedelta64(5, "m").astype("timedelta64[ns]"),
    "15m": np.timedelta64(15, "m").astype("timedelta64[ns]"),
    "45m": np.timedelta64(45, "m").astype("timedelta64[ns]"),
    "1h": np.timedelta64(60, "m").astype("timedelta64[ns]"),
    "1d": np.timedelta64(1, "D").astype("timedelta64[ns]"),
}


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
        _raise_fd_limit()
        self.stock_data = stock_data
        self.sample_indices = sample_indices
        self.seq_lens = seq_cfg.as_dict()
        # Opened memmaps are per-process state, never pickled. See __getstate__.
        self._opened: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    def _arrays(self, stock: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Return {tf: (timestamps, features)}, opening memmaps on first use.

        Entries may be either arrays (in-memory path) or (ts_path, feat_path)
        string pairs (cache path). Paths are opened lazily and per process:
        Windows spawns DataLoader workers, so the dataset is pickled to each
        one, and pickling open memmaps pushes the whole 22 GB corpus through a
        pipe -- which fails with OSError 22. Holding paths keeps the pickle
        tiny and lets every worker map the files itself.
        """
        cached = self._opened.get(stock)
        if cached is not None:
            return cached
        entry = self.stock_data[stock]
        first = next(iter(entry.values()))
        if isinstance(first[0], (str, Path)):
            entry = {tf: (np.load(ts, mmap_mode="r"), np.load(ft, mmap_mode="r"))
                     for tf, (ts, ft) in entry.items()}
        self._opened[stock] = entry
        return entry

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_opened"] = {}  # handles do not survive the pipe; reopen per worker
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        stock, pred_ts, target_val, dir_class = self.sample_indices[idx]
        stock_tfs = self._arrays(stock)

        item: Dict[str, torch.Tensor] = {}
        assessment_parts: List[np.ndarray] = []

        for tf in TIMEFRAMES:
            target_seq_len = self.seq_lens[tf]
            tf_ts_arr, tf_feats = stock_tfs[tf]

            # A bar's timestamp is its START (resampled with label="left"), so
            # a bar stamped 10:00 on the 1h series contains data through 11:00.
            # Selecting bars stamped <= pred_ts therefore hands the model data
            # from AFTER the prediction moment -- and for the 1d series that is
            # the entire current session including its close.
            #
            # With daily anchors this was harmless: knowing today's close to
            # predict five days out is information you genuinely have. With
            # INTRADAY anchors it is lookahead, and it showed up as a per-date
            # IC of 0.67 with 100% positive dates -- the model reading the
            # answer rather than forecasting it.
            #
            # So a bar is admissible only once it has CLOSED: start + period
            # must be <= pred_ts.
            cutoff = pred_ts - TIMEFRAME_SPAN_NS.get(tf, 0)
            end_pos = bisect.bisect_right(tf_ts_arr, cutoff)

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

        # Targets are now a VECTOR -- one forward return per horizon -- with a
        # mask marking horizons that could not be measured (e.g. a 60-minute
        # move that would have crossed the session close). The mask is what
        # stops an unmeasurable horizon being trained on as if it were zero.
        target_arr = np.atleast_1d(np.asarray(target_val, dtype=np.float32))
        dir_arr = np.atleast_1d(np.asarray(dir_class)).astype(np.int64)
        valid = np.isfinite(target_arr) & (dir_arr >= 0)
        clean = np.where(valid, np.clip(np.nan_to_num(target_arr), -0.9, 2.0), 0.0)
        item["target"] = torch.from_numpy(clean.astype(np.float32))
        item["direction_target"] = torch.from_numpy(np.where(valid, dir_arr, 0))
        item["target_mask"] = torch.from_numpy(valid.astype(np.float32))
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
