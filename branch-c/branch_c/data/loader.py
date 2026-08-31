"""Multi-timeframe Parquet data loader.

Discovers and loads per-timeframe Parquet files from a configurable
data root.  Expected directory layout:

    data_root/
        1m/
            <company_id>.parquet   (or <symbol>.parquet)
        3m/
            ...
        1d/
            ...
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from branch_c.config import TIMEFRAMES, DataConfig, BranchCConfig
from branch_c.data.validation import clean_ohlcv

logger = logging.getLogger(__name__)

# Column mappings for different source schemas
_COLUMN_ALIASES = {
    "record_date": "timestamp", "date": "timestamp",
    "open_price": "open", "high_price": "high",
    "low_price": "low", "close_price": "close",
}


def discover_timeframes(data_root: str | Path) -> Dict[str, Path]:
    """Find which timeframe subdirectories exist under data_root."""
    root = Path(data_root)
    found = {}
    for tf in TIMEFRAMES:
        tf_dir = root / tf
        if tf_dir.is_dir():
            found[tf] = tf_dir
    return found


def list_companies(tf_dir: Path) -> List[str]:
    """List available company files in a timeframe directory."""
    return sorted([f.stem for f in tf_dir.glob("*.parquet")])


def load_timeframe(tf_dir: Path, company: str,
                   timeframe: str) -> Optional[pd.DataFrame]:
    """Load and normalise a single company's data for one timeframe.

    Returns DataFrame with columns: timestamp, open, high, low, close,
    volume, company_id.  Returns None if file not found.
    """
    path = tf_dir / f"{company}.parquet"
    if not path.exists():
        return None

    df = pd.read_parquet(path)

    # Normalise column names
    df.columns = [c.lower().strip() for c in df.columns]
    df = df.rename(columns=_COLUMN_ALIASES)

    # Ensure required columns exist
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        logger.warning("Missing columns %s in %s", missing, path)
        return None

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype(int)

    if "company_id" not in df.columns:
        df["company_id"] = company

    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_all_timeframes(
    data_root: str | Path,
    company: str,
    clean: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Load all available timeframes for a single company.

    Returns dict: {timeframe_name: DataFrame}
    """
    tf_dirs = discover_timeframes(data_root)
    result = {}
    for tf, tf_dir in tf_dirs.items():
        df = load_timeframe(tf_dir, company, tf)
        if df is not None:
            if clean:
                df = clean_ohlcv(df, timeframe=tf)
            result[tf] = df
    return result


def get_common_companies(data_root: str | Path) -> List[str]:
    """Find companies that have data in ALL available timeframes."""
    tf_dirs = discover_timeframes(data_root)
    if not tf_dirs:
        return []

    company_sets = [set(list_companies(d)) for d in tf_dirs.values()]
    common = company_sets[0]
    for s in company_sets[1:]:
        common &= s
    return sorted(common)
