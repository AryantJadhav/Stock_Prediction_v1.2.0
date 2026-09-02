"""Precompute normalized per-stock feature matrices to disk for memmap training.

WHY. cli._prepare_datasets holds every stock's featured, normalized matrix for
all 7 timeframes in RAM. Measured against the real corpus that is:

    405,800,853 rows x 12 features x 4 bytes  = 19.5 GB
    + timestamp arrays (int64)                =  3.2 GB
                                              = 22.7 GB

This machine has 17 GB. The run cannot start, let alone finish -- the dataset
docstring's "< 2GB for 527 stocks" predates the 1m timeframe, which alone is
243M rows / 11.7 GB.

Writing the same arrays to .npy once and opening them with mmap_mode="r" moves
them out of the heap and into the OS page cache, which is elastic: it uses free
RAM, evicts under pressure, and never OOMs. It also removes the feature
computation from every subsequent run.

NORMALIZATION IS FIT ON TRAIN DATES ONLY, exactly as cli.py does it -- per
stock, per timeframe. The cache stores the same values the in-memory path would
have produced, so this is a storage change and not a modelling one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from branch_c.config import TIMEFRAMES, load_config  # noqa: E402
from branch_c.data.features import (apply_normalization, compute_features,  # noqa: E402
                                    fit_normalization, get_feature_columns)
from branch_c.data.loader import get_common_companies, load_all_timeframes  # noqa: E402


def cache_key(cfg) -> str:
    """Identity of the cache: anything that changes the stored numbers.

    A cache that outlives the config that produced it is worse than no cache,
    so the key covers the feature settings and the train boundary that the
    normalization is fit on.
    """
    payload = {
        "features": {k: v for k, v in sorted(vars(cfg.features).items())},
        "train_end": str(cfg.splits.train_end),
        "timeframes": list(TIMEFRAMES),
        "version": 1,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--cache-dir", type=Path, default=Path("cache/features"))
    ap.add_argument("--limit", type=int, default=None, help="first N stocks (smoke test)")
    ap.add_argument("--force", action="store_true", help="rebuild stocks already cached")
    args = ap.parse_args()

    cfg = load_config(args.config)
    key = cache_key(cfg)
    root = args.cache_dir / key
    for tf in TIMEFRAMES:
        (root / tf).mkdir(parents=True, exist_ok=True)

    data_root = Path(cfg.data.data_root)
    stocks = get_common_companies(data_root)
    if args.limit:
        stocks = stocks[:args.limit]

    feature_cols = get_feature_columns(cfg.features)
    train_end = pd.Timestamp(cfg.splits.train_end)
    horizon = cfg.training.forecast_horizon_days

    print(f"cache key   : {key}")
    print(f"cache dir   : {root}")
    print(f"stocks      : {len(stocks)}")
    print(f"features    : {len(feature_cols)} -> {feature_cols}", flush=True)

    written, skipped, rejected = 0, 0, []
    total_bytes = 0

    for stock in tqdm(stocks, desc="caching"):
        done_marker = root / f"{stock}.done"
        if done_marker.exists() and not args.force:
            skipped += 1
            continue

        tf_data = load_all_timeframes(data_root, stock, clean=True)
        if len(tf_data) < len(TIMEFRAMES):
            rejected.append((stock, f"only {len(tf_data)}/{len(TIMEFRAMES)} timeframes"))
            continue
        if "1d" not in tf_data or len(tf_data["1d"]) < (horizon + 10):
            rejected.append((stock, "insufficient daily history"))
            continue

        try:
            for tf in TIMEFRAMES:
                df_feat = compute_features(tf_data[tf], cfg.features)

                # Train-only normalization -- identical to cli._prepare_datasets.
                mask_train = df_feat["timestamp"] <= train_end
                if mask_train.sum() > 20:
                    stats = fit_normalization(df_feat[mask_train], feature_cols)
                    df_feat = apply_normalization(df_feat, feature_cols, stats)

                ts = df_feat["timestamp"].values.astype("datetime64[ns]")
                feats = df_feat[feature_cols].values.astype(np.float32)

                np.save(root / tf / f"{stock}.ts.npy", ts)
                np.save(root / tf / f"{stock}.feat.npy", feats)
                total_bytes += ts.nbytes + feats.nbytes
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            rejected.append((stock, f"{type(exc).__name__}: {exc}"))
            continue

        done_marker.touch()
        written += 1

    manifest = {
        "cache_key": key,
        "config": str(args.config),
        "feature_columns": feature_cols,
        "timeframes": list(TIMEFRAMES),
        "train_end": str(train_end.date()),
        "stocks_cached": written + skipped,
        "stocks_rejected": len(rejected),
        "rejected": rejected,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\ncached  : {written} written, {skipped} already present")
    print(f"on disk : {total_bytes / 1e9:.1f} GB written this run")
    if rejected:
        print(f"rejected: {len(rejected)}")
        for name, why in rejected[:10]:
            print(f"    {name}: {why}")
    print(f"manifest: {root / 'manifest.json'}")


if __name__ == "__main__":
    main()
