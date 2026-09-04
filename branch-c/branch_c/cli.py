"""Unified Command Line Interface for Branch C."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from branch_c.config import BranchCConfig, load_config, TIMEFRAMES
from branch_c.data.loader import discover_timeframes, load_all_timeframes, get_common_companies
from branch_c.data.validation import validate_ohlcv
from branch_c.data.features import compute_features, get_feature_columns, fit_normalization, apply_normalization
from branch_c.data.splits import split_by_date, validate_split
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.models.prediction_head import PredictionHead
from branch_c.baselines.naive import NaiveBaseline
from branch_c.baselines.lstm import SingleTimeframeLSTM
from branch_c.baselines.mt_lstm import MultiTimeframeLSTM
from branch_c.training.trainer import BranchCTrainer
from branch_c.training.dataset import LazyMultiTimeframeDataset, create_dataloaders
from branch_c.training.checkpoint import load_checkpoint
from branch_c.evaluation.evaluate import evaluate_model
from branch_c.evaluation.ablation import run_timeframe_ablation, run_model_ablation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("branch_c")


# Anchor times: minutes after the 09:15 NSE open at which a prediction is made.
# Four per session, the last at 14:30 so a 60-minute horizon still closes inside
# the session. Every 5m bar would give ~33M training samples; four gives ~2.3M.
ANCHOR_MINUTES = (45, 120, 195, 315)   # 10:00, 11:15, 12:30, 14:30


def _anchor_positions(minute_ts, anchor_minutes):
    """Yield (timestamp, index) for each anchor that exists in the minute data.

    Anchors are matched to the LAST bar at or before the target time, so a
    missing tick shifts the anchor slightly earlier rather than dropping the
    sample. Anchors are resolved per session; nothing is carried across days.
    """
    days = minute_ts.astype("datetime64[D]")
    boundaries = np.searchsorted(days, np.unique(days))
    for d_i, start in enumerate(boundaries):
        end = boundaries[d_i + 1] if d_i + 1 < len(boundaries) else len(minute_ts)
        if end - start < 30:
            continue
        session_open = minute_ts[start]
        for offset in anchor_minutes:
            want = session_open + np.timedelta64(offset, "m")
            pos = np.searchsorted(minute_ts[start:end], want, side="right") - 1
            if pos < 0:
                continue
            yield minute_ts[start + pos], start + pos


def _forward_close_same_session(minute_ts, minute_px, pos, minutes):
    """Close `minutes` ahead, or None if that crosses the session boundary.

    Returning None rather than the nearest available bar is the point: a
    3-minute return measured across an overnight gap is not a 3-minute return,
    and silently substituting one would corrupt the shortest horizons most.
    """
    target = minute_ts[pos] + np.timedelta64(minutes, "m")
    if target.astype("datetime64[D]") != minute_ts[pos].astype("datetime64[D]"):
        return None
    j = np.searchsorted(minute_ts, target, side="left")
    if j >= len(minute_ts):
        return None
    if minute_ts[j].astype("datetime64[D]") != minute_ts[pos].astype("datetime64[D]"):
        return None
    # Tolerate a small gap; beyond that the bar is not the one we asked for.
    if (minute_ts[j] - target) > np.timedelta64(5, "m"):
        return None
    return float(minute_px[j])


def _forward_day_close(day_ts, day_close, ts_np, days_ahead):
    """Close `days_ahead` TRADING days after the anchor's day, or None.

    Counted in trading days from the daily series rather than calendar days, so
    weekends and holidays do not silently shorten or lengthen the horizon.
    """
    j = np.searchsorted(day_ts, ts_np.astype("datetime64[D]").astype("datetime64[ns]"),
                        side="right")
    j = j + int(days_ahead) - 1
    return float(day_close[j]) if 0 <= j < len(day_close) else None


def prepare_lazy_multi_timeframe_datasets(
    cfg: BranchCConfig,
    limit_stocks: int | None = None,
    feature_cache: str | None = None,
) -> Tuple[LazyMultiTimeframeDataset, LazyMultiTimeframeDataset, LazyMultiTimeframeDataset]:
    """Memory-efficient dataset builder with zero-copy on-the-fly lookback slicing."""
    data_root = Path(cfg.data.data_root)
    stocks = get_common_companies(data_root)
    if not stocks:
        raise FileNotFoundError(
            f"No common stocks found in {data_root}. Check timeframe subdirectories (1m, 3m, 5m, 15m, 45m, 1h, 1d)."
        )

    if limit_stocks:
        stocks = stocks[:limit_stocks]

    logger.info("Loading and indexing %d stocks from %s...", len(stocks), data_root)
    feature_cols = get_feature_columns(cfg.features)
    horizon_days = cfg.training.forecast_horizon_days
    required_tfs = cfg.model.num_timeframes if hasattr(cfg.model, "num_timeframes") else 7

    horizons = list(getattr(cfg.training, "horizons", None)
                    or [(f"{cfg.training.forecast_horizon_days}d", 0)])
    n_horizons = len(horizons)
    daily_days = int(getattr(cfg.training, "daily_horizon_days", 1) or 1)
    train_end = pd.Timestamp(cfg.splits.train_end)
    val_start = pd.Timestamp(cfg.splits.val_start)
    val_end = pd.Timestamp(cfg.splits.val_end)
    test_start = pd.Timestamp(cfg.splits.test_start)

    stock_data: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    train_indices: List[Tuple[str, np.datetime64, float, int]] = []
    val_indices: List[Tuple[str, np.datetime64, float, int]] = []
    test_indices: List[Tuple[str, np.datetime64, float, int]] = []

    # Feature cache: the in-memory path needs 22.7 GB for the full corpus
    # (405.8M rows x 12 float32 + int64 timestamps), which does not fit in
    # 17 GB. Memmapped .npy moves those arrays into the OS page cache, which
    # is elastic and evicts under pressure instead of raising MemoryError.
    # Values are byte-identical to the computed path -- storage change only.
    cache_root = None
    if feature_cache:
        from data_pipeline.build_feature_cache import cache_key
        cache_root = Path(feature_cache) / cache_key(cfg)
        if not (cache_root / 'manifest.json').exists():
            raise FileNotFoundError(
                f'No feature cache at {cache_root}. Build it first with '
                f'data_pipeline/build_feature_cache.py, or omit --feature-cache.')
        logger.info('Using memmapped feature cache: %s', cache_root)

    for stock in tqdm(stocks, desc="Indexing multi-timeframe stocks"):
        if cache_root is not None:
            if not (cache_root / f'{stock}.done').exists():
                continue
            # Store PATHS, not opened memmaps: the dataset is pickled to each
            # DataLoader worker on Windows, and open memmaps do not survive that.
            # LazyMultiTimeframeDataset opens them per process on first use.
            stock_data[stock] = {
                tf: (str(cache_root / tf / f'{stock}.ts.npy'),
                     str(cache_root / tf / f'{stock}.feat.npy'))
                for tf in TIMEFRAMES
            }
            # Targets need RAW closes; the cache holds normalized features, so
            # the daily bars are read from source rather than reconstructed.
            df_1d = pd.read_parquet(data_root / '1d' / f'{stock}.parquet')
            if len(df_1d) < (horizon_days + 10):
                stock_data.pop(stock, None)
                continue
            df_1d = df_1d.sort_values('timestamp').reset_index(drop=True)
        else:
            tf_data = load_all_timeframes(data_root, stock, clean=True)
            if len(tf_data) < required_tfs:
                continue
            if "1d" not in tf_data or len(tf_data["1d"]) < (horizon_days + 10):
                continue

            tf_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for tf in TIMEFRAMES:
                df_feat = compute_features(tf_data[tf], cfg.features)

                # Fit normalization on train dates only
                mask_train = df_feat["timestamp"] <= train_end
                if mask_train.sum() > 20:
                    stats = fit_normalization(df_feat[mask_train], feature_cols)
                    df_feat = apply_normalization(df_feat, feature_cols, stats)

                tf_arrays[tf] = (
                    df_feat["timestamp"].values.astype("datetime64[ns]"),
                    df_feat[feature_cols].values.astype(np.float32),
                )

            stock_data[stock] = tf_arrays
            df_1d = tf_data["1d"].sort_values("timestamp").reset_index(drop=True)
        # ---- multi-horizon intraday targets ----------------------------
        # One sample per ANCHOR time per session, each carrying a forward
        # return for every configured horizon. Anchors stop at 14:30 so the
        # longest intraday horizon (60 min) still lands inside the session --
        # a "1-hour move" measured across the close would really be an
        # overnight gap, which is a different quantity entirely.
        # RAW closes, not the cached features -- the cache holds normalised
        # values and a return computed from those is meaningless.
        try:
            minute = pd.read_parquet(data_root / "1m" / f"{stock}.parquet",
                                     columns=["timestamp", "close"])
        except Exception:
            stock_data.pop(stock, None)
            continue
        minute = minute.sort_values("timestamp")
        minute_ts = pd.to_datetime(minute["timestamp"]).values.astype("datetime64[ns]")
        minute_px = minute["close"].values.astype(np.float64)
        if len(minute_ts) < 100:
            stock_data.pop(stock, None)
            continue

        day_ts = pd.to_datetime(df_1d["timestamp"]).values.astype("datetime64[ns]")
        day_close = df_1d["close"].values.astype(np.float64)

        for ts_np, anchor_pos in _anchor_positions(minute_ts, ANCHOR_MINUTES):
            c_now = float(minute_px[anchor_pos])
            if c_now <= 0:
                continue

            targets = np.full(n_horizons, np.nan, dtype=np.float32)
            dirs = np.full(n_horizons, -1, dtype=np.int64)   # -1 = unavailable
            for h_i, (_label, minutes) in enumerate(horizons):
                if minutes > 0:
                    c_fut = _forward_close_same_session(
                        minute_ts, minute_px, anchor_pos, minutes)
                else:
                    c_fut = _forward_day_close(day_ts, day_close, ts_np, daily_days)
                if c_fut is None or c_now <= 0:
                    continue
                r = float((c_fut - c_now) / c_now)
                targets[h_i] = r
                dirs[h_i] = 2 if r > 0.005 else (0 if r < -0.005 else 1)

            # A sample with no usable horizon teaches nothing.
            if not np.isfinite(targets).any():
                continue

            sample_entry = (stock, ts_np, targets, dirs)
            ts = pd.Timestamp(ts_np)
            if ts <= train_end:
                train_indices.append(sample_entry)
            elif val_start <= ts <= val_end:
                val_indices.append(sample_entry)
            elif ts >= test_start:
                test_indices.append(sample_entry)

    logger.info(
        "Indexed samples: Train=%d | Val=%d | Test=%d (Total: %d)",
        len(train_indices),
        len(val_indices),
        len(test_indices),
        len(train_indices) + len(val_indices) + len(test_indices),
    )

    if not train_indices:
        raise ValueError("Zero valid training samples created. Check date ranges.")

    train_ds = LazyMultiTimeframeDataset(stock_data, train_indices, cfg.sequences)
    val_ds = LazyMultiTimeframeDataset(stock_data, val_indices, cfg.sequences)
    test_ds = LazyMultiTimeframeDataset(stock_data, test_indices, cfg.sequences)

    return train_ds, val_ds, test_ds


def cmd_validate_data(args):
    """Validate parquet data files across timeframes."""
    data_root = Path(args.data_root)
    logger.info("Validating dataset at: %s", data_root)
    found_tfs = discover_timeframes(data_root)
    print(f"Discovered {len(found_tfs)} timeframes: {list(found_tfs.keys())}")

    common_stocks = get_common_companies(data_root)
    print(f"Stocks with data in all timeframes: {len(common_stocks)}")

    sample_stocks = common_stocks[: args.sample_limit]
    print(f"Checking data quality on sample of {len(sample_stocks)} stocks...")

    all_passed = True
    for stock in sample_stocks:
        tf_data = load_all_timeframes(data_root, stock, clean=False)
        for tf, df in tf_data.items():
            rep = validate_ohlcv(df, timeframe=tf, company_id=stock)
            if not rep.passed:
                all_passed = False
                print(f"  [FAIL] {stock} ({tf}): {', '.join(rep.issues)}")

    if all_passed:
        print("\nAll sampled data passed validation successfully!")
    else:
        print("\nValidation completed with issues detected.")


def cmd_train(args):
    """Train Branch C TLSTM or baseline models."""
    cfg = load_config(args.config)
    if args.data_root:
        cfg.data.data_root = args.data_root
    if args.output_dir:
        cfg.data.output_root = args.output_dir
    if args.epochs:
        cfg.training.max_epochs = args.epochs
    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if getattr(args, "patience", None) is not None:
        cfg.training.patience = args.patience
    if getattr(args, "no_early_stop", False):
        cfg.training.patience = 999999
    if getattr(args, "learning_rate", None) is not None:
        cfg.training.learning_rate = args.learning_rate

    # Prepare lazy datasets
    train_ds, val_ds, test_ds = prepare_lazy_multi_timeframe_datasets(
        cfg, limit_stocks=args.limit_stocks,
        feature_cache=getattr(args, 'feature_cache', None)
    )

    num_workers = args.num_workers if args.num_workers is not None else (2 if torch.cuda.is_available() else 0)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_samples=train_ds,
        val_samples=val_ds,
        test_samples=test_ds,
        batch_size=cfg.training.batch_size,
        num_workers=num_workers,
        pin_memory=cfg.training.pin_memory if torch.cuda.is_available() else False,
    )

    # The head's width must match the number of horizons BEFORE the model is
    # constructed -- setting it afterwards would build a 1-horizon head and then
    # feed it 6-horizon targets.
    cfg.model.output_dim = len(getattr(cfg.training, "horizons", [("1d", 0)]))
    logger.info("Initializing model: %s (type=%s, horizons=%d)",
                cfg.experiment_name, args.model_type, cfg.model.output_dim)

    if args.model_type == "tlstm":
        model = MultiTimeframeTLSTM(cfg.model)
    elif args.model_type == "mt_lstm":
        model = MultiTimeframeLSTM(cfg.model)
    elif args.model_type == "lstm":
        model = SingleTimeframeLSTM(cfg.model, target_timeframe="1d")
    elif args.model_type == "naive":
        model = NaiveBaseline()
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    # Direction-head class weights, PER HORIZON, from the TRAIN split only.
    #
    # The balance differs enormously across horizons: at 3 minutes almost
    # nothing moves more than 0.5% so NO_TRADE dominates, while at 1 day the
    # three classes are far more even. A single shared weight vector would
    # over-correct the short horizons and under-correct the long ones.
    import collections
    horizon_labels = [h[0] for h in getattr(cfg.training, "horizons", [("1d", 0)])]
    n_h = len(horizon_labels)
    per_h = [collections.Counter() for _ in range(n_h)]
    for entry in train_ds.sample_indices:
        dirs = entry[3]
        for h in range(n_h):
            c = int(dirs[h]) if hasattr(dirs, "__len__") else int(dirs)
            if c >= 0:
                per_h[h][c] += 1

    class_weights = []
    for h, label in enumerate(horizon_labels):
        counts = per_h[h]
        total = sum(counts.values())
        if total and all(counts.get(c, 0) > 0 for c in range(3)):
            raw = [total / (3 * counts[c]) for c in range(3)]
            mean_w = sum(raw) / 3
            w = [x / mean_w for x in raw]
        else:
            # A class absent at this horizon is a data fact, not something to
            # paper over with a weight -- say so and leave it unweighted.
            w = [1.0, 1.0, 1.0]
            logger.warning("horizon %s: incomplete classes %s; unweighted",
                           label, dict(counts))
        class_weights.append(w)
        logger.info("horizon %-4s counts D/N/U = %7d/%7d/%7d   weights %.3f/%.3f/%.3f",
                    label, counts.get(0, 0), counts.get(1, 0), counts.get(2, 0), *w)

    trainer = BranchCTrainer(model=model, cfg=cfg, device=device,
                             direction_class_weights=class_weights)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Trainer configured on {device}. Starting GPU training loop...")

    # Run training
    out_dir = Path(cfg.data.output_root) / cfg.experiment_name
    results = trainer.fit(train_loader, val_loader, artifact_dir=out_dir)

    print("\n" + "=" * 60)
    print("Branch C Training Complete!")
    print(f"Epochs trained: {results['epochs_trained']}")
    print(f"Best Validation Metric ({cfg.training.checkpoint_metric}): {results['best_metric']:.4f}")
    print(f"Saved Checkpoint: {results['best_checkpoint_path']}")
    print(f"Model SHA256: {results['best_checksum']}")
    print("=" * 60 + "\n")

    # Run test evaluation
    if test_loader is not None and results["best_checkpoint_path"]:
        logger.info("Evaluating best checkpoint on untouched TEST set...")
        load_checkpoint(results["best_checkpoint_path"], model, device=device)
        eval_metrics = evaluate_model(
            model, test_loader, device=device, output_dir=out_dir / "test_evaluation"
        )
        print("\nTest Evaluation Results:")
        for k, v in eval_metrics.items():
            print(f"  {k}: {v}")


def cmd_evaluate(args):
    """Run full evaluation suite on test dataset."""
    cfg = load_config(args.config)
    if args.data_root:
        cfg.data.data_root = args.data_root

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = MultiTimeframeTLSTM(cfg.model)
    load_checkpoint(args.checkpoint, model, device=device)

    _, _, test_ds = prepare_lazy_multi_timeframe_datasets(
        cfg, limit_stocks=args.limit_stocks,
        feature_cache=getattr(args, 'feature_cache', None))
    _, _, test_loader = create_dataloaders(
        train_samples=[],
        val_samples=[],
        test_samples=test_ds,
        batch_size=cfg.training.batch_size,
    )

    out_dir = Path(args.output_dir)
    metrics = evaluate_model(model, test_loader, device=device, output_dir=out_dir)

    print("\nTest Set Evaluation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


def cmd_predict(args):
    """Run production inference and export Parquet + JSON metadata."""
    from branch_c.inference.predict import run_production_inference

    cfg = load_config(args.config)
    if args.data_root:
        cfg.data.data_root = args.data_root

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output_dir)

    _, _, test_ds = prepare_lazy_multi_timeframe_datasets(
        cfg, limit_stocks=args.limit_stocks,
        feature_cache=getattr(args, 'feature_cache', None))
    run_production_inference(
        model_checkpoint_path=args.checkpoint,
        dataset=test_ds,
        output_dir=out_dir,
        config=cfg,
        device=device,
        batch_size=cfg.training.batch_size,
    )


def cmd_extract_data(args):
    """Extract from MySQL and synthesize 7 timeframes into parquet."""
    from data_pipeline.extract_and_synthesize import connect_mysql, export_stock

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info("Connecting to MySQL on %s:%d (db: %s)", args.host, args.port, args.database)
    conn = connect_mysql(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        database=args.database,
    )
    cursor = conn.cursor()
    cursor.execute("SHOW TABLES")
    all_tables = [t[0] for t in cursor.fetchall()]
    meta = {"company", "company_index", "index_master", "app_settings", "data_quality_summary"}
    price_tables = [t for t in all_tables if t not in meta]

    if args.limit_stocks:
        price_tables = price_tables[: args.limit_stocks]

    logger.info("Exporting and synthesizing %d stocks to %s...", len(price_tables), out_path)
    count = 0
    for tbl in tqdm(price_tables, desc="Synthesizing timeframes"):
        try:
            if export_stock(conn, tbl, out_path):
                count += 1
        except Exception as e:
            logger.warning("Error processing %s: %s", tbl, e)
    conn.close()
    print(f"\nSuccessfully synthesized {count} stocks into 7 timeframes in {out_path}!")


def main():
    parser = argparse.ArgumentParser(prog="branch_c", description="Branch C CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # extract-data
    p_ext = subparsers.add_parser("extract-data", help="Extract from MySQL and synthesize 7 timeframes")
    p_ext.add_argument("--host", default="host.docker.internal", help="MySQL host (default: host.docker.internal)")
    p_ext.add_argument("--port", type=int, default=3307, help="MySQL port (default: 3307)")
    p_ext.add_argument("--user", default="root", help="MySQL user")
    p_ext.add_argument("--password", default="Madhura@2105", help="MySQL password")
    p_ext.add_argument("--database", default="stock_data", help="MySQL database name")
    p_ext.add_argument("--output-dir", default="./data", help="Output directory")
    p_ext.add_argument("--limit-stocks", type=int, default=None, help="Limit number of stocks")
    p_ext.set_defaults(func=cmd_extract_data)

    # validate-data
    p_val = subparsers.add_parser("validate-data", help="Validate multi-timeframe dataset")
    p_val.add_argument("--data-root", default="./data", help="Path to data root")
    p_val.add_argument("--sample-limit", type=int, default=10, help="Number of stocks to sample")
    p_val.set_defaults(func=cmd_validate_data)

    # train
    p_train = subparsers.add_parser("train", help="Train Branch C model")
    p_train.add_argument("--config", default=None, help="Config YAML file")
    p_train.add_argument("--data-root", default=None, help="Data root override")
    p_train.add_argument("--output-dir", default=None, help="Artifact output directory")
    p_train.add_argument("--model-type", default="tlstm", choices=["tlstm", "mt_lstm", "lstm", "naive"])
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--patience", type=int, default=None, help="Early stopping patience epochs")
    p_train.add_argument("--no-early-stop", action="store_true", help="Disable early stopping to train full epochs")
    p_train.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float, default=None, help="Learning rate override")
    p_train.add_argument("--num-workers", type=int, default=None, help="Number of DataLoader worker processes")
    p_train.add_argument("--limit-stocks", type=int, default=None, help="Limit number of stocks for fast testing")
    p_train.add_argument("--feature-cache", default=None,
                          help="Directory of a prebuilt memmap feature cache "
                               "(see data_pipeline/build_feature_cache.py)")
    p_train.add_argument("--cpu", action="store_true", help="Force CPU execution")
    p_train.set_defaults(func=cmd_train)

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate model checkpoint")
    p_eval.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    p_eval.add_argument("--config", default=None, help="Config YAML file")
    p_eval.add_argument("--data-root", default=None, help="Data root override")
    p_eval.add_argument("--output-dir", default="./artifacts/evaluation", help="Output directory")
    p_eval.add_argument("--limit-stocks", type=int, default=None)
    p_eval.add_argument("--feature-cache", default=None,
                          help="Directory of a prebuilt memmap feature cache "
                               "(see data_pipeline/build_feature_cache.py)")
    p_eval.add_argument("--cpu", action="store_true", help="Force CPU execution")
    p_eval.set_defaults(func=cmd_evaluate)

    # predict
    p_pred = subparsers.add_parser("predict", help="Generate production predictions Parquet + metadata")
    p_pred.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    p_pred.add_argument("--config", default=None, help="Config YAML file")
    p_pred.add_argument("--data-root", default=None, help="Data root override")
    p_pred.add_argument("--output-dir", default="./artifacts/predictions", help="Output directory")
    p_pred.add_argument("--limit-stocks", type=int, default=None)
    p_pred.add_argument("--feature-cache", default=None,
                          help="Directory of a prebuilt memmap feature cache "
                               "(see data_pipeline/build_feature_cache.py)")
    p_pred.add_argument("--cpu", action="store_true", help="Force CPU execution")
    p_pred.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
