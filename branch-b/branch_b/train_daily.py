"""Train the daily-bar TFT: Branch B's multi-day strategic view.

This is the counterpart to ``train_sharded`` (the intraday model), and the two
are deliberately separate models rather than one. The intraday model's series
is (company, trading date), so its encoder can never cross a session close --
correct there, because an overnight gap is not a price move a minute model
should learn from, but it makes multi-day trend, momentum, volatility change
and regime transition structurally unreachable. On daily bars the overnight gap
IS the bar, so those become learnable.

SPLITTING AND LEAKAGE. The intraday builder splits by month-chunk, which is
safe by construction: a minute window lives inside one session, and a session
never straddles a chunk boundary, so no window can span the train/validation
cut. That is NOT true here -- a 90-day encoder plus a 10-day horizon spans 100
days, so a naive date cut would put windows on both sides of it and leak
future information into training.

So the split is PURGED: each split's windows are built only from rows inside
that split's own date range, which makes a straddling window impossible. An
additional EMBARGO gap is dropped at each boundary, because adjacent days are
strongly autocorrelated and a validation window starting the morning after the
training period ends is not really out-of-sample.

The cost is real and worth stating: each split loses its first
(encoder + horizon) days to window warm-up. That is the price of an honest
evaluation boundary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from pytorch_forecasting import TemporalFusionTransformer

from .config import DailyConfig, ModelConfig
from .daily import (DAILY_KNOWN_CATEGORICALS, DAILY_KNOWN_REALS, DAILY_OBSERVED_REALS,
                    DAILY_STATIC_CATEGORICALS, DAILY_UNKNOWN_CATEGORICALS,
                    build_daily_dataset, daily_categorical_manifest, filter_sufficient_history,
                    make_daily_encoders, prepare_daily_frame)
from .data import DataValidationError
from .model import make_tft


def purged_splits(prepared: pd.DataFrame, config: DailyConfig, embargo_days: int
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Chronological 70/15/15 split with purging and an embargo gap.

    Splitting on the shared trading-day index rather than raw dates keeps every
    company on the same boundary, which matters because the cross-sectional
    features (market_proxy_return, sector_return) are computed per trading day: a
    company-specific boundary would put one stock's market context in train and
    another's in validation for the same day.
    """
    days = sorted(prepared["time_idx"].unique())
    if len(days) < config.required_history * 3:
        raise DataValidationError(
            f"only {len(days)} trading days available; need at least "
            f"{config.required_history * 3} to form three purged splits with "
            f"encoder({config.max_encoder_length}) + horizon({config.max_prediction_length})")

    first_cut = days[int(len(days) * 0.70)]
    second_cut = days[int(len(days) * 0.85)]

    train = prepared[prepared["time_idx"] <= first_cut]
    validation = prepared[(prepared["time_idx"] > first_cut + embargo_days) &
                          (prepared["time_idx"] <= second_cut)]
    test = prepared[prepared["time_idx"] > second_cut + embargo_days]

    report = {
        "trading_days": len(days),
        "embargo_days": embargo_days,
        "boundaries": {"train_end_idx": int(first_cut), "validation_end_idx": int(second_cut)},
        "rows": {"train": int(len(train)), "validation": int(len(validation)), "test": int(len(test))},
        "date_ranges": {
            name: [str(part["date"].min().date()), str(part["date"].max().date())] if len(part) else None
            for name, part in (("train", train), ("validation", validation), ("test", test))
        },
        # Windows lost to purging: each split cannot form a window until it has
        # encoder+horizon days of its own history.
        "windows_lost_to_purge_per_company": config.required_history * 2,
    }
    return train.copy(), validation.copy(), test.copy(), report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Daily corpus Parquet")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint destination")
    parser.add_argument("--encoder-days", type=int, default=90)
    parser.add_argument("--horizon-days", type=int, default=10)
    parser.add_argument("--embargo-days", type=int, default=5,
                        help="Trading days dropped at each split boundary. Adjacent days are "
                             "strongly autocorrelated, so a validation window starting the "
                             "morning after training ends is not really out-of-sample.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=None,
                        help="Early-stopping patience. Defaults to ModelConfig's value, so "
                             "omitting it reproduces the previous behaviour exactly.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--window-stride", type=int, default=1,
                        help="keep every Nth training window; 1 = every bar "
                             "(original behaviour). Cuts near-duplicate windows "
                             "that dominate intraday corpora.")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--hidden-size", type=int, default=None,
                        help="TFT width. Defaults to ModelConfig's 48, which is "
                             "narrow for a 90-bar encoder over ~20 features. On "
                             "the 45m run the model collapsed to a per-stock "
                             "constant: 93.6%% of forecast variance was explained "
                             "by a per-stock mean, and only 6.4%% responded to the "
                             "input at all. Too little capacity is one of the "
                             "standard causes of that, so it is worth varying.")
    parser.add_argument("--precision", default=None,
                        help="Defaults to ModelConfig.precision. Never 16-mixed: fp16 overflows "
                             "on raw NSE prices, see config.py.")
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="Cap total optimiser steps. Used by the smoke test.")
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment", default="branch-b-strategic-tft-daily")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    config = DailyConfig(args.data, max_encoder_length=args.encoder_days,
                         max_prediction_length=args.horizon_days)
    model_config = ModelConfig(
        batch_size=args.batch_size, num_workers=args.num_workers,
        max_epochs=args.epochs, output_dir=args.output.parent,
        **({"learning_rate": args.learning_rate} if args.learning_rate is not None else {}),
        **({"precision": args.precision} if args.precision else {}),
        **({"hidden_size": args.hidden_size} if args.hidden_size is not None else {}),
    )

    # State the target in the FIRST line of the log. It is env-selected, so a
    # forgotten BRANCH_B_TARGET silently trains the price target again -- a
    # mistake worth 14 hours of GPU time, and one that is otherwise invisible
    # until inference. Printing it makes the run self-documenting.
    from .daily import DAILY_TARGET, DAILY_TARGET_TRANSFORM
    print(f"[daily] TARGET = {DAILY_TARGET!r}  (normalizer transformation: "
          f"{DAILY_TARGET_TRANSFORM!r})", flush=True)

    print(f"[daily] reading {args.data}", flush=True)
    corpus = pd.read_parquet(args.data)
    prepared = prepare_daily_frame(corpus, config)
    prepared = filter_sufficient_history(prepared, config)
    print(f"[daily] {len(prepared):,} rows / {prepared['company_id'].nunique()} companies, "
          f"{prepared['date'].min().date()} .. {prepared['date'].max().date()}", flush=True)

    train_frame, validation_frame, test_frame, split_report = purged_splits(
        prepared, config, args.embargo_days)
    print("[daily] purged split: " + json.dumps(split_report["rows"]), flush=True)
    print("[daily] date ranges : " + json.dumps(split_report["date_ranges"]), flush=True)

    # One vocabulary for every split, fitted on the whole corpus, so a company
    # never maps to a different embedding row between train and test.
    encoders = make_daily_encoders(daily_categorical_manifest(prepared))
    training = build_daily_dataset(train_frame, config, encoders)
    validation = build_daily_dataset(validation_frame, config, encoders)
    print(f"[daily] windows: train={len(training):,} validation={len(validation):,}", flush=True)

    loader_kwargs = {"pin_memory": torch.cuda.is_available(),
                     "persistent_workers": model_config.num_workers > 0}

    if args.window_stride > 1:
        # WINDOW SUBSAMPLING.
        #
        # The dataset emits one window per bar, so consecutive windows share
        # encoder_days - 1 of their bars -- at 90 days that is 98.9% identical.
        # On daily data the redundancy is affordable; at 3m it is not: 83.8M
        # rows produce ~49M windows and a measured 14.5 hours PER EPOCH.
        #
        # Taking every Nth window keeps the same span of market history and the
        # same encoder depth, and discards only near-duplicates. This is the
        # technique Branch C already uses (4 anchors per session).
        #
        # It is a real trade: fewer distinct situations are seen. Stride 1
        # preserves the original behaviour exactly.
        from torch.utils.data import DataLoader, Subset
        keep = list(range(0, len(training), args.window_stride))
        print(f"[daily] window stride {args.window_stride}: "
              f"{len(training):,} -> {len(keep):,} training windows", flush=True)
        train_loader = DataLoader(
            Subset(training, keep), batch_size=model_config.batch_size, shuffle=True,
            num_workers=model_config.num_workers,
            collate_fn=training._collate_fn, **loader_kwargs)
    else:
        train_loader = training.to_dataloader(
            train=True, batch_size=model_config.batch_size,
            num_workers=model_config.num_workers, **loader_kwargs)
    val_loader = validation.to_dataloader(train=False, batch_size=model_config.batch_size * 2,
                                          num_workers=model_config.num_workers, **loader_kwargs)

    model = make_tft(training, model_config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = args.mlflow_uri or f"sqlite:///{(args.output.parent / 'mlflow.db').resolve().as_posix()}"
    # save_last writes an extra "last.ckpt" alongside the best one. The best
    # checkpoint is what you deploy; the last one is what you RESUME from, and
    # they are rarely the same epoch. A multi-hour run on a laptop gets
    # interrupted -- a sleep/standby suspends WSL2 and the container is
    # SIGKILLed -- so without this an interruption costs the whole run.
    saver = ModelCheckpoint(dirpath=args.output.parent, filename=args.output.stem,
                            save_top_k=1, monitor="val_loss", mode="min",
                            save_last=True, enable_version_counter=False)
    trainer = Trainer(
        accelerator="auto", devices=1, max_epochs=args.epochs, max_steps=args.max_steps,
        accumulate_grad_batches=model_config.gradient_accumulation, gradient_clip_val=0.1,
        precision=model_config.precision if torch.cuda.is_available() else "32-true",
        logger=MLFlowLogger(experiment_name=args.experiment, tracking_uri=tracking_uri),
        # strict=False: a --max-steps run can end an epoch before validation has
        # run, leaving val_loss unlogged. Without this the callback raises and
        # kills the run at epoch end, which makes short smoke tests impossible.
        # Full runs always log val_loss, so this changes nothing in production.
        callbacks=[saver, EarlyStopping(
            monitor="val_loss", mode="min", strict=False,
            patience=args.patience if args.patience is not None
            else model_config.early_stopping_patience)],
        log_every_n_steps=model_config.log_every_n_steps, enable_model_summary=False,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    summary = {
        "checkpoint": str(args.output),
        "encoder_days": args.encoder_days, "horizon_days": args.horizon_days,
        "precision": model_config.precision,
        "quantiles": list(model_config.quantiles),
        "early_stopping_patience": (args.patience if args.patience is not None
                                    else model_config.early_stopping_patience),
        "max_epochs": args.epochs,
        "split": split_report,
        "windows": {"train": len(training), "validation": len(validation)},
        "val_loss": float(trainer.callback_metrics["val_loss"])
                    if "val_loss" in trainer.callback_metrics else None,
        "features": {
            "static_categoricals": DAILY_STATIC_CATEGORICALS,
            "known_categoricals": DAILY_KNOWN_CATEGORICALS,
            "known_reals": DAILY_KNOWN_REALS,
            "observed_reals": DAILY_OBSERVED_REALS,
            "unknown_categoricals": DAILY_UNKNOWN_CATEGORICALS,
        },
    }
    (args.output.parent / "daily-training-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "features"}, indent=2))


if __name__ == "__main__":
    main()
