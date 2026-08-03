"""Train a PyTorch Forecasting Temporal Fusion Transformer on one bounded date chunk."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger

from .calendars import active_rbi_dates, load_rbi_dates, set_active_rbi_dates
from .config import DataConfig, ModelConfig
from .covariates import attach_calendar_covariates, load_vix_daily
from .data import ParquetMinuteReader, build_tft_dataset, filter_complete_sessions, fit_session_encoder, make_categorical_encoders, prepare_minute_frame
from .model import make_tft


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to branch_b_canonical_dataset.parquet")
    parser.add_argument("--symbols", default=None,
                         help="Comma-separated tickers, e.g. RELIANCE,TCS,INFY. Omit to use every symbol "
                              "in the dataset. Training on fewer symbols is the main lever for using a "
                              "longer date range without exceeding memory -- e.g. 50 symbols over your "
                              "full history is roughly a tenth the rows of all 530 over the same span.")
    parser.add_argument("--as-of", required=True, help="Validation cutoff; training aborts if any row is later")
    parser.add_argument("--train-start", required=True)
    parser.add_argument("--train-end", required=True)
    parser.add_argument("--val-start", required=True)
    parser.add_argument("--val-end", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--encoder-minutes", type=int, default=240)
    parser.add_argument("--horizon-minutes", type=int, default=60)
    parser.add_argument("--max-rows", type=int, default=2_000_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--accumulate-grad-batches", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment", default="branch-b-strategic-tft")
    parser.add_argument("--macro-vix-csv", default=None,
                         help="Path to a VIX-style daily OHLCV csv (e.g. ../data/macro/VIX.csv). "
                              "Omit to skip the market-wide volatility covariate (defaults to neutral).")
    parser.add_argument("--events-dir", default=None,
                         help="Directory of {SYMBOL}_gdelt_events_daily.csv files (e.g. ../data/events). "
                              "Coverage is currently sparse (RELIANCE/TCS only); symbols without a file "
                              "default to neutral event features rather than erroring.")
    parser.add_argument("--rbi-calendar-csv", default=None,
                         help="Admin-maintained CSV of RBI MPC decision dates (e.g. ../data/rbi_mpc_dates.csv), "
                              "one ISO date per row under a 'date' header. Lets an operator keep the policy "
                              "calendar current by editing a file instead of changing code. Omit to use the "
                              "built-in calendar in calendars.py, which is only complete through 2026-06-05.")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if torch.cuda.is_available():
        # Addresses the "Tensor Cores... set_float32_matmul_precision" hint Lightning
        # prints at startup; trades a little float32 precision for throughput on RTX GPUs.
        torch.set_float32_matmul_precision("high")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data_config = DataConfig(Path(args.data), args.encoder_minutes, args.horizon_minutes,
                             max_rows_per_materialization=args.max_rows,
                             macro_vix_csv=Path(args.macro_vix_csv) if args.macro_vix_csv else None,
                             events_dir=Path(args.events_dir) if args.events_dir else None,
                             rbi_calendar_csv=Path(args.rbi_calendar_csv) if args.rbi_calendar_csv else None)
    # Install the operator's RBI calendar before any covariate is built, so both
    # the train and validation frames see the same policy dates.
    if data_config.rbi_calendar_csv is not None:
        set_active_rbi_dates(load_rbi_dates(data_config.rbi_calendar_csv))
        source = str(data_config.rbi_calendar_csv)
    else:
        source = "built-in calendars.py (complete only through 2026-06-05)"
    rbi_dates = active_rbi_dates()
    print(f"      RBI calendar: {len(rbi_dates)} MPC dates from {source}; "
          f"latest {rbi_dates[-1].isoformat()}", flush=True)
    model_config = ModelConfig(batch_size=args.batch_size, gradient_accumulation=args.accumulate_grad_batches,
                               max_epochs=args.max_epochs, num_workers=args.num_workers, output_dir=output)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    reader = ParquetMinuteReader(data_config.parquet_path)
    # Mandatory full streaming guard: catches future leakage before any training frame is read.
    # Restricted to --symbols when given, so validating isn't paying for 500+ companies
    # you're not even about to train on.
    print(f"[1/7] Validating parquet dataset ({len(symbols) if symbols else 'all'} symbols)...", flush=True)
    report = reader.validate(args.as_of, symbols=symbols)
    (output / "data_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"      {report['rows']:,} rows across {report['companies']} companies, "
          f"date range {report['min_date']} .. {report['max_date']}", flush=True)
    print("[2/7] Scanning categorical vocabulary...", flush=True)
    encoders = make_categorical_encoders(reader.categorical_manifest(symbols=symbols))
    print("[3/7] Reading training period...", flush=True)
    train_frame = reader.read_period(args.train_start, args.train_end, data_config.max_rows_per_materialization, symbols=symbols)
    print("[4/7] Reading validation period...", flush=True)
    validation_frame = reader.read_period(args.val_start, args.val_end, data_config.max_rows_per_materialization, symbols=symbols)
    print("[5/7] Preparing sessions and building TFT dataset...", flush=True)
    train_prepared = filter_complete_sessions(prepare_minute_frame(train_frame, data_config), data_config)
    val_prepared = filter_complete_sessions(prepare_minute_frame(validation_frame, data_config), data_config)
    print(f"      train rows={len(train_prepared):,}  val rows={len(val_prepared):,}", flush=True)
    vix_daily = load_vix_daily(data_config.macro_vix_csv)
    train_prepared, coverage = attach_calendar_covariates(train_prepared, vix_daily, data_config.events_dir)
    val_prepared, _ = attach_calendar_covariates(val_prepared, vix_daily, data_config.events_dir)
    print(f"      VIX covariate: {'joined from ' + str(data_config.macro_vix_csv) if vix_daily is not None else 'disabled (neutral default) -- pass --macro-vix-csv to enable'}", flush=True)
    print(f"      GDELT events: {coverage['symbols_with_event_data']}/{coverage['symbols_total']} symbols in this chunk have real event data "
          "(rest default to neutral -- coverage is currently sparse, see --events-dir help)", flush=True)
    encoders = fit_session_encoder(encoders, train_prepared, val_prepared)
    training = build_tft_dataset(train_prepared, data_config, encoders)
    validation = training.from_dataset(training, val_prepared, stop_randomization=True)
    # persistent_workers keeps worker processes alive across epochs (only valid when
    # num_workers > 0); pin_memory speeds up the host->GPU copy. With num_workers=0 all
    # batch collation runs synchronously on the main process between GPU steps, which is
    # the usual reason nvidia-smi shows ~0% utilization even though CUDA is selected.
    loader_kwargs = {"pin_memory": torch.cuda.is_available(), "persistent_workers": model_config.num_workers > 0}
    if model_config.num_workers == 0:
        print("      WARNING: --num-workers 0 means data loading is synchronous on the main "
              "process; the GPU will sit idle between batches. Use --num-workers >0 (e.g. 4) "
              "for real training runs to overlap CPU data prep with GPU compute.", flush=True)
    train_loader = training.to_dataloader(train=True, batch_size=model_config.batch_size, num_workers=model_config.num_workers, **loader_kwargs)
    val_loader = validation.to_dataloader(train=False, batch_size=model_config.batch_size * 2, num_workers=model_config.num_workers, **loader_kwargs)
    print("[6/7] Building model and trainer...", flush=True)
    model = make_tft(training, model_config)
    checkpoint = ModelCheckpoint(dirpath=output / "checkpoints", monitor="val_loss", mode="min", save_top_k=1, filename="tft-{epoch:02d}-{val_loss:.4f}")
    tracking_uri = args.mlflow_uri or f"sqlite:///{(output / 'mlflow.db').resolve().as_posix()}"
    logger = MLFlowLogger(experiment_name=args.experiment, tracking_uri=tracking_uri)
    trainer = Trainer(accelerator="auto", devices=1, max_epochs=model_config.max_epochs,
        accumulate_grad_batches=model_config.gradient_accumulation, gradient_clip_val=0.1,
        precision="16-mixed" if torch.cuda.is_available() else "32-true", logger=logger,
        callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=model_config.early_stopping_patience), checkpoint],
        log_every_n_steps=model_config.log_every_n_steps)
    # [7/7] Fitting: Lightning's own TQDMProgressBar callback (on by default) takes over
    # here and shows a live per-epoch/per-batch bar with running loss.
    print("[7/7] Training (Lightning progress bar below)...", flush=True)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    (output / "best_checkpoint.txt").write_text(checkpoint.best_model_path, encoding="utf-8")
    print(f"best checkpoint: {checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
