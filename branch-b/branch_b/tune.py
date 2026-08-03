"""Optuna search using PyTorch Forecasting's TFT integration."""
from __future__ import annotations

import argparse
from pathlib import Path

from lightning.pytorch import seed_everything
from pytorch_forecasting.models.temporal_fusion_transformer.tuning import optimize_hyperparameters

from .calendars import load_rbi_dates, set_active_rbi_dates
from .config import DataConfig
from .data import ParquetMinuteReader, build_tft_dataset, filter_complete_sessions, make_categorical_encoders, prepare_minute_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True); parser.add_argument("--as-of", required=True)
    parser.add_argument("--train-start", required=True); parser.add_argument("--train-end", required=True)
    parser.add_argument("--val-start", required=True); parser.add_argument("--val-end", required=True)
    parser.add_argument("--output-dir", default="artifacts/optuna"); parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--encoder-minutes", type=int, default=240); parser.add_argument("--horizon-minutes", type=int, default=60)
    parser.add_argument("--max-rows", type=int, default=2_000_000); parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--symbols", default=None,
                         help="Comma-separated tickers to restrict tuning to, e.g. RELIANCE,TCS,INFY. "
                              "Should match whatever subset you intend to train on -- Optuna trials on "
                              "the full 530-symbol corpus can hit the same memory ceiling train.py did.")
    parser.add_argument("--macro-vix-csv", default=None,
                         help="Path to a VIX-style daily OHLCV csv. Pass the same file you'll use for "
                              "the real training run, or hyperparameters get tuned against neutral-default "
                              "VIX features instead of real ones.")
    parser.add_argument("--events-dir", default=None,
                         help="Directory of {SYMBOL}_gdelt_events_daily.csv files. Same rationale as "
                              "--macro-vix-csv: keep it consistent with the eventual training run.")
    parser.add_argument("--rbi-calendar-csv", default=None,
                         help="Admin-maintained CSV of RBI MPC decision dates. Keep it consistent with the "
                              "eventual training run, for the same reason as --macro-vix-csv.")
    args = parser.parse_args()
    seed_everything(42, workers=True)
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    config = DataConfig(Path(args.data), args.encoder_minutes, args.horizon_minutes, max_rows_per_materialization=args.max_rows,
                         macro_vix_csv=Path(args.macro_vix_csv) if args.macro_vix_csv else None,
                         events_dir=Path(args.events_dir) if args.events_dir else None,
                         rbi_calendar_csv=Path(args.rbi_calendar_csv) if args.rbi_calendar_csv else None)
    if config.rbi_calendar_csv is not None:
        set_active_rbi_dates(load_rbi_dates(config.rbi_calendar_csv))
    reader = ParquetMinuteReader(config.parquet_path); reader.validate(args.as_of, symbols=symbols)
    encoders = make_categorical_encoders(reader.categorical_manifest(symbols=symbols))
    train = build_tft_dataset(reader.read_period(args.train_start, args.train_end, config.max_rows_per_materialization, symbols=symbols), config, encoders)
    val_frame = filter_complete_sessions(
        prepare_minute_frame(reader.read_period(args.val_start, args.val_end, config.max_rows_per_materialization, symbols=symbols), config),
        config,
    )
    val = train.from_dataset(train, val_frame, stop_randomization=True)
    study = optimize_hyperparameters(train.to_dataloader(train=True, batch_size=args.batch_size, num_workers=4),
        val.to_dataloader(train=False, batch_size=args.batch_size * 2, num_workers=4), model_path=str(output),
        n_trials=args.trials, max_epochs=12, gradient_clip_val_range=(0.01, 1.0), hidden_size_range=(16, 128),
        hidden_continuous_size_range=(8, 64), attention_head_size_range=(1, 8), dropout_range=(0.05, 0.35),
        learning_rate_range=(1e-4, 3e-3), trainer_kwargs={"accelerator": "auto", "devices": 1, "enable_progress_bar": False},
        reduce_on_plateau_patience=3)
    study.trials_dataframe().to_csv(output / "trials.csv", index=False)
    (output / "best_params.txt").write_text(str(study.best_trial.params), encoding="utf-8")
    print(study.best_trial.params)


if __name__ == "__main__":
    main()
