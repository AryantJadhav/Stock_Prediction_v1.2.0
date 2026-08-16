"""Restart-safe sharded trainer for Branch B, mirroring Branch A's trainer.

Second stage of the Branch A pattern: ``build_shards.py`` precomputes prepared
frames to disk, this module trains over them. Conventions copied from
``resumable_contextual_training_v2.py``:

  * ``<output>.progress.json`` with ``completed_epochs`` / ``status`` /
    ``metrics``, written atomically (``.tmp`` then ``os.replace``)
  * ``<output>.checkpoint.ckpt`` reloaded when present, so an interrupted run
    resumes rather than restarting
  * an "already complete" early exit when ``status == "complete"`` and the
    requested epochs are done

Resume is finer-grained here than in Branch A, deliberately. Branch A resumes at
epoch boundaries via Keras ``initial_epoch``, which is enough when one epoch is a
single pass over already-serialized records. In Branch B an epoch spans many
shards and can run for hours, so ``completed_shards`` records every finished
(epoch, shard) pair and progress is committed after each one. Stopping mid-epoch
therefore costs at most the shard in flight, not the whole epoch -- which matters
on Colab, where sessions are force-terminated at 12/24h. The per-epoch shard
order is derived from ``seed + epoch`` rather than stored, so a resumed run
reconstructs the identical ordering.
  * reads ``split=train`` / ``split=validation`` / ``split=test`` shards written
    by the builder, and evaluates on the test split at the end

Memory behaviour: only one shard is in memory at a time. Each epoch visits every
train shard once, in a per-epoch shuffled order (seeded), so this is a real epoch
over the whole corpus rather than a sequential drift through time -- which is
what avoids the recency bias a single chunk-by-chunk pass would produce.

Two things carry across shards and must not be refit per shard:
  * the categorical vocabulary, loaded from the builder's
    ``categorical_manifest.json`` -- refitting would remap company embeddings
  * the model weights, via the rolling checkpoint

``series_id`` is the deliberate exception: it is "company::date", disjoint
between shards by construction, is only a TimeSeriesDataSet grouping key, and
has no embedding in the model. It is refit per shard because reusing a stale
encoder would collapse unseen sessions into one group and let encoder windows
span different trading days.

Honest limitation: optimizer state resets at each shard boundary (a fresh
Trainer per shard). Weights carry over, which is the point, but this is not
byte-identical to one continuous optimizer run.

Example
-------
python -m branch_b.train_sharded ^
    --shards artifacts\\shards --output artifacts\\models\\tft.ckpt --epochs 10
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import pandas as pd
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import MLFlowLogger
from pytorch_forecasting import TemporalFusionTransformer

from .config import DataConfig, ModelConfig
from .data import build_tft_dataset, fit_session_encoder, make_categorical_encoders
from .model import make_tft


def shard_paths(root: Path, split: str) -> list[Path]:
    files = sorted((root / f"split={split}").glob("*.parquet"))
    if not files:
        raise ValueError(f"no {split} shards found beneath {root}; run branch_b.build_shards first")
    return files


def write_progress(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def loaders_for(frame: pd.DataFrame, data_config: DataConfig, model_config: ModelConfig,
                base_encoders: dict, validation_frame: pd.DataFrame):
    """Build train/val dataloaders for one shard, keeping global encoders intact."""
    encoders = fit_session_encoder(base_encoders, frame, validation_frame)
    training = build_tft_dataset(frame, data_config, encoders)
    validation = training.from_dataset(training, validation_frame, stop_randomization=True)
    kwargs = {"pin_memory": torch.cuda.is_available(),
              "persistent_workers": model_config.num_workers > 0}
    return (training,
            training.to_dataloader(train=True, batch_size=model_config.batch_size,
                                   num_workers=model_config.num_workers, **kwargs),
            validation.to_dataloader(train=False, batch_size=model_config.batch_size * 2,
                                     num_workers=model_config.num_workers, **kwargs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=Path, required=True, help="Builder --output directory")
    parser.add_argument("--output", type=Path, required=True, help="Final model checkpoint path")
    parser.add_argument("--epochs", type=int, default=10, help="Full passes over every train shard")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--accumulate-grad-batches", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--encoder-minutes", type=int, default=240)
    parser.add_argument("--horizon-minutes", type=int, default=60)
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment", default="branch-b-strategic-tft-sharded")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", default=None,
                        help="Lightning precision. Defaults to ModelConfig.precision (32-true). "
                             "Do NOT use 16-mixed: fp16 overflows on raw NSE prices and "
                             "pytorch-forecasting then hands Lightning a constant loss with no "
                             "gradient. 'bf16-mixed' is the safe fast option.")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    checkpoint_path = args.output.with_name(args.output.stem + ".checkpoint.ckpt")
    progress_path = args.output.with_name(args.output.stem + ".progress.json")
    state = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    completed = int(state.get("completed_epochs", 0))
    # Shard-level resume. Branch A resumes at epoch granularity (Keras
    # initial_epoch), which is fine there because one epoch is one pass over
    # already-serialized records. Here a single epoch is many shards and can run
    # for hours, so losing a partially-finished epoch on every interruption would
    # be expensive -- especially on Colab, where sessions are force-terminated at
    # 12/24h. Progress is therefore committed after every shard, and an
    # interrupted run restarts on the exact shard it stopped at.
    completed_shards: set[str] = set(state.get("completed_shards", []))
    if state.get("status") == "complete" and completed >= args.epochs and args.output.exists():
        print(f"already complete: {args.output}")
        return

    data_config = DataConfig(args.shards, args.encoder_minutes, args.horizon_minutes)
    model_config = ModelConfig(
        batch_size=args.batch_size, gradient_accumulation=args.accumulate_grad_batches,
        max_epochs=1, num_workers=args.num_workers, output_dir=args.output.parent,
        **({"learning_rate": args.learning_rate} if args.learning_rate is not None else {}),
        **({"precision": args.precision} if args.precision else {}),
    )

    vocabulary_path = args.shards / "categorical_manifest.json"
    if not vocabulary_path.exists():
        raise FileNotFoundError(
            f"{vocabulary_path} missing -- it is written by branch_b.build_shards and is required "
            "so company embeddings stay consistent across shards"
        )
    base_encoders = make_categorical_encoders(json.loads(vocabulary_path.read_text(encoding="utf-8")))

    train_shards = shard_paths(args.shards, "train")
    validation_shards = shard_paths(args.shards, "validation")
    # One validation shard is held in memory for the whole run so every shard's
    # val_loss is measured against the same yardstick; comparing losses computed
    # on different validation data would make the epoch-to-epoch trend meaningless.
    validation_frame = pd.read_parquet(validation_shards[0])
    print(f"[setup] {len(train_shards)} train shards, validating on {validation_shards[0].name} "
          f"({len(validation_frame):,} rows)", flush=True)
    if completed or completed_shards:
        done_here = sum(1 for unit in completed_shards if unit.startswith(f"{completed}:"))
        print(f"[setup] resuming at epoch {completed} ({done_here} shard(s) of that epoch already "
              f"done) from {checkpoint_path.name}", flush=True)

    tracking_uri = args.mlflow_uri or f"sqlite:///{(args.output.parent / 'mlflow.db').resolve().as_posix()}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    epoch_metrics: dict[str, float] = dict(state.get("metrics", {}))

    for epoch in range(completed, args.epochs):
        # Order is derived from (seed + epoch), not stored, so a resumed run
        # reconstructs the identical shard order and the "already done" set below
        # still refers to the same shards.
        order = list(train_shards)
        random.Random(args.seed + epoch).shuffle(order)
        for position, shard in enumerate(order, start=1):
            unit = f"{epoch}:{shard.name}"
            if unit in completed_shards:
                print(f"  epoch {epoch} shard {position}/{len(order)} {shard.name} -- done, skipping", flush=True)
                continue
            frame = pd.read_parquet(shard)
            if frame.empty:
                completed_shards.add(unit)
                write_progress(progress_path, {"completed_epochs": epoch, "status": "running",
                                               "completed_shards": sorted(completed_shards),
                                               "metrics": epoch_metrics})
                continue
            training, train_loader, val_loader = loaders_for(
                frame, data_config, model_config, base_encoders, validation_frame
            )
            if checkpoint_path.exists():
                model = TemporalFusionTransformer.load_from_checkpoint(checkpoint_path)
            else:
                model = make_tft(training, model_config)
            saver = ModelCheckpoint(dirpath=checkpoint_path.parent, filename=checkpoint_path.stem,
                                    save_top_k=1, monitor="val_loss", mode="min", enable_version_counter=False)
            trainer = Trainer(
                accelerator="auto", devices=1, max_epochs=1,
                accumulate_grad_batches=model_config.gradient_accumulation, gradient_clip_val=0.1,
                precision=model_config.precision if torch.cuda.is_available() else "32-true",
                logger=MLFlowLogger(experiment_name=args.experiment, tracking_uri=tracking_uri,
                                    run_name=f"epoch{epoch}_{shard.stem}"),
                callbacks=[saver], log_every_n_steps=model_config.log_every_n_steps,
                enable_model_summary=False,
            )
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
            score = trainer.callback_metrics.get("val_loss")
            if score is not None:
                epoch_metrics["val_loss"] = float(score)
            # Commit only after the checkpoint for this shard is on disk, so a
            # crash between fit() and here re-runs the shard rather than skipping
            # work that was never saved.
            completed_shards.add(unit)
            write_progress(progress_path, {"completed_epochs": epoch, "status": "running",
                                           "completed_shards": sorted(completed_shards),
                                           "metrics": epoch_metrics})
            print(f"  epoch {epoch} shard {position}/{len(order)} {shard.name} "
                  f"val_loss={epoch_metrics.get('val_loss')}", flush=True)

        write_progress(progress_path, {"completed_epochs": epoch + 1, "status": "running",
                                       "completed_shards": sorted(completed_shards),
                                       "metrics": epoch_metrics})

    # Final evaluation on the untouched test split, mirroring Branch A's trainer.
    model = TemporalFusionTransformer.load_from_checkpoint(checkpoint_path)
    test_frame = pd.read_parquet(shard_paths(args.shards, "test")[0])
    _, _, test_loader = loaders_for(test_frame, data_config, model_config, base_encoders, test_frame)
    results = Trainer(accelerator="auto", devices=1, logger=False).validate(model, dataloaders=test_loader)
    trainer_out = results[0] if results else {}
    torch.save({"state_dict": model.state_dict()}, args.output)
    write_progress(progress_path, {"completed_epochs": args.epochs, "status": "complete",
                                   "completed_shards": sorted(completed_shards),
                                   "test_metrics": {k: float(v) for k, v in trainer_out.items()},
                                   "checkpoint": str(checkpoint_path)})
    print(json.dumps(trainer_out, indent=2))


if __name__ == "__main__":
    main()
