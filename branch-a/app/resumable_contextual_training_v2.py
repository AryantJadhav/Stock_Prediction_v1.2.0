"""Corrected restart-safe trainer for per-symbol contextual TFRecord shards."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import tensorflow as tf

from .contextual_tensorflow_training import SafeIndexPool, build_model, parse_record
from .resumable_contextual_training import Progress


def dataset(root: Path, split: str, training: bool, batch_size: int) -> tf.data.Dataset:
    # Builder layout: timeframe=<x>/symbol=<y>/split=<z>/chunk-*.tfrecord.gz
    files = sorted(root.rglob(f"split={split}/*.tfrecord.gz"))
    if not files:
        raise ValueError(f"no {split} TFRecord shards found beneath {root}")
    data = tf.data.TFRecordDataset([str(path) for path in files], compression_type="GZIP", num_parallel_reads=tf.data.AUTOTUNE)
    data = data.map(parse_record, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        data = data.shuffle(50_000, seed=42, reshuffle_each_iteration=True)
    return data.batch(batch_size, drop_remainder=training).prefetch(tf.data.AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--timeframe", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--symbol", default=None,
                        help="Optional: scope training to a single company symbol. "
                             "If omitted, trains on all symbols under the timeframe.")
    args = parser.parse_args()
    root = args.data_dir / f"timeframe={args.timeframe}"
    if args.symbol:
        root = root / f"symbol={args.symbol.upper()}"
    checkpoint = args.output.with_name(args.output.stem + ".checkpoint.keras")
    progress_path = args.output.with_name(args.output.stem + ".progress.json")
    state = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    completed = int(state.get("completed_epochs", 0))
    if state.get("status") == "complete" and completed >= args.epochs and args.output.exists():
        print(f"already complete: {args.output}")
        return
    model = tf.keras.models.load_model(checkpoint, custom_objects={"SafeIndexPool": SafeIndexPool}) if checkpoint.exists() else build_model()
    if completed < args.epochs:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        model.fit(
            dataset(root, "train", True, args.batch_size),
            validation_data=dataset(root, "validation", False, args.batch_size),
            initial_epoch=completed, epochs=args.epochs,
            callbacks=[tf.keras.callbacks.ModelCheckpoint(checkpoint, save_best_only=False), Progress(progress_path)],
        )
    results = model.evaluate(dataset(root, "test", False, args.batch_size), return_dict=True)
    model.save(args.output)
    progress_path.write_text(json.dumps({"completed_epochs": args.epochs, "status": "complete", "test_metrics": results}, indent=2), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
