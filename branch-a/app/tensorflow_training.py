"""Train one GAF-CNN per timeframe from the TFRecord shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

IMAGE_SHAPE = (60, 60, 2)
FEATURES = {
    "gaf": tf.io.FixedLenFeature([], tf.string), "label": tf.io.FixedLenFeature([], tf.int64),
    "future_return": tf.io.FixedLenFeature([], tf.float32), "symbol": tf.io.FixedLenFeature([], tf.string),
    "timeframe": tf.io.FixedLenFeature([], tf.string), "window_end_unix": tf.io.FixedLenFeature([], tf.int64),
}


def parse_record(serialized: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    record = tf.io.parse_single_example(serialized, FEATURES)
    image = tf.io.parse_tensor(record["gaf"], out_type=tf.float16)
    image = tf.cast(image, tf.float32)
    image = tf.transpose(tf.ensure_shape(image, (2, 60, 60)), (1, 2, 0))
    return image, tf.cast(record["label"], tf.int32)


def dataset(path: Path, training: bool, batch_size: int) -> tf.data.Dataset:
    files = sorted(path.glob("*.tfrecord.gz"))
    if not files:
        raise ValueError(f"no TFRecord shards found in {path}")
    data = tf.data.TFRecordDataset([str(file) for file in files], compression_type="GZIP", num_parallel_reads=tf.data.AUTOTUNE)
    data = data.map(parse_record, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        data = data.shuffle(10_000, seed=42, reshuffle_each_iteration=True)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=IMAGE_SHAPE)
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax", name="direction")(x)
    model = tf.keras.Model(inputs, outputs, name="branch_a_gaf_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--timeframe", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    root = args.data_dir / f"timeframe={args.timeframe}"
    train = dataset(root / "split=train", training=True, batch_size=args.batch_size)
    validation = dataset(root / "split=validation", training=False, batch_size=args.batch_size)
    model = build_model()
    model.fit(train, validation_data=validation, epochs=args.epochs, callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    test = dataset(root / "split=test", training=False, batch_size=args.batch_size)
    print(dict(zip(model.metrics_names, model.evaluate(test, return_dict=False))))


if __name__ == "__main__":
    main()
