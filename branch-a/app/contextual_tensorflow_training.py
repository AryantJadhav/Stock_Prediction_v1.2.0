"""Train a context-aware GAF CNN from contextual TFRecord shards."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

# Disable XLA JIT globally. On native Linux with CUDA, TF 2.21 routes GPU ops
# through XLA which triggers a cuDNN 9.3 autotuner crash on RTX 4090 for
# certain Conv2D shapes. This keeps full GPU acceleration via cuDNN directly.
tf.config.optimizer.set_jit(False)

# ── Mixed Precision (FP16) ──────────────────────────────────────────
# Conv2D/Dense kernels run in float16 for ~2× speedup on RTX 4090 Tensor Cores.
# Loss scaling is handled automatically. Numerically sensitive ops stay float32.
tf.keras.mixed_precision.set_global_policy("mixed_float16")

MAX_INDEX_MEMBERSHIPS = 12
FEATURES = {
    "gaf": tf.io.FixedLenFeature([], tf.string), "label": tf.io.FixedLenFeature([], tf.int64),
    "symbol_id": tf.io.FixedLenFeature([], tf.int64), "exchange_id": tf.io.FixedLenFeature([], tf.int64),
    "sector_id": tf.io.FixedLenFeature([], tf.int64), "industry_id": tf.io.FixedLenFeature([], tf.int64),
    "subindustry_id": tf.io.FixedLenFeature([], tf.int64), "asset_type_id": tf.io.FixedLenFeature([], tf.int64),
    "market_cap_bucket": tf.io.FixedLenFeature([], tf.int64), "index_ids": tf.io.FixedLenFeature([MAX_INDEX_MEMBERSHIPS], tf.int64),
    "window_end_unix": tf.io.FixedLenFeature([], tf.int64),
}


def parse_record(serialized: tf.Tensor) -> tuple[dict[str, tf.Tensor], tf.Tensor]:
    record = tf.io.parse_single_example(serialized, FEATURES)
    image = tf.transpose(tf.ensure_shape(tf.cast(tf.io.parse_tensor(record["gaf"], out_type=tf.float16), tf.float32), (2, 60, 60)), (1, 2, 0))
    inputs: dict[str, tf.Tensor] = {"image": image, "index_ids": tf.cast(record["index_ids"], tf.int32)}
    for name in ("symbol_id", "exchange_id", "sector_id", "industry_id", "subindustry_id", "asset_type_id", "market_cap_bucket"):
        inputs[name] = tf.expand_dims(tf.cast(record[name], tf.int32), axis=-1)
    return inputs, tf.cast(record["label"], tf.int32)


def dataset(path: Path, training: bool, batch_size: int) -> tf.data.Dataset:
    files = sorted(path.glob("*.tfrecord.gz"))
    if not files:
        raise ValueError(f"no TFRecord shards found in {path}")
    data = tf.data.TFRecordDataset([str(file) for file in files], compression_type="GZIP", num_parallel_reads=tf.data.AUTOTUNE)
    data = data.map(parse_record, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        data = data.shuffle(10_000, seed=42, reshuffle_each_iteration=True)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def categorical_input(name: str, buckets: int, dimensions: int) -> tuple[tf.keras.Input, tf.Tensor]:
    item = tf.keras.Input(shape=(1,), dtype="int32", name=name)
    embedding = tf.keras.layers.Embedding(buckets, dimensions)(item)
    return item, tf.keras.layers.Flatten()(embedding)


@tf.keras.utils.register_keras_serializable()
class SafeIndexPool(tf.keras.layers.Layer):
    """Mean-pool actual index memberships; a no-membership list becomes zero."""

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        index_ids, embedding = inputs
        mask = tf.cast(tf.not_equal(index_ids, 0), embedding.dtype)
        mask = tf.expand_dims(mask, axis=-1)
        total = tf.reduce_sum(embedding * mask, axis=1)
        count = tf.maximum(tf.reduce_sum(mask, axis=1), tf.ones_like(total[:, :1]))
        return total / count


def build_model() -> tf.keras.Model:
    image = tf.keras.Input(shape=(60, 60, 2), name="image")
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(image)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    image_features = tf.keras.layers.GlobalAveragePooling2D()(x)
    category_specs = (("symbol_id", 8192, 16), ("exchange_id", 8192, 4), ("sector_id", 8192, 8), ("industry_id", 8192, 8), ("subindustry_id", 8192, 8), ("asset_type_id", 8192, 4), ("market_cap_bucket", 5, 3))
    inputs, features = [image], [image_features]
    for name, buckets, dimensions in category_specs:
        item, embedding = categorical_input(name, buckets, dimensions)
        inputs.append(item)
        features.append(embedding)
    index_ids = tf.keras.Input(shape=(MAX_INDEX_MEMBERSHIPS,), dtype="int32", name="index_ids")
    index_embedding = tf.keras.layers.Embedding(8192, 8, name="index_embedding")(index_ids)
    inputs.append(index_ids)
    features.append(SafeIndexPool(name="safe_index_pool")([index_ids, index_embedding]))
    x = tf.keras.layers.Concatenate()(features)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    # Final Dense layer: force float32 output for numerical stability with mixed precision
    output = tf.keras.layers.Dense(3, activation="softmax", dtype="float32", name="direction")(x)
    model = tf.keras.Model(inputs, output, name="branch_a_contextual_gaf_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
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
    model = build_model()
    model.fit(dataset(root / "split=train", True, args.batch_size), validation_data=dataset(root / "split=validation", False, args.batch_size), epochs=args.epochs, callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(model.evaluate(dataset(root / "split=test", False, args.batch_size), return_dict=True))


if __name__ == "__main__":
    main()
