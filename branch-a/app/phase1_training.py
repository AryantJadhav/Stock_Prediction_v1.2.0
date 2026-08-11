"""Phase 1 training: 6-channel GAF + tactical features, imbalance-aware, resumable.

Keeps the resume contract of `resumable_contextual_training` — epoch checkpoint,
progress file, early exit when already complete — so a long run survives a
disconnect. Everything else is new because the record schema is.

Class imbalance is handled by focal loss with class weights rather than plain
cross-entropy. With a volatility band the neutral class dominates, and an
unweighted model reaches a respectable-looking accuracy by predicting NEUTRAL
forever. That is exactly the failure the diagnostics' majority baseline exposes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import tensorflow as tf

from .artifacts import artifacts_root, ensure_directory
from .tactical_features import (
    CLASS_NAMES, GAF_CHANNEL_NAMES, SEQUENCE_CHANNEL_NAMES, TACTICAL_FEATURE_NAMES,
)

# Same two workarounds as the contextual trainer: XLA off for the cuDNN
# autotuner crash on RTX 4090, mixed precision on for Tensor Core throughput.
tf.config.optimizer.set_jit(False)
tf.keras.mixed_precision.set_global_policy("mixed_float16")

GAF_CHANNELS = len(GAF_CHANNEL_NAMES)
FEATURE_COUNT = len(TACTICAL_FEATURE_NAMES)
SEQUENCE_CHANNELS = len(SEQUENCE_CHANNEL_NAMES)
MAX_INDEX_MEMBERSHIPS = 12
NUM_CLASSES = len(CLASS_NAMES)
WINDOW_SIZE_DEFAULT = 60

FEATURES = {
    "gaf": tf.io.FixedLenFeature([], tf.string),
    "tactical": tf.io.FixedLenFeature([FEATURE_COUNT], tf.float32),
    "sequence": tf.io.FixedLenFeature([WINDOW_SIZE_DEFAULT * SEQUENCE_CHANNELS], tf.float32),
    "label": tf.io.FixedLenFeature([], tf.int64),
    "pattern": tf.io.FixedLenFeature([], tf.int64),
    "symbol_id": tf.io.FixedLenFeature([], tf.int64),
    "exchange_id": tf.io.FixedLenFeature([], tf.int64),
    "sector_id": tf.io.FixedLenFeature([], tf.int64),
    "industry_id": tf.io.FixedLenFeature([], tf.int64),
    "subindustry_id": tf.io.FixedLenFeature([], tf.int64),
    "asset_type_id": tf.io.FixedLenFeature([], tf.int64),
    "market_cap_bucket": tf.io.FixedLenFeature([], tf.int64),
    "index_ids": tf.io.FixedLenFeature([MAX_INDEX_MEMBERSHIPS], tf.int64),
    "window_end_unix": tf.io.FixedLenFeature([], tf.int64),
}


def parse_record(serialized: tf.Tensor, window_size: int = 60):
    record = tf.io.parse_single_example(serialized, FEATURES)
    image = tf.io.parse_tensor(record["gaf"], out_type=tf.float16)
    image = tf.ensure_shape(tf.cast(image, tf.float32), (GAF_CHANNELS, window_size, window_size))
    inputs = {
        "image": tf.transpose(image, (1, 2, 0)),
        "tactical": record["tactical"],
        "sequence": tf.reshape(record["sequence"], (window_size, SEQUENCE_CHANNELS)),
        "pattern": tf.expand_dims(tf.cast(record["pattern"], tf.int32), axis=-1),
        "index_ids": tf.cast(record["index_ids"], tf.int32),
    }
    for name in ("symbol_id", "exchange_id", "sector_id", "industry_id",
                 "subindustry_id", "asset_type_id", "market_cap_bucket"):
        inputs[name] = tf.expand_dims(tf.cast(record[name], tf.int32), axis=-1)
    return inputs, tf.cast(record["label"], tf.int32)


def shard_paths(root: Path, timeframe: str, split: str) -> list[str]:
    return sorted(str(path) for path in root.glob(f"timeframe={timeframe}/**/split={split}/*.tfrecord.gz"))


def estimate_cache_bytes(files: list[str]) -> int:
    """Rough decompressed size of a split, from its gzipped shards.

    Used only to decide whether an in-memory cache is safe. Deliberately
    pessimistic: guessing low here means an out-of-memory kill hours into a run,
    while guessing high costs nothing but a fallback to the disk cache.
    """
    compressed = sum(os.path.getsize(path) for path in files if os.path.exists(path))
    # GAF images are float32 in [-1, 1]; gzip manages roughly 2x on that kind of
    # data, so the decompressed form is about double. Parsed tensors carry a
    # little more overhead again, hence 2.5.
    return int(compressed * 2.5)


def dataset(root: Path, timeframe: str, split: str, training: bool, batch_size: int,
            window_size: int, cache: str = "off", cache_dir: Path | None = None,
            cache_limit_bytes: int = 0) -> tf.data.Dataset:
    files = shard_paths(root, timeframe, split)
    if not files:
        raise ValueError(f"no {split} shards for timeframe {timeframe} under {root}")
    data = tf.data.TFRecordDataset(files, compression_type="GZIP",
                                   num_parallel_reads=tf.data.AUTOTUNE)
    data = data.map(lambda raw: parse_record(raw, window_size),
                    num_parallel_calls=tf.data.AUTOTUNE)

    # Caching goes HERE -- after parsing, before shuffling.
    #
    # After parsing, because decompressing gzip and rebuilding tensors is the
    # expensive part and it produces identical output every epoch. Without a
    # cache that work is repeated once per epoch: twenty epochs, twenty
    # decompressions of the same bytes. On a fast GPU this is the bottleneck --
    # a 227k-parameter model has no business taking 121 ms per step.
    #
    # Before shuffling, because caching a shuffled stream would freeze one
    # ordering and replay it for every epoch, silently cancelling
    # reshuffle_each_iteration and making the model see the same batch
    # composition twenty times.
    if cache != "off":
        estimated = estimate_cache_bytes(files)
        if cache == "memory" and cache_limit_bytes and estimated > cache_limit_bytes:
            print(f"  cache: {split} needs ~{estimated / 1024 ** 3:.1f} GB, over the "
                  f"{cache_limit_bytes / 1024 ** 3:.1f} GB limit - using disk instead")
            cache = "disk"
        if cache == "memory":
            print(f"  cache: {split} in memory (~{estimated / 1024 ** 3:.1f} GB)")
            data = data.cache()
        elif cache == "disk" and cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            path = cache_dir / f"{timeframe}-{split}.cache"
            print(f"  cache: {split} on disk at {path}")
            data = data.cache(str(path))

    if training:
        # Shuffling within TRAIN only. The split itself is chronological, so
        # this reorders examples the model has already been allowed to see and
        # cannot move future data into the past.
        data = data.shuffle(10_000, seed=42, reshuffle_each_iteration=True)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_label_counts(root: Path, timeframe: str) -> Counter:
    """Label histogram of the TRAIN split.

    One pass, reused for two purposes -- the class weights and the
    sufficient-data guard. Counting twice would mean decompressing the whole
    train split twice before a single training step, which on a large company is
    minutes of pure waste.
    """
    files = shard_paths(root, timeframe, "train")
    counts: Counter = Counter()
    if not files:
        return counts
    data = tf.data.TFRecordDataset(files, compression_type="GZIP",
                                   num_parallel_reads=tf.data.AUTOTUNE)
    for record in data.map(lambda raw: tf.io.parse_single_example(
            raw, {"label": tf.io.FixedLenFeature([], tf.int64)})).as_numpy_iterator():
        counts[int(record["label"])] += 1
    return counts


def weights_from_counts(counts: Counter) -> dict[int, float]:
    """Inverse-frequency weights from TRAIN counts only.

    Deliberately not from the full dataset: weights derived from validation or
    test would leak their class balance into training, which is a subtle way of
    telling the model about data it should not have seen.
    """
    total = sum(counts.values())
    if total == 0:
        return {index: 1.0 for index in range(NUM_CLASSES)}
    return {
        index: (total / (NUM_CLASSES * counts[index])) if counts.get(index) else 1.0
        for index in range(NUM_CLASSES)
    }


# Below this many training windows, a model is not worth building.
#
# The number comes from a measured failure rather than a rule of thumb. 3MINDIA
# at 1h had roughly 2,400 training windows and 162 test windows; the resulting
# model predicted BEARISH for all 162 and scored macro F1 0.0922 against a
# trivial baseline of 0.2711 -- worse than always guessing the majority class.
# It was saved and logged as a success.
#
# This architecture carries a multi-channel GAF CNN, a recurrent branch and six
# embedding tables. A few thousand examples cannot constrain it, and what comes
# out is not a weak model but a meaningless one. Producing nothing is the honest
# outcome, and it is also far cheaper.
MIN_TRAIN_WINDOWS = 5000

# A class the model never sees in training it can never predict sensibly, and
# with two of three classes essentially absent the task is no longer the one
# being measured.
MIN_CLASS_WINDOWS = 100


@tf.keras.utils.register_keras_serializable()
class FocalLoss(tf.keras.losses.Loss):
    """Sparse categorical focal loss with per-class weights.

    Focal loss down-weights examples the model already gets right, so training
    keeps attending to the rare directional cases instead of perfecting the
    dominant neutral class. Class weights alone rebalance the classes but not
    the easy/hard split within them, which is why both are used.
    """

    def __init__(self, gamma: float = 2.0, weights: dict[int, float] | None = None,
                 name: str = "focal_loss", **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.weights = weights or {}
        table = [float(self.weights.get(index, 1.0)) for index in range(NUM_CLASSES)]
        # A VARIABLE, not a constant: DEFA rewrites these between epochs. A
        # constant would be baked into the graph and any update silently
        # ignored -- the failure would look like DEFA running but doing nothing.
        self._weight_tensor = tf.Variable(table, dtype=tf.float32, trainable=False,
                                          name="focal_class_weights")

    def set_class_weights(self, values) -> None:
        self._weight_tensor.assign(tf.constant(list(values), dtype=tf.float32))

    def current_class_weights(self) -> list[float]:
        return [float(value) for value in self._weight_tensor.numpy()]

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.cast(y_pred, tf.float32)
        # Clip before log: a probability of exactly zero yields -inf and takes
        # the whole step with it under mixed precision.
        probabilities = tf.clip_by_value(y_pred, 1e-7, 1.0)
        # one_hot + reduce_sum rather than tf.gather(..., batch_dims=1): the
        # gather form requires indices of rank batch_dims+1, and a rank-1 label
        # tensor raises at graph construction. This form is unambiguous.
        one_hot = tf.one_hot(y_true, NUM_CLASSES, dtype=tf.float32)
        true_probability = tf.reduce_sum(probabilities * one_hot, axis=-1)
        weight = tf.gather(self._weight_tensor, y_true)
        return -weight * tf.pow(1.0 - true_probability, self.gamma) * tf.math.log(true_probability)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"gamma": self.gamma,
                       "weights": {str(key): value for key, value in self.weights.items()}})
        return config

    @classmethod
    def from_config(cls, config: dict) -> "FocalLoss":
        weights = {int(key): float(value) for key, value in (config.pop("weights", {}) or {}).items()}
        return cls(weights=weights, **config)


@tf.keras.utils.register_keras_serializable()
class HashedEmbedding(tf.keras.layers.Layer):
    """Embedding with the index folded into a right-sized table.

    The builder hashes every category into 8191 buckets via blake2b, so a
    sector -- of which there are 13 -- arrives as an arbitrary integer up to
    8191. The model then allocated an 8192-row table for it. Across symbol,
    exchange, sector, industry, sub-industry, asset type and index membership
    that was roughly 450k of the model's 670k parameters, nearly all of them
    rows that no sample ever touches.

    Unused rows are not free. They receive no gradient, so they stay at their
    random initialisation and add nothing -- but they inflate the optimiser
    state and, more importantly, the parameter count that regularisation and
    model-selection intuition are calibrated against.

    Folding with modulo keeps the existing TFRecords valid (no rebuild) while
    sizing the table to the real cardinality. Collisions are possible; with 13
    sectors in 128 buckets the probability that any two collide is under 8%,
    and a collision merely ties two categories together rather than corrupting
    anything.
    """

    def __init__(self, buckets: int, dimensions: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.buckets = buckets
        self.dimensions = dimensions

    def build(self, input_shape):
        self.embedding = tf.keras.layers.Embedding(self.buckets, self.dimensions)
        super().build(input_shape)

    def call(self, inputs):
        return self.embedding(tf.math.floormod(tf.cast(inputs, tf.int32), self.buckets))

    def get_config(self):
        config = super().get_config()
        config.update({"buckets": self.buckets, "dimensions": self.dimensions})
        return config


@tf.keras.utils.register_keras_serializable()
class PositionalBias(tf.keras.layers.Layer):
    """A learned value per (row, column) of the feature map.

    A convolution is translation-equivariant: it produces the same response
    wherever a pattern appears. For a GAF that is wrong. Position i,j in the
    matrix is the correlation between bar i and bar j, so the bottom-right
    corner means "the last few bars" and the top-left means "the start of the
    window". A breakout forming now and one that formed an hour ago are
    different events, and a plain CNN cannot tell them apart.

    Adding a learned bias per position lets the network attach meaning to
    where in the window something happened.
    """

    def build(self, input_shape):
        height, width, channels = input_shape[1], input_shape[2], input_shape[3]
        self.bias = self.add_weight(
            name="positional_bias", shape=(1, height, width, channels),
            initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        return inputs + tf.cast(self.bias, inputs.dtype)


@tf.keras.utils.register_keras_serializable()
class SpatialAttentionPool(tf.keras.layers.Layer):
    """Pool a feature map by learned attention over positions.

    Replaces GlobalAveragePooling2D, which was the prime suspect for Branch A
    behaving like a coin flip. Averaging a 60x60 GAF into one number per channel
    discards WHERE every correlation occurred -- the only thing the encoding
    exists to preserve. After that pooling the network sees roughly "average
    correlation intensity", which is nearly the same for a window that broke out
    at the end and one that broke out at the start.

    Attention pooling learns which positions matter and takes a weighted sum,
    so the model can concentrate on the recent corner of the matrix if that is
    where the signal is. It also produces inspectable weights, which is the
    first half of AHFE.
    """

    def build(self, input_shape):
        self.score = tf.keras.layers.Conv2D(1, 1, name="attention_score")
        super().build(input_shape)

    def call(self, inputs):
        scores = self.score(inputs)                          # (B, H, W, 1)
        shape = tf.shape(scores)
        flat = tf.reshape(scores, (shape[0], -1))
        # Softmax in float32: with mixed precision a float16 softmax over 225+
        # positions loses resolution between similar scores.
        weights = tf.nn.softmax(tf.cast(flat, tf.float32), axis=-1)
        weights = tf.cast(tf.reshape(weights, shape), inputs.dtype)
        return tf.reduce_sum(inputs * weights, axis=[1, 2])   # (B, C)


@tf.keras.utils.register_keras_serializable()
class BalancedAccuracy(tf.keras.metrics.Metric):
    """Mean per-class recall, computed inside the training loop.

    Needed because accuracy and loss are both unusable for model selection here.
    Accuracy is maximised by predicting NEUTRAL always. And under DEFA the loss
    WEIGHTS change every epoch, so val_loss measures a different function each
    time and cannot be compared across epochs -- monitoring it selected the
    collapsed epoch-1 model over a balanced epoch-3 one.

    This metric depends only on predictions and labels, so it stays comparable
    however the loss is reweighted.
    """

    def __init__(self, name: str = "balanced_accuracy", **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.correct = self.add_weight(name="correct", shape=(NUM_CLASSES,),
                                       initializer="zeros")
        self.total = self.add_weight(name="total", shape=(NUM_CLASSES,),
                                     initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        predicted = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
        one_hot = tf.one_hot(y_true, NUM_CLASSES, dtype=self.dtype)
        hits = tf.cast(tf.equal(y_true, predicted), self.dtype)
        self.correct.assign_add(tf.reduce_sum(one_hot * tf.expand_dims(hits, -1), axis=0))
        self.total.assign_add(tf.reduce_sum(one_hot, axis=0))

    def result(self):
        # Classes absent from a batch contribute nothing rather than a zero,
        # which would drag the mean down for a reason unrelated to the model.
        present = tf.cast(tf.greater(self.total, 0), self.dtype)
        recall = tf.math.divide_no_nan(self.correct, self.total)
        return tf.math.divide_no_nan(tf.reduce_sum(recall * present),
                                     tf.reduce_sum(present))

    def reset_state(self):
        self.correct.assign(tf.zeros((NUM_CLASSES,)))
        self.total.assign(tf.zeros((NUM_CLASSES,)))


@tf.keras.utils.register_keras_serializable()
class MacroF1(tf.keras.metrics.Metric):
    """Mean per-class F1 -- the metric that cannot be gamed here.

    Balanced accuracy (mean recall) turned out to be gameable: predicting
    BULLISH for two thirds of the test set produced recall 0.975 on that class
    and lifted balanced accuracy to 0.479, while precision was 0.237 and BEARISH
    was never predicted at all. Recall alone rewards spraying.

    F1 requires precision as well, so a class predicted everywhere scores badly,
    and a class never predicted scores zero. A model has to be right about all
    three to score well, which is what model selection should be optimising.
    """

    def __init__(self, name: str = "macro_f1", **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.true_positive = self.add_weight(name="tp", shape=(NUM_CLASSES,), initializer="zeros")
        self.predicted = self.add_weight(name="pp", shape=(NUM_CLASSES,), initializer="zeros")
        self.actual = self.add_weight(name="ap", shape=(NUM_CLASSES,), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        predicted = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
        true_hot = tf.one_hot(y_true, NUM_CLASSES, dtype=self.dtype)
        predicted_hot = tf.one_hot(predicted, NUM_CLASSES, dtype=self.dtype)
        self.true_positive.assign_add(tf.reduce_sum(true_hot * predicted_hot, axis=0))
        self.predicted.assign_add(tf.reduce_sum(predicted_hot, axis=0))
        self.actual.assign_add(tf.reduce_sum(true_hot, axis=0))

    def result(self):
        precision = tf.math.divide_no_nan(self.true_positive, self.predicted)
        recall = tf.math.divide_no_nan(self.true_positive, self.actual)
        f1 = tf.math.divide_no_nan(2.0 * precision * recall, precision + recall)
        present = tf.cast(tf.greater(self.actual, 0), self.dtype)
        return tf.math.divide_no_nan(tf.reduce_sum(f1 * present), tf.reduce_sum(present))

    def reset_state(self):
        for variable in (self.true_positive, self.predicted, self.actual):
            variable.assign(tf.zeros((NUM_CLASSES,)))


@tf.keras.utils.register_keras_serializable()
class TemporalAttention(tf.keras.layers.Layer):
    """Attention over time steps -- the AHFE half of HCLA.

    A GRU's final state compresses 60 bars into one vector, weighting every bar
    by however far it is from the end. That is the wrong prior here: the bar
    that matters might be the volume spike 40 bars ago, not the last one.
    Attention lets the model choose, and the weights are readable afterwards,
    so a prediction can be traced to the bars that drove it.
    """

    def build(self, input_shape):
        self.score = tf.keras.layers.Dense(1, name="temporal_score")
        super().build(input_shape)

    def call(self, inputs):
        scores = self.score(inputs)                                # (B, T, 1)
        # float32 softmax: over 60 steps a float16 softmax loses resolution
        # between similar scores under mixed precision.
        weights = tf.nn.softmax(tf.cast(scores, tf.float32), axis=1)
        weights = tf.cast(weights, inputs.dtype)
        return tf.reduce_sum(inputs * weights, axis=1)             # (B, C)


@tf.keras.utils.register_keras_serializable()
class ChannelAttention(tf.keras.layers.Layer):
    """Squeeze-and-excite over the 6 GAF channels -- the other half of AHFE.

    The channels carry different things: price return, relative volume, RSI.
    Their usefulness is not constant -- volume matters at a breakout, RSI at a
    reversal. This learns a per-sample gate so the network can attend to the
    channel that is informative for THIS window rather than weighting all six
    equally for every sample.
    """

    def __init__(self, reduction: int = 2, **kwargs) -> None:
        super().__init__(**kwargs)
        self.reduction = reduction

    def build(self, input_shape):
        channels = int(input_shape[-1])
        self.squeeze = tf.keras.layers.GlobalAveragePooling2D()
        self.reduce = tf.keras.layers.Dense(max(1, channels // self.reduction), activation="relu")
        self.expand = tf.keras.layers.Dense(channels, activation="sigmoid")
        super().build(input_shape)

    def call(self, inputs):
        gate = self.expand(self.reduce(self.squeeze(inputs)))
        return inputs * tf.reshape(gate, (-1, 1, 1, tf.shape(inputs)[-1]))

    def get_config(self):
        config = super().get_config()
        config.update({"reduction": self.reduction})
        return config


@tf.keras.utils.register_keras_serializable()
class SafeIndexPool(tf.keras.layers.Layer):
    """Mean-pool real index memberships; an empty list pools to zero."""

    def call(self, inputs):
        index_ids, embedding = inputs
        mask = tf.expand_dims(tf.cast(tf.not_equal(index_ids, 0), embedding.dtype), axis=-1)
        total = tf.reduce_sum(embedding * mask, axis=1)
        count = tf.maximum(tf.reduce_sum(mask, axis=1), tf.ones_like(total[:, :1]))
        return total / count


def build_model(window_size: int, weights: dict[int, float], learning_rate: float,
                head: str = "attention") -> tf.keras.Model:
    image = tf.keras.Input(shape=(window_size, window_size, GAF_CHANNELS), name="image")
    # Channel attention before the convolutions, so gating acts on the raw
    # six channels where they still mean "return", "volume", "RSI" -- after a
    # conv layer they are mixed and the gate is no longer interpretable.
    x = ChannelAttention(name="channel_attention")(image)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)

    if head == "gap":
        # The original head, kept so the change can be measured rather than
        # assumed. Comparing against a remembered number is not a comparison.
        image_features = tf.keras.layers.GlobalAveragePooling2D()(x)
    else:
        x = PositionalBias(name="positional_bias")(x)
        attended = SpatialAttentionPool(name="spatial_attention")(x)
        # Max pooling alongside attention: attention answers "where does the
        # model choose to look", max answers "what is the strongest response
        # anywhere". They fail in different ways, and concatenating costs
        # little.
        strongest = tf.keras.layers.GlobalMaxPooling2D()(x)
        image_features = tf.keras.layers.Concatenate(name="image_features")([attended, strongest])

    # ── recurrent stream (the "L" and second "A" of HCLA) ──────────────────
    # The CNN reads correlation STRUCTURE; the GRU reads ORDER. A GAF is not
    # invertible, so the ordered series genuinely is extra information rather
    # than a re-encoding of the image.
    sequence = tf.keras.Input(shape=(window_size, SEQUENCE_CHANNELS), name="sequence")
    s = tf.keras.layers.LayerNormalization()(sequence)
    s = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(48, return_sequences=True), name="bigru")(s)
    sequence_features = TemporalAttention(name="temporal_attention")(s)

    tactical = tf.keras.Input(shape=(FEATURE_COUNT,), name="tactical")
    # Normalising inside the graph keeps the scaler with the model, so serving
    # cannot drift from training by using a different scaler file.
    tactical_features_dense = tf.keras.layers.LayerNormalization()(tactical)
    tactical_features_dense = tf.keras.layers.Dense(64, activation="relu")(tactical_features_dense)

    inputs = [image, sequence, tactical]
    features = [image_features, sequence_features, tactical_features_dense]

    # Table sizes now reflect real cardinality, not the hash range.
    #   symbol      519 in the universe        -> 1024 buckets
    #   exchange    NSE/BSE                    -> 32
    #   sector      13 distinct                -> 128
    #   industry    23 distinct                -> 128
    #   sub-industry                           -> 256
    #   asset type  1 (EQUITY)                 -> 8
    for name, buckets, dimensions in (("symbol_id", 1024, 12), ("exchange_id", 32, 3),
                                      ("sector_id", 128, 6), ("industry_id", 128, 6),
                                      ("subindustry_id", 256, 6), ("asset_type_id", 8, 2),
                                      ("market_cap_bucket", 5, 3), ("pattern", 6, 4)):
        item = tf.keras.Input(shape=(1,), dtype="int32", name=name)
        embedding = HashedEmbedding(buckets, dimensions, name=f"{name}_embedding")(item)
        inputs.append(item)
        features.append(tf.keras.layers.Flatten()(embedding))

    index_ids = tf.keras.Input(shape=(MAX_INDEX_MEMBERSHIPS,), dtype="int32", name="index_ids")
    # index_ids are raw database identifiers, not hashes -- there are 59 indices
    # in index_master, so 8192 rows were pure waste here.
    index_embedding = HashedEmbedding(256, 8, name="index_embedding")(index_ids)
    inputs.append(index_ids)
    features.append(SafeIndexPool(name="safe_index_pool")([index_ids, index_embedding]))

    merged = tf.keras.layers.Concatenate()(features)
    merged = tf.keras.layers.Dense(128, activation="relu")(merged)
    merged = tf.keras.layers.Dropout(0.3)(merged)
    merged = tf.keras.layers.Dense(64, activation="relu")(merged)
    merged = tf.keras.layers.Dropout(0.2)(merged)
    output = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax",
                                   dtype="float32", name="direction")(merged)

    model = tf.keras.Model(inputs, output, name=f"branch_a_phase1_{head}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=FocalLoss(gamma=2.0, weights=weights),
        # Balanced accuracy matters more than raw accuracy under imbalance, so
        # per-class recall is tracked alongside it.
        metrics=["accuracy", BalancedAccuracy(), MacroF1()],
        jit_compile=False,
    )
    return model


class DynamicErrorFeedback(tf.keras.callbacks.Callback):
    """DEFA: reweight classes each epoch from measured validation recall.

    Static inverse-frequency weights are set once from class counts and then
    never respond to what the model is actually getting wrong. On this data that
    showed up plainly: BEARISH was over-predicted (recall 0.71, precision 0.26)
    while BULLISH was barely predicted at all (recall 0.06) -- the fixed weights
    could not tell the two situations apart because both classes were equally
    rare.

    After each epoch this measures per-class recall on validation and moves the
    weights toward the classes being missed.

    Two deliberate limits:

    * `smoothing` blends with the previous weights, so one noisy epoch cannot
      swing training. Without it the weights oscillate and the model chases
      whichever class it just failed on.
    * weights are clipped to [min_weight, max_weight]. Unbounded feedback on a
      class the model never gets right grows without limit and eventually
      swamps the loss with a single class.

    Adjustments are recorded per epoch so the trajectory is auditable rather
    than a black box.
    """

    def __init__(self, loss: "FocalLoss", validation, log_path: Path,
                 smoothing: float = 0.85, min_weight: float = 0.4,
                 max_weight: float = 3.0, target_recall: float = 0.5,
                 recall_memory: float = 0.6) -> None:
        super().__init__()
        self.loss = loss
        self.validation = validation
        self.log_path = log_path
        # Damped hard from the first version (0.5 / [0.25, 6.0]). Those settings
        # oscillated: BEARISH recall by epoch went 0.001, 0.495, 0.000, 0.928,
        # 0.025, 0.940 -- the weights overshot every epoch and the model simply
        # swapped which minority class it predicted, never learning both.
        self.smoothing = smoothing
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.target_recall = target_recall
        # Recall is itself smoothed across epochs before it drives anything.
        # A single epoch's recall is a noisy estimate, and feeding raw noise
        # into a controller is what produced the oscillation.
        self.recall_memory = recall_memory
        self.smoothed_recall = None
        self.history: list[dict] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        import numpy as np

        # One pass over validation, not one call per batch. This runs after
        # EVERY epoch, so the per-batch version was multiplying its overhead by
        # the epoch count -- the most expensive avoidable cost in a training run.
        predicted = np.argmax(self.model.predict(self.validation, verbose=0), axis=1)
        actual = np.concatenate([labels.numpy() for _, labels in self.validation])
        hits = (actual.astype(int) == predicted.astype(int))

        correct = np.zeros(NUM_CLASSES, dtype=np.int64)
        total = np.zeros(NUM_CLASSES, dtype=np.int64)
        np.add.at(total, actual.astype(int), 1)
        np.add.at(correct, actual[hits].astype(int), 1)

        # A class with no validation examples keeps its weight; inventing a
        # recall for it would be feedback from nothing.
        recall = np.where(total > 0, correct / np.maximum(total, 1), self.target_recall)

        # Exponential average of recall across epochs, so the controller reacts
        # to a trend rather than to one epoch's noise.
        if self.smoothed_recall is None:
            self.smoothed_recall = recall
        else:
            self.smoothed_recall = (self.recall_memory * self.smoothed_recall
                                    + (1 - self.recall_memory) * recall)
        effective = self.smoothed_recall
        current = np.array(self.loss.current_class_weights(), dtype=np.float64)

        # Missing a class raises its weight, over-serving it lowers it. The
        # ratio is bounded tightly (0.8-1.25 per epoch) so no single update can
        # move a weight far; sustained error still moves it, just gradually.
        adjustment = np.clip(self.target_recall / np.maximum(effective, 0.05), 0.8, 1.25)
        updated = np.clip(
            self.smoothing * current + (1 - self.smoothing) * (current * adjustment),
            self.min_weight, self.max_weight)

        self.loss.set_class_weights(updated)
        entry = {
            "epoch": epoch + 1,
            "recall": {CLASS_NAMES[i]: round(float(recall[i]), 4) for i in range(NUM_CLASSES)},
            "smoothed_recall": {CLASS_NAMES[i]: round(float(effective[i]), 4)
                                for i in range(NUM_CLASSES)},
            "weights": {CLASS_NAMES[i]: round(float(updated[i]), 4) for i in range(NUM_CLASSES)},
        }
        self.history.append(entry)
        print("  DEFA " + "  ".join(
            f"{CLASS_NAMES[i]} recall={recall[i]:.3f} w={updated[i]:.2f}"
            for i in range(NUM_CLASSES)))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")


class Progress(tf.keras.callbacks.Callback):
    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "completed_epochs": epoch + 1, "status": "running", "metrics": logs or {},
        }, indent=2), encoding="utf-8")
        os.replace(temporary, self.path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="branch_a_phase1")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--timeframe", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=0,
                        help="Epochs without validation improvement before stopping. "
                             "0 (default) disables early stopping and runs the full "
                             "--epochs; the BEST epoch is still what gets saved and "
                             "evaluated, so running longer cannot hurt the result.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--defa", action="store_true",
                        help="Dynamic Error Feedback Adjustment: reweight classes each "
                             "epoch from measured validation recall instead of fixing "
                             "the weights once from class counts.")
    parser.add_argument("--cache", choices=("off", "memory", "disk"), default="off",
                        help="Cache the parsed dataset so epochs 2..N skip gzip "
                             "decompression and record parsing. On a fast GPU that work "
                             "is the bottleneck, not the maths. 'memory' is fastest and "
                             "needs RAM proportional to the split; 'disk' writes "
                             "decompressed records beside the model and still beats "
                             "re-decompressing every epoch. Default off, because the "
                             "right choice depends entirely on the machine.")
    parser.add_argument("--cache-limit-gb", type=float, default=24.0,
                        help="Above this estimated size, --cache memory falls back to "
                             "disk rather than risking an out-of-memory kill hours in.")
    parser.add_argument("--min-train-windows", type=int, default=MIN_TRAIN_WINDOWS,
                        help="Refuse to train below this many training windows. The "
                             "default is set from a measured failure, not a rule of "
                             "thumb; 0 disables the check.")
    parser.add_argument("--head", choices=("attention", "gap"), default="attention",
                        help="Image pooling head. 'attention' keeps positional "
                             "information; 'gap' is the original global average pool, "
                             "kept for comparison.")
    args = parser.parse_args()

    root = args.data_dir or Path("artifacts") / args.experiment / "tfrecords"
    # The head is part of the filename so two heads can be trained side by side
    # in one experiment folder without overwriting each other's checkpoints.
    suffix = "" if args.head == "attention" else f"-{args.head}"
    output = args.output or (artifacts_root() / args.experiment / "models" /
                             f"{args.timeframe}{suffix}.keras")
    # Not a bare mkdir. `branch-a/artifacts` is a WSL symlink on this project,
    # which Windows can see but not follow, and mkdir(exist_ok=True) forgives
    # only an existing DIRECTORY -- so from Windows this raised WinError 183
    # with a message mentioning neither WSL nor symlinks.
    try:
        ensure_directory(output.parent)
    except NotADirectoryError as error:
        print(f"cannot write models:\n\n{error}")
        raise SystemExit(2) from error

    # Cache files go beside the model, not in /tmp: inside a container /tmp is on
    # the image's writable layer, which is both size-limited and destroyed with
    # the container. The artifacts folder is a host mount with real space.
    # Keyed on the MODEL FILENAME, not the timeframe. Every company writes into
    # the same models folder, so `.cache/15m` would be the same path for all 523
    # of them -- and with parallel training two companies would read each other's
    # cached data, training each on the wrong company's windows with no error
    # raised. output.stem is `AXISBANK_15m`, which is unique.
    cache_dir = output.parent / ".cache" / output.stem
    cache_limit = int(args.cache_limit_gb * 1024 ** 3)

    checkpoint = output.with_name(output.stem + ".checkpoint.keras")
    progress_path = output.with_name(output.stem + ".progress.json")

    # EVERY per-run artefact is keyed on output.stem, for the same reason the
    # cache above is.
    #
    # These three were previously named `{timeframe}{suffix}-...`, which is not
    # unique: every company in a grid run writes into one models folder, so all
    # 519 of them wrote to `3m-report.json`. Each overwrote the last, and a run
    # producing 3,100 models would have finished with SIX report files -- five
    # hundred results destroyed as they were produced, discovered only at the
    # end. The history CSV was worse still: it opens in append mode, so the
    # companies' epoch logs interleaved into one file with no symbol column to
    # tell them apart afterwards.
    #
    # The comparison ACROSS symbols and timeframes is the entire reason for
    # running a grid, so losing it silently is the most expensive failure this
    # module can have.
    # When --output is supplied by train_all it is already `SYMBOL_frame.keras`
    # and carries no head marker, so the suffix is appended here rather than
    # assumed to be in the stem. Two heads for one company then stay separate.
    stem = output.stem if output.stem.endswith(suffix) else output.stem + suffix
    report_path = output.with_name(stem + "-report.json")
    history_path = output.with_name(stem + "-history.csv")
    defa_path = output.with_name(stem + "-defa.json")
    state = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    completed = int(state.get("completed_epochs", 0))
    if state.get("status") == "complete" and output.exists():
        print(f"already complete: {output}")
        return

    counts = train_label_counts(root, args.timeframe)
    train_windows = sum(counts.values())

    # The sufficient-data check runs BEFORE the model is built, so a hopeless
    # (symbol, timeframe) pair costs one pass over its shards rather than a full
    # training run plus a saved model that looks like every other saved model.
    #
    # It writes a progress file and exits 0 rather than raising. train_all treats
    # a non-zero exit as a failure worth reporting and retrying; this is not a
    # failure, it is a correct decision not to train, and it must not be retried
    # on every resume.
    # --min-train-windows 0 turns the whole check off, class floor included.
    # Half-disabling it would be a trap: someone passing 0 to reproduce an old
    # run would still be silently blocked by the class floor.
    starved = ([] if args.min_train_windows <= 0 else
               [CLASS_NAMES[index] for index in range(NUM_CLASSES)
                if counts.get(index, 0) < MIN_CLASS_WINDOWS])
    if train_windows < args.min_train_windows or starved:
        reason = (f"{train_windows} training windows, below the "
                  f"{args.min_train_windows} floor"
                  if train_windows < args.min_train_windows else
                  f"too few examples of {', '.join(starved)} "
                  f"(under {MIN_CLASS_WINDOWS} each)")
        print(f"SKIPPED {output.stem}: {reason}")
        print("  A model trained on this would be arbitrary, not merely weak. "
              "Nothing was saved.")
        progress_path.write_text(json.dumps({
            "completed_epochs": 0,
            "status": "skipped-insufficient-data",
            "reason": reason,
            "train_windows": train_windows,
            "class_counts": {CLASS_NAMES[index]: counts.get(index, 0)
                             for index in range(NUM_CLASSES)},
        }, indent=2), encoding="utf-8")
        return

    weights = weights_from_counts(counts)
    print({"train_windows": train_windows,
           "class_weights": {CLASS_NAMES[index]: round(value, 3)
                             for index, value in weights.items()}})

    model = (tf.keras.models.load_model(checkpoint) if checkpoint.exists()
             else build_model(args.window_size, weights, args.learning_rate, args.head))
    print({"head": args.head, "parameters": model.count_params()})

    # Early stopping is opt-out rather than fixed: on a plateau it saves half an
    # hour, but when comparing runs it can end them at different epochs, which
    # makes the comparison harder to read. patience=0 disables it.
    # Select on BALANCED ACCURACY, not loss.
    #
    # Two reasons, both observed rather than theoretical. Under DEFA the loss
    # weights change every epoch, so val_loss compares different functions and
    # is meaningless across epochs. And val_loss selected an all-NEUTRAL model
    # over one with ~0.46 recall on every class, because predicting the majority
    # everywhere genuinely does produce a low weighted loss.
    # Macro F1, not balanced accuracy: the previous run selected a model with
    # BULLISH recall 0.975 / precision 0.237 and BEARISH never predicted,
    # because mean recall rewards predicting one class everywhere.
    monitor, mode = "val_macro_f1", "max"
    # Two checkpoints with different jobs, which is what makes running the full
    # --epochs safe:
    #
    #   `checkpoint` saves EVERY epoch and is what a resumed run picks up. It
    #     must be the latest state, not the best, or resuming would silently
    #     rewind training.
    #   `best_path` saves only the best epoch by val_macro_f1 and is what gets
    #     evaluated. Without it, training for 20 epochs would end on whatever
    #     the last epoch happened to be -- typically the most overfit one.
    best_path = output.with_name(output.stem + ".best.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(checkpoint, save_best_only=False),
        tf.keras.callbacks.ModelCheckpoint(best_path, monitor=monitor, mode=mode,
                                           save_best_only=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode=mode,
                                             factor=0.5, patience=3),
        tf.keras.callbacks.CSVLogger(str(history_path), append=True),
        Progress(progress_path),
    ]
    if args.patience > 0:
        callbacks.insert(1, tf.keras.callbacks.EarlyStopping(
            monitor=monitor, mode=mode, patience=args.patience,
            restore_best_weights=True))

    if args.defa:
        # DEFA needs the loss object it will mutate, so it is attached after
        # compile rather than constructed with the model.
        loss_object = model.loss
        if isinstance(loss_object, FocalLoss):
            callbacks.append(DynamicErrorFeedback(
                loss_object,
                dataset(root, args.timeframe, "validation", False,
                        args.batch_size, args.window_size),
                defa_path))
        else:
            print("DEFA skipped: the loaded model was not compiled with FocalLoss.")

    if completed < args.epochs:
        model.fit(
            # Train and validation are cached; both are re-read every epoch.
            dataset(root, args.timeframe, "train", True, args.batch_size,
                    args.window_size, args.cache, cache_dir, cache_limit),
            validation_data=dataset(root, args.timeframe, "validation", False,
                                    args.batch_size, args.window_size,
                                    args.cache, cache_dir, cache_limit),
            initial_epoch=completed, epochs=args.epochs,
            callbacks=callbacks,
        )

    # Evaluate the BEST epoch, not the last. With early stopping disabled the
    # final epoch is usually the most overfit one, so reporting it would make a
    # longer run look worse than a shorter one purely through where it stopped.
    if best_path.exists():
        model = tf.keras.models.load_model(best_path)
        print(f"evaluating best epoch from {best_path.name}")

    # Test is read ONCE, so caching it would pay the write cost for no reuse.
    test_data = dataset(root, args.timeframe, "test", False, args.batch_size, args.window_size)
    results = model.evaluate(test_data, return_dict=True)
    model.save(output)

    # Per-class behaviour, not just headline accuracy. Under imbalance a model
    # can post a good accuracy while never predicting a directional class at
    # all, and the confusion matrix is the only place that shows up.
    report = per_class_report(model, test_data)
    baseline = majority_baseline(root.parent / "diagnostics", args.timeframe)

    summary = {
        "experiment": args.experiment,
        # The symbol is recorded EXPLICITLY rather than left to be recovered from
        # the filename. Reports are read back by collect_results across thousands
        # of files, and a row that cannot say which company it describes is not
        # worth having.
        "symbol": output.stem.rsplit("_", 1)[0] if "_" in output.stem else output.stem,
        "model": output.stem,
        "timeframe": args.timeframe,
        "train_windows": train_windows,
        "test_loss": float(results.get("loss", 0.0)),
        "test_accuracy": float(results.get("accuracy", 0.0)),
        "majority_baseline_accuracy": baseline,
        "beats_baseline": (None if baseline is None else
                           float(results.get("accuracy", 0.0)) > baseline),
        "class_weights": {CLASS_NAMES[int(key)]: value for key, value in weights.items()},
        **report,
    }
    summary["head"] = args.head
    summary.update(degeneracy(summary))
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    progress_path.write_text(json.dumps({
        "completed_epochs": args.epochs,
        # "complete" means the epochs ran, and says nothing about whether the
        # result is usable. A separate flag carries that, so resume logic and
        # quality assessment stay independent: a degenerate model must not be
        # retrained on every restart (the outcome would be identical), but it
        # must also never be counted as a success.
        "status": "complete",
        "degenerate": summary["degenerate"],
        "degenerate_reasons": summary["degenerate_reasons"],
        "test_metrics": results,
        "class_weights": {str(key): value for key, value in weights.items()},
    }, indent=2), encoding="utf-8")

    # Disk cache files are decompressed copies of the dataset -- larger than the
    # TFRecords they came from. Across 523 companies, leaving them behind would
    # fill the drive and recreate the storage problem --cleanup exists to solve.
    # Removed only after the model is saved and the run recorded complete, so an
    # interrupted run keeps its cache and resumes with it.
    if args.cache == "disk" and cache_dir.exists():
        freed = sum(item.stat().st_size for item in cache_dir.rglob("*") if item.is_file())
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"  cache: removed {freed / 1024 ** 3:.1f} GB of disk cache")

    print_summary(summary)


def per_class_report(model, test_data) -> dict:
    """Confusion matrix and per-class precision/recall on the test split.

    ONE predict call over the whole dataset, not one per batch.

    The previous version looped `model.predict(inputs)` per batch, which pays
    graph-lookup and dispatch overhead on every iteration and produced the flood
    of "local rendezvous recv item cancelled" logs -- each call built and tore
    down its own iterator. On the 3m test split that was 218 separate calls to
    do the work of one.
    """
    import numpy as np

    probabilities = model.predict(test_data, verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    # Labels gathered in one pass over the same dataset. Order is deterministic
    # because the test split is never shuffled -- shuffling here would misalign
    # predictions and labels and silently produce a meaningless matrix.
    actual = np.concatenate([labels.numpy() for _, labels in test_data])

    if len(actual) != len(predicted):
        raise RuntimeError(
            f"label/prediction length mismatch ({len(actual)} vs {len(predicted)}) — "
            "the test dataset must not be shuffled or repeated")

    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    # np.add.at rather than a Python loop: vectorised scatter-add over the
    # whole test set at once.
    np.add.at(matrix, (actual.astype(int), predicted.astype(int)), 1)

    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        true_positive = int(matrix[index, index])
        predicted_total = int(matrix[:, index].sum())
        actual_total = int(matrix[index, :].sum())
        precision = true_positive / predicted_total if predicted_total else 0.0
        recall = true_positive / actual_total if actual_total else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[name] = {
            "support": actual_total, "predicted": predicted_total,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    total = int(matrix.sum())
    # Mean recall across classes. Unlike accuracy this cannot be inflated by
    # always predicting the majority class, so it is the honest headline number
    # for an imbalanced problem.
    balanced = sum(values["recall"] for values in per_class.values()) / NUM_CLASSES
    macro_f1 = sum(values["f1"] for values in per_class.values()) / NUM_CLASSES
    # What always-predicting-the-largest-class would score on macro F1. Balanced
    # accuracy has an obvious 1/3 reference point; macro F1 does not, and
    # without this the number is hard to judge.
    largest = max(per_class.values(), key=lambda values: values["support"])
    share = largest["support"] / total if total else 0.0
    trivial_f1 = (2 * share / (1 + share)) / NUM_CLASSES if share else 0.0
    return {
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_rows": "actual", "confusion_matrix_columns": "predicted",
        "per_class": per_class,
        "balanced_accuracy": round(balanced, 4),
        "macro_f1": round(macro_f1, 4),
        "trivial_macro_f1": round(trivial_f1, 4),
        "test_samples": total,
    }


def degeneracy(summary: dict) -> dict:
    """Decide whether a finished model is usable, and say why not.

    A run that completes its epochs is not thereby a result. 3MINDIA at 1h
    finished 20 epochs, predicted BEARISH for all 162 test cases, scored macro
    F1 0.0922 against a trivial baseline of 0.2711 -- and was written to disk
    with a progress file identical in every respect to a good model's. Across a
    grid of thousands, nothing downstream could tell the two apart.

    Three tests, each catching a failure the others miss:

    * LOST TO TRIVIAL. Scoring below always-predicting-the-majority-class means
      the model has learned less than one line of code would have.
    * DEAD CLASS. A class never predicted at all does not exist as far as the
      model is concerned, so the three-way problem being reported is really a
      two-way one.
    * COLLAPSED. Nearly all predictions on one class. Distinct from a dead
      class: a model can use every class occasionally and still be effectively
      constant, which the macro numbers alone can disguise.

    This does not delete or refuse to save anything. A degenerate model is
    evidence about the data, and the cheapest way to lose that evidence is to
    throw the model away. It simply must never look like a success.
    """
    per_class = summary.get("per_class", {})
    total = int(summary.get("test_samples", 0))
    reasons: list[str] = []

    macro = float(summary.get("macro_f1", 0.0))
    trivial = float(summary.get("trivial_macro_f1", 0.0))
    if trivial and macro <= trivial:
        reasons.append(f"macro F1 {macro:.4f} does not beat the trivial "
                       f"always-majority baseline {trivial:.4f}")

    dead = [name for name, values in per_class.items() if not values.get("predicted")]
    if dead:
        reasons.append(f"never predicts {', '.join(dead)}")

    if total:
        biggest = max(per_class.values(), key=lambda values: values.get("predicted", 0),
                      default={})
        share = biggest.get("predicted", 0) / total
        if share >= 0.98 and len(per_class) > 1:
            name = next(key for key, value in per_class.items() if value is biggest)
            reasons.append(f"{share:.1%} of all predictions are {name}")

    return {"degenerate": bool(reasons), "degenerate_reasons": reasons}


def majority_baseline(diagnostics_dir: Path, timeframe: str) -> float | None:
    """Read the test-split baseline produced before training, if present."""
    path = diagnostics_dir / "dataset-diagnostics.json"
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        for row in report.get("splits", []):
            if row.get("timeframe") == timeframe and row.get("split") == "test":
                return float(row["majority_baseline_accuracy"])
    except Exception:
        return None
    return None


def print_summary(summary: dict) -> None:
    line = "-" * 62
    # The symbol goes in the header. Grid runs print thousands of these blocks
    # into one log, and a header reading only "full / 3m" cannot be matched to
    # the company it describes -- which is how a 45m result gets read as a 1h one.
    who = summary.get("model") or summary.get("symbol") or summary["experiment"]
    print(f"\n{line}\n  {who}  /  {summary['timeframe']}  "
          f"({summary.get('test_samples', 0)} test windows)\n{line}")
    print(f"  test loss            {summary['test_loss']:.4f}")
    print(f"  test accuracy        {summary['test_accuracy']:.4f}")
    print(f"  balanced accuracy    {summary['balanced_accuracy']:.4f}")
    print(f"  macro F1             {summary['macro_f1']:.4f}   "
          f"(always-majority scores {summary['trivial_macro_f1']:.4f})")

    # A collapsed model must never be reported as beating the baseline. When it
    # predicts one class for everything its accuracy EQUALS the baseline, and
    # floating-point noise decided which side of it landed -- the previous run
    # printed "ABOVE baseline" for a model that never predicted two of three
    # classes, directly contradicting the warning printed underneath.
    collapsed = [name for name, values in summary["per_class"].items()
                 if values["predicted"] == 0]
    baseline = summary.get("majority_baseline_accuracy")
    if baseline is None:
        print("  majority baseline    unknown (run diagnostics first)")
    else:
        margin = summary["test_accuracy"] - baseline
        if collapsed:
            verdict = "COLLAPSED onto one class - the margin is meaningless"
        elif margin > 0.005:
            verdict = "ABOVE baseline"
        else:
            verdict = "AT OR BELOW baseline - no useful learning"
        print(f"  majority baseline    {baseline:.4f}   ({margin:+.4f} -> {verdict})")
    # Chance level for three classes. Stated so balanced accuracy has a
    # reference point in the output rather than in someone's memory.
    print(f"  chance level         {1 / NUM_CLASSES:.4f}")

    print(f"\n  {'class':<10}{'support':>9}{'predicted':>11}{'precision':>11}{'recall':>9}{'f1':>8}")
    for name, values in summary["per_class"].items():
        print(f"  {name:<10}{values['support']:>9}{values['predicted']:>11}"
              f"{values['precision']:>11.3f}{values['recall']:>9.3f}{values['f1']:>8.3f}")

    # One unambiguous verdict line, last, so a log skimmed at speed still yields
    # the only conclusion that matters. Previously a collapsed model printed
    # numbers, a warning, and nothing that said "do not use this".
    if summary.get("degenerate"):
        print("\n  VERDICT: UNUSABLE")
        for reason in summary.get("degenerate_reasons", []):
            print(f"    - {reason}")
        print("    The model was saved, but it carries no signal. Check the "
              "training window count and the symbol's liquidity before "
              "reading anything into these numbers.")
    else:
        print("\n  VERDICT: usable - beats the trivial baseline and uses every class")
    print(line)


if __name__ == "__main__":
    main()
