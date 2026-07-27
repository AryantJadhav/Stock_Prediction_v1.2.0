"""Export one real GAF TFRecord input as a PNG preview."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/tfrecords-contextual"))
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", default="3m")
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    shards = sorted((args.data_dir / f"timeframe={args.timeframe}" / f"symbol={args.symbol.upper()}" / f"split={args.split}").glob("*.tfrecord.gz"))
    if not shards:
        raise SystemExit("No matching TFRecord shard was found.")
    raw = next(iter(tf.data.TFRecordDataset([str(path) for path in shards], compression_type="GZIP")))
    feature = tf.io.parse_single_example(raw, {"gaf": tf.io.FixedLenFeature([], tf.string)})
    gaf = tf.io.parse_tensor(feature["gaf"], out_type=tf.float16).numpy().astype(np.float32)

    # Red = GASF, blue = GADF, green = their midpoint. Values are mapped from [-1, 1] to [0, 255].
    red = (gaf[0] + 1.0) * 127.5
    green = ((gaf[0] + gaf[1] + 2.0) / 4.0) * 255.0
    blue = (gaf[1] + 1.0) * 127.5
    image = np.clip(np.stack((red, green, blue), axis=-1), 0, 255).astype(np.uint8)
    image = tf.image.resize(image, (600, 600), method="nearest").numpy().astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tf.io.write_file(str(args.output), tf.io.encode_png(image))
    print({"symbol": args.symbol.upper(), "timeframe": args.timeframe, "gaf_shape": tuple(gaf.shape), "output": str(args.output)})


if __name__ == "__main__":
    main()
