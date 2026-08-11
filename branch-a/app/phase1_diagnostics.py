"""Dataset diagnostics for Phase 1, written before any training starts.

The point is to make a bad dataset visible BEFORE a GPU run, not after. The
previous Branch A result looked "close to random" — but with a fixed threshold
on a one-bar horizon, a near-random score is the expected outcome of the
labelling, not evidence about the model. The majority-class baseline below is
the number that settles that: a model at or below it has learned nothing,
however respectable its accuracy looks in isolation.

Reads the built TFRecords rather than recomputing from MySQL, so what is
reported is exactly what training will consume.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import tensorflow as tf

from .tactical_features import CLASS_NAMES, PATTERN_NAMES

SPLITS = ("train", "validation", "test")

# Only the fields diagnostics needs. Parsing the GAF image here would cost
# minutes per run for information no diagnostic uses.
DIAGNOSTIC_FEATURES = {
    "label": tf.io.FixedLenFeature([], tf.int64),
    "pattern": tf.io.FixedLenFeature([], tf.int64),
    "window_end_unix": tf.io.FixedLenFeature([], tf.int64),
    "forward_return": tf.io.FixedLenFeature([1], tf.float32),
    "label_band": tf.io.FixedLenFeature([1], tf.float32),
    "horizon_bars": tf.io.FixedLenFeature([], tf.int64),
}


def scan_split(root: Path, timeframe: str, split: str) -> dict:
    pattern = f"timeframe={timeframe}/**/split={split}/*.tfrecord.gz"
    files = sorted(str(path) for path in root.glob(pattern))
    if not files:
        return {"timeframe": timeframe, "split": split, "samples": 0}

    data = tf.data.TFRecordDataset(files, compression_type="GZIP",
                                   num_parallel_reads=tf.data.AUTOTUNE)
    data = data.map(lambda raw: tf.io.parse_single_example(raw, DIAGNOSTIC_FEATURES),
                    num_parallel_calls=tf.data.AUTOTUNE)

    labels, patterns = Counter(), Counter()
    earliest = latest = None
    samples = 0
    band_sum = return_sum = 0.0
    horizon = 0

    for record in data.as_numpy_iterator():
        samples += 1
        labels[CLASS_NAMES[int(record["label"])]] += 1
        patterns[PATTERN_NAMES[int(record["pattern"])]] += 1
        stamp = int(record["window_end_unix"])
        earliest = stamp if earliest is None or stamp < earliest else earliest
        latest = stamp if latest is None or stamp > latest else latest
        band_sum += float(record["label_band"][0])
        return_sum += abs(float(record["forward_return"][0]))
        horizon = int(record["horizon_bars"])

    if samples == 0:
        return {"timeframe": timeframe, "split": split, "samples": 0}

    majority = max(labels.values())
    return {
        "timeframe": timeframe,
        "split": split,
        "samples": samples,
        "shards": len(files),
        "horizon_bars": horizon,
        "first_window_end": datetime.fromtimestamp(earliest, timezone.utc).isoformat(),
        "last_window_end": datetime.fromtimestamp(latest, timezone.utc).isoformat(),
        # The number any trained model must beat to have learned anything.
        "majority_class": max(labels, key=labels.get),
        "majority_baseline_accuracy": round(majority / samples, 4),
        "mean_label_band": round(band_sum / samples, 6),
        "mean_abs_forward_return": round(return_sum / samples, 6),
        **{f"label_{name}": labels.get(name, 0) for name in CLASS_NAMES},
        **{f"label_{name}_pct": round(100.0 * labels.get(name, 0) / samples, 2) for name in CLASS_NAMES},
        **{f"pattern_{name}": patterns.get(name, 0) for name in PATTERN_NAMES},
    }


def check(rows: list[dict]) -> list[str]:
    """Problems worth stopping for, stated plainly rather than buried in numbers."""
    warnings: list[str] = []
    by_timeframe: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        if row.get("samples"):
            by_timeframe[row["timeframe"]][row["split"]] = row

    # An empty dataset is the single most important thing to say loudly. Without
    # this the report reads as a clean run -- files written, no warnings -- when
    # in fact nothing was built, which is how an empty build reaches training.
    if not by_timeframe:
        warnings.append(
            "NO DATA: every split is empty. The build produced no records, so there is "
            "nothing to train on. Check the build output for a 'skipped' symbol -- a "
            "MySQL connection failure is reported there and does not stop this report "
            "from being written."
        )
        return warnings

    for timeframe, splits in by_timeframe.items():
        for split, row in splits.items():
            share = row["majority_baseline_accuracy"]
            if share > 0.80:
                warnings.append(
                    f"{timeframe}/{split}: {row['majority_class']} is {share:.0%} of samples. "
                    "Class weights alone may not fix this; consider a smaller k so the "
                    "neutral band narrows."
                )
            if row["samples"] < 1000:
                warnings.append(f"{timeframe}/{split}: only {row['samples']} samples — too few to judge a model.")

        train, test = splits.get("train"), splits.get("test")
        if train and test and train["last_window_end"] > test["first_window_end"]:
            # Would mean future data reached training. Chronological splitting is
            # the one property that cannot be fixed after the fact.
            warnings.append(
                f"{timeframe}: TRAIN extends to {train['last_window_end']} but TEST starts at "
                f"{test['first_window_end']} — splits overlap in time, results would be invalid."
            )
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="branch_a_phase1")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Defaults to artifacts/<experiment>/tfrecords")
    parser.add_argument("--timeframes", default="3m,5m,15m,45m,1h,1d")
    parser.add_argument("--output", type=Path, default=None,
                        help="Defaults to artifacts/<experiment>/diagnostics")
    args = parser.parse_args()

    root = args.data_dir or Path("artifacts") / args.experiment / "tfrecords"
    output = args.output or Path("artifacts") / args.experiment / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for timeframe in [item.strip() for item in args.timeframes.split(",") if item.strip()]:
        for split in SPLITS:
            row = scan_split(root, timeframe, split)
            rows.append(row)
            print(row)

    if rows:
        columns = sorted({key for row in rows for key in row})
        # timeframe/split/samples first: the three anyone reads before the rest.
        for name in ("samples", "split", "timeframe"):
            if name in columns:
                columns.remove(name)
                columns.insert(0, name)
        with (output / "dataset-diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    warnings = check(rows)
    report = {
        "experiment": args.experiment,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(root),
        "total_samples": sum(row.get("samples", 0) for row in rows),
        "splits": rows,
        "warnings": warnings,
    }
    (output / "dataset-diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nwrote {output / 'dataset-diagnostics.csv'}")
    print(f"wrote {output / 'dataset-diagnostics.json'}")
    if warnings:
        print("\nWARNINGS:")
        for warning in warnings:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()
