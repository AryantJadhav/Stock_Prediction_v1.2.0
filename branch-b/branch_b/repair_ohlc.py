"""Repair invalid OHLC envelopes in a new, traceable Parquet dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def repair_file(source: Path, destination: Path) -> dict:
    frame = pq.read_table(source).to_pandas()
    for name in ("open", "high", "low", "close"):
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    invalid = ((frame["low"] > frame[["open", "close", "high"]].min(axis=1)) |
               (frame["high"] < frame[["open", "close", "low"]].max(axis=1)))
    frame["is_ohlc_repaired"] = invalid
    if invalid.any():
        frame.loc[invalid, "low"] = np.minimum.reduce([
            frame.loc[invalid, "low"], frame.loc[invalid, "open"], frame.loc[invalid, "close"]
        ])
        frame.loc[invalid, "high"] = np.maximum.reduce([
            frame.loc[invalid, "high"], frame.loc[invalid, "open"], frame.loc[invalid, "close"]
        ])
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), destination, compression="zstd")
    return {
        "table": source.stem,
        "source_rows": int(len(frame)),
        "repaired_rows": int(invalid.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/parquet_stocks_ready"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/parquet_stocks_final"))
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"Output path is not a directory: {args.output_dir}")
    reports = []
    for source in sorted(args.input_dir.glob("*.parquet")):
        destination = args.output_dir / source.name
        report_path = destination.with_suffix(".ohlc_repair.json")
        if destination.exists() and report_path.exists():
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
            continue
        report = repair_file(source, destination)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)
        print(f"{source.stem}: repaired_rows={report['repaired_rows']}")
    if not reports:
        parser.error("No Parquet files found")
    manifest = {
        "input_dir": str(args.input_dir), "output_dir": str(args.output_dir),
        "stock_count": len(reports),
        "source_rows": sum(item["source_rows"] for item in reports),
        "repaired_rows": sum(item["repaired_rows"] for item in reports),
        "stocks_with_repairs": sum(bool(item["repaired_rows"]) for item in reports),
        "reports": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "ohlc_repair_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in manifest if key != "reports"}, indent=2))


if __name__ == "__main__":
    main()
