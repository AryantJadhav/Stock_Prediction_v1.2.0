"""Create an as-of-safe Parquet dataset with no future-dated rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def filter_file(source: Path, destination: Path, cutoff: pd.Timestamp) -> dict:
    frame = pq.read_table(source).to_pandas()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    kept = frame.loc[frame["date"] <= cutoff].copy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(kept, preserve_index=False), destination, compression="zstd")
    return {
        "table": source.stem,
        "source_rows": int(len(frame)),
        "kept_rows": int(len(kept)),
        "future_rows_removed": int(len(frame) - len(kept)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/parquet_stocks_imputed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/parquet_stocks_ready"))
    parser.add_argument("--as-of", required=True, help="Inclusive YYYY-MM-DD cutoff")
    args = parser.parse_args()
    cutoff = pd.Timestamp(args.as_of) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"Output path is not a directory: {args.output_dir}")
    reports = []
    for source in sorted(args.input_dir.glob("*.parquet")):
        destination = args.output_dir / source.name
        report_path = destination.with_suffix(".cutoff.json")
        if destination.exists() and report_path.exists():
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
            continue
        report = filter_file(source, destination, cutoff)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)
        print(f"{source.stem}: future_rows_removed={report['future_rows_removed']}")
    if not reports:
        parser.error("No Parquet files found")
    manifest = {
        "input_dir": str(args.input_dir), "output_dir": str(args.output_dir), "as_of": args.as_of,
        "stock_count": len(reports),
        "source_rows": sum(item["source_rows"] for item in reports),
        "kept_rows": sum(item["kept_rows"] for item in reports),
        "future_rows_removed": sum(item["future_rows_removed"] for item in reports),
        "reports": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cutoff_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in manifest if key != "reports"}, indent=2))


if __name__ == "__main__":
    main()
