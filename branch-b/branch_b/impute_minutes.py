"""Impute internal missing minute bars without changing source Parquet files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def impute_file(source: Path, destination: Path) -> dict:
    frame = pq.read_table(source).to_pandas()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame.sort_values("date", kind="stable", inplace=True)
    frame.reset_index(drop=True, inplace=True)
    frame["is_imputed"] = False
    next_date = frame["date"].shift(-1)
    same_session = frame["date"].dt.normalize().eq(next_date.dt.normalize())
    gap_minutes = (next_date - frame["date"]).dt.total_seconds().div(60)
    gap_indices = frame.index[same_session & gap_minutes.gt(1)].tolist()
    additions = []
    imputed_sessions = set()
    for index in gap_indices:
        gap = int(gap_minutes.loc[index]) - 1
        previous = frame.loc[index]
        following = frame.loc[index + 1]
        price = (float(previous["close"]) + float(following["open"])) / 2
        volume = (float(previous["volume"]) + float(following["volume"])) / 2
        inserted = pd.DataFrame([previous.to_dict()] * gap)
        inserted["date"] = pd.date_range(previous["date"] + pd.Timedelta(minutes=1), periods=gap, freq="min")
        for column in ("open", "high", "low", "close"):
            inserted[column] = price
        inserted["volume"] = volume
        inserted["is_imputed"] = True
        additions.append(inserted)
        imputed_sessions.add(previous["date"].strftime("%Y-%m-%d"))
    result = pd.concat([frame, *additions], ignore_index=True, copy=False) if additions else frame
    result.sort_values("date", kind="stable", inplace=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(result, preserve_index=False), destination, compression="zstd")
    return {
        "table": source.stem,
        "source_rows": int(len(frame)),
        "output_rows": int(len(result)),
        "imputed_rows": int(result["is_imputed"].sum()),
        "imputed_session_count": len(imputed_sessions),
        "imputed_sessions": sorted(imputed_sessions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/parquet_stocks"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/parquet_stocks_imputed"))
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        parser.error(f"Output path is not a directory: {args.output_dir}")
    files = sorted(args.input_dir.glob("*.parquet"))
    if not files:
        parser.error("No Parquet files found")
    reports = []
    for source in files:
        destination = args.output_dir / source.name
        report_path = destination.with_suffix(".imputation.json")
        if destination.exists() and report_path.exists():
            reports.append(json.loads(report_path.read_text(encoding="utf-8")))
            continue
        report = impute_file(source, destination)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)
        print(f"{source.stem}: imputed_rows={report['imputed_rows']}")
    manifest = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "stock_count": len(reports),
        "source_rows": sum(item["source_rows"] for item in reports),
        "output_rows": sum(item["output_rows"] for item in reports),
        "imputed_rows": sum(item["imputed_rows"] for item in reports),
        "stocks_with_imputation": sum(bool(item["imputed_rows"]) for item in reports),
        "reports": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "imputation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in manifest if key != "reports"}, indent=2))


if __name__ == "__main__":
    main()
