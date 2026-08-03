"""Create a clean per-stock Parquet dataset by excluding incomplete sessions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REQUIRED_COLUMNS = {"date", "open", "high", "low", "close", "volume", "company_id", "symbol"}


def clean_file(source: Path, destination: Path) -> dict:
    frame = pq.read_table(source).to_pandas()
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{source.name} is not a canonical stock file: missing {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame.sort_values("date", kind="stable", inplace=True)
    session = frame["date"].dt.normalize()
    previous = frame["date"].shift()
    same_session = session.eq(session.shift())
    discontinuity = same_session & frame["date"].sub(previous).ne(pd.Timedelta(minutes=1))
    bad_sessions = sorted(session.loc[discontinuity].dt.strftime("%Y-%m-%d").unique().tolist())
    kept = frame.loc[~session.isin(pd.to_datetime(bad_sessions))].copy() if bad_sessions else frame
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(kept, preserve_index=False), destination, compression="zstd")
    return {
        "table": source.stem,
        "source_rows": int(len(frame)),
        "clean_rows": int(len(kept)),
        "dropped_rows": int(len(frame) - len(kept)),
        "dropped_session_count": len(bad_sessions),
        "dropped_sessions": bad_sessions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/parquet_stocks"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/parquet_stocks_clean"))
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
        if destination.exists():
            reports.append(json.loads(destination.with_suffix(".cleaning.json").read_text(encoding="utf-8")))
            continue
        report = clean_file(source, destination)
        destination.with_suffix(".cleaning.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)
        print(f"{source.stem}: dropped_sessions={report['dropped_session_count']}, dropped_rows={report['dropped_rows']}")
    manifest = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "stock_count": len(reports),
        "source_rows": sum(item["source_rows"] for item in reports),
        "clean_rows": sum(item["clean_rows"] for item in reports),
        "dropped_rows": sum(item["dropped_rows"] for item in reports),
        "stocks_with_dropped_sessions": sum(bool(item["dropped_session_count"]) for item in reports),
        "reports": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cleaning_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in manifest if key != "reports"}, indent=2))


if __name__ == "__main__":
    main()
