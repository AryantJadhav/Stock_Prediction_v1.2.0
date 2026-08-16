"""Build the daily-bar corpus from the per-stock minute Parquet export.

Stage 2b of the Branch B pipeline. The minute corpus is ~243M rows and cannot
be held in memory; each stock's daily history is a few thousand rows, so this
streams one stock at a time and accumulates the result.

Why a separate corpus rather than resampling at train time: the resample is
deterministic and slow-ish (it reads every minute bar), so doing it once and
committing the result keeps daily training runs cheap and restartable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .daily import build_daily_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True,
                        help="Per-stock minute Parquet directory (data/parquet_stocks)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination Parquet file for the daily corpus")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if the destination already exists")
    args = parser.parse_args()

    report_path = args.output.with_suffix(".report.json")
    if args.output.exists() and report_path.exists() and not args.force:
        # Same resume contract as the minute exporter: a corpus is only complete
        # once its report is written, so the pair being present means done.
        existing = json.loads(report_path.read_text(encoding="utf-8"))
        print(f"[daily] {args.output.name} already built "
              f"({existing['rows']:,} rows, {existing['companies']} companies) - skipping",
              flush=True)
        print(json.dumps(existing, indent=2))
        return

    report = build_daily_corpus(args.data, args.output)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
