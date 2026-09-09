"""Build Branch-B-format corpora at every timeframe, in parallel.

Replaces the single-threaded sizing script. Two changes matter at full scale:

PARALLEL. Stocks are independent, so they are processed across a worker pool.
The work is pandas reshaping and parquet I/O, not GPU, so the useful setting is
roughly the core count.

STREAMING. The earlier version concatenated every stock in memory before
writing. At 3m that is 83.8M rows across 13 columns -- comfortably over 10 GB,
and pointless when the output is a single parquet file that can be written
incrementally. Row groups are appended per stock, so peak memory stays at one
stock regardless of timeframe size.

Source bars come from Branch C's already-resampled data. Both branches resample
the same MySQL export with the same session rule, and Branch C's copy is
verified bar-for-bar against Branch B's daily corpus (529/529 stocks, 679,676
dates), so they agree by construction. Static per-company metadata is joined
from Branch B's existing daily corpus.

Branch B's own data is READ ONLY; new files are written alongside it.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ["company_id", "date", "open", "high", "low", "close", "volume",
           "symbol", "exchange", "sector", "industry", "sub_industry", "market_cap"]
META_COLS = ["symbol", "exchange", "sector", "industry", "sub_industry", "market_cap"]

# An EXPLICIT schema, because the source files are not internally consistent:
# `volume` is int64 for some stocks and double for others, which makes
# ParquetWriter reject the second stock it sees. Casting every stock to one
# schema is the fix; letting pyarrow infer per stock is what broke.
# Text columns are DICTIONARY-encoded. Stored as plain strings, the 3m corpus
# (83.8M rows x 6 text columns) exhausted 61 GB of RAM while merely being read
# -- the process was OOM-killed before training began. There are only 529
# distinct values per column, so dictionary encoding replaces each string with a
# small integer code and cuts the in-memory footprint by well over an order of
# magnitude. pandas reads these back as `category`, which the downstream code
# handles unchanged.
_DICT = pa.dictionary(pa.int32(), pa.string())

SCHEMA = pa.schema([
    ("company_id", _DICT),
    ("date", pa.timestamp("us")),
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("volume", pa.float64()),
    ("symbol", _DICT),
    ("exchange", _DICT),
    ("sector", _DICT),
    ("industry", _DICT),
    ("sub_industry", _DICT),
    ("market_cap", pa.float64()),
])


def build_one(path_str: str, meta_row: dict) -> pd.DataFrame | None:
    """Reshape one stock's bars into Branch B's corpus schema."""
    path = Path(path_str)
    bars = pd.read_parquet(path, columns=["timestamp", "open", "high", "low",
                                          "close", "volume"])
    if bars.empty:
        return None
    bars = bars.rename(columns={"timestamp": "date"})
    bars["company_id"] = path.stem
    for c, v in meta_row.items():
        bars[c] = v
    bars["date"] = pd.to_datetime(bars["date"])
    bars = bars.sort_values("date")[COLUMNS]
    for c in ("open", "high", "low", "close", "volume", "market_cap"):
        bars[c] = pd.to_numeric(bars[c], errors="coerce").astype("float64")
    for c in ("company_id", "symbol", "exchange", "sector", "industry", "sub_industry"):
        # Fill first, then categorise, and make sure "Unknown" is a VALID
        # category even where it is unused. Branch B's pipeline calls
        # fillna("Unknown") on these columns, and pandas refuses to set a value
        # that is not already in a Categorical's category list -- so encoding
        # them without this raises TypeError at training time.
        bars[c] = bars[c].fillna("Unknown").astype("category")
        if "Unknown" not in bars[c].cat.categories:
            bars[c] = bars[c].cat.add_categories(["Unknown"])
    return bars


def build_timeframe(timeframe, source, meta, out_path, workers, limit=None):
    files = sorted((source / timeframe).glob("*.parquet"))
    if limit:
        files = files[:limit]
    jobs = [(str(p), meta.loc[p.stem].to_dict())
            for p in files if p.stem in meta.index]
    skipped = len(files) - len(jobs)

    started, rows, written = time.time(), 0, 0
    writer = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(build_one, p, m): p for p, m in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                frame = fut.result()
                if frame is None or frame.empty:
                    continue
                table = pa.Table.from_pandas(frame, schema=SCHEMA,
                                             preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out_path, SCHEMA, compression="snappy")
                writer.write_table(table)
                rows += len(frame)
                written += 1
                if i % 100 == 0:
                    el = time.time() - started
                    print(f"    {i}/{len(jobs)}  rows {rows:,}  "
                          f"eta {(len(jobs)-i)*el/i:.0f}s", flush=True)
    finally:
        if writer is not None:
            writer.close()
    return {"timeframe": timeframe, "stocks": written, "rows": rows,
            "skipped": skipped, "seconds": round(time.time() - started, 1),
            "size_mb": round(out_path.stat().st_size / 1e6, 1) if out_path.exists() else 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframes", default="3m,5m,15m,45m,1h,1d")
    ap.add_argument("--source", type=Path, default=Path("data"))
    ap.add_argument("--daily-corpus", type=Path,
                    default=Path("../branch-b/data/full_daily_corpus.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("../branch-b/data"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    daily = pd.read_parquet(args.daily_corpus, columns=["company_id"] + META_COLS)
    meta = daily.drop_duplicates("company_id").set_index("company_id")[META_COLS]
    print(f"metadata for {len(meta)} companies | {args.workers} workers\n", flush=True)

    results = []
    for tf in [t.strip() for t in args.timeframes.split(",") if t.strip()]:
        out = args.out_dir / f"corpus_{tf}.parquet"
        print(f"=== {tf} -> {out.name} ===", flush=True)
        res = build_timeframe(tf, args.source, meta, out, args.workers, args.limit)
        results.append(res)
        print(f"    done: {res['rows']:,} rows, {res['stocks']} stocks, "
              f"{res['size_mb']} MB, {res['seconds']}s\n", flush=True)

    print("=" * 70)
    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))
    print("=" * 70)
    print(f"total rows: {summary.rows.sum():,}   total size: {summary.size_mb.sum():.0f} MB")


if __name__ == "__main__":
    main()
