"""Build a Branch-B-format corpus at an intraday timeframe.

PURPOSE. Branch B is daily-only. Before committing days of server time to
rebuilding it across six timeframes, we need one measured number: how long does
its TFT take per epoch at intraday volume? This produces the corpus for that
measurement.

It reuses Branch C's already-resampled bars rather than re-deriving them from
the 1-minute source. Both branches resample the same MySQL export with the same
session-boundary rule, and Branch C's copy is verified bar-for-bar against
Branch B's daily corpus (529/529 stocks, 679,676 dates), so the two are
consistent by construction.

Static metadata (symbol, exchange, sector, industry, market_cap) is joined from
Branch B's existing daily corpus, since it is per-company and timeframe
independent.

Branch B is read only; output goes to a new file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--source", type=Path, default=Path("data"),
                    help="Branch C data root holding <timeframe>/<stock>.parquet")
    ap.add_argument("--daily-corpus", type=Path,
                    default=Path("../branch-b/data/full_daily_corpus.parquet"),
                    help="read only -- supplies static per-company metadata")
    ap.add_argument("--limit", type=int, default=None, help="first N stocks (for sizing runs)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or Path(f"../branch-b/data/corpus_{args.timeframe}.parquet")

    meta_cols = ["company_id", "symbol", "exchange", "sector",
                 "industry", "sub_industry", "market_cap"]
    daily = pd.read_parquet(args.daily_corpus, columns=meta_cols)
    meta = daily.drop_duplicates("company_id").set_index("company_id")
    print(f"metadata for {len(meta)} companies", flush=True)

    files = sorted((args.source / args.timeframe).glob("*.parquet"))
    if args.limit:
        files = files[:args.limit]
    print(f"building {args.timeframe} corpus from {len(files)} stocks", flush=True)

    pieces, skipped = [], []
    for i, path in enumerate(files, 1):
        stock = path.stem
        if stock not in meta.index:
            skipped.append((stock, "no metadata in daily corpus"))
            continue
        bars = pd.read_parquet(path, columns=["timestamp", "open", "high", "low",
                                              "close", "volume"])
        if bars.empty:
            skipped.append((stock, "no rows"))
            continue
        bars = bars.rename(columns={"timestamp": "date"})
        bars["company_id"] = stock
        row = meta.loc[stock]
        for c in ("symbol", "exchange", "sector", "industry", "sub_industry", "market_cap"):
            bars[c] = row[c]
        pieces.append(bars)
        if i % 100 == 0:
            print(f"  {i}/{len(files)}  rows so far {sum(len(p) for p in pieces):,}",
                  flush=True)

    if not pieces:
        raise SystemExit("no usable stocks")
    corpus = pd.concat(pieces, ignore_index=True)
    corpus["date"] = pd.to_datetime(corpus["date"])
    corpus = corpus.sort_values(["company_id", "date"]).reset_index(drop=True)
    corpus = corpus[["company_id", "date", "open", "high", "low", "close", "volume",
                     "symbol", "exchange", "sector", "industry", "sub_industry",
                     "market_cap"]]

    out.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(out, index=False)
    print(f"\nrows      : {len(corpus):,}")
    print(f"companies : {corpus.company_id.nunique()}")
    print(f"range     : {corpus.date.min()} -> {corpus.date.max()}")
    print(f"bars/stock: {len(corpus) // max(1, corpus.company_id.nunique()):,} median")
    if skipped:
        print(f"skipped   : {len(skipped)}  e.g. {skipped[:3]}")
    print(f"written   : {out}  ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
