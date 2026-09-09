"""Build a Branch-B corpus at 15m from the LIVE capture database.

Reads `stock_market_new_data` (1-minute ticks captured live), resamples to 15m
within session boundaries, and writes a corpus in the exact schema Branch B's
predict.py expects.

WHY THIS WORKS HERE, WHEN IT DID NOT FOR BRANCH C. Branch B's encoder is 90
bars. At 15m that is 90 x 15 minutes = 22.5 hours, roughly 3.6 trading sessions.
The live capture holds 8-22 sessions, so the encoder can be filled with REAL
bars -- no zero padding. Branch C's daily encoder wanted 120 sessions and got
8-22, which is why its live predictions were mostly padding.

Static metadata is joined from Branch B's existing daily corpus, and the text
columns are dictionary-encoded with "Unknown" as a valid category, matching what
the training corpora use.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pymysql

AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
META_COLS = ["symbol", "exchange", "sector", "industry", "sub_industry", "market_cap"]
COLUMNS = ["company_id", "date", "open", "high", "low", "close", "volume"] + META_COLS


def read_live(conn, database: str, table: str) -> pd.DataFrame:
    cur = conn.cursor()
    cur.execute(f"SHOW COLUMNS FROM `{database}`.`{table}`")
    cols = {r[0].lower(): r[0] for r in cur.fetchall()}
    date_col = cols.get("date") or cols.get("record_date") or cols.get("timestamp")
    if date_col is None:
        raise ValueError(f"{table}: no date column")
    picked = {}
    for c in ("open", "high", "low", "close", "volume"):
        name = cols.get(c) or cols.get(f"{c}_price")
        if name is None:
            raise ValueError(f"{table}: no column for '{c}'")
        picked[c] = name
    sel = ", ".join(f"`{picked[c]}`" for c in ("open", "high", "low", "close", "volume"))
    cur.execute(f"SELECT `{date_col}`, {sel} FROM `{database}`.`{table}` ORDER BY `{date_col}`")
    frame = pd.DataFrame(cur.fetchall(),
                         columns=["timestamp", "open", "high", "low", "close", "volume"])
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    for c in ("open", "high", "low", "close", "volume"):
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame.dropna().reset_index(drop=True)


def resample_tf(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample within each trading date so no bar spans the overnight gap."""
    f = frame.set_index("timestamp").sort_index()
    days = [g.resample(rule, label="left", closed="left").agg(AGG)
             .dropna(subset=["open", "close"])
            for _, g in f.groupby(f.index.date)]
    if not days:
        return pd.DataFrame(columns=["timestamp", *AGG])
    return pd.concat(days).reset_index().rename(columns={"index": "timestamp"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframe", default="15m",
                    help="one of 3m,5m,15m,45m,1h,1d")
    ap.add_argument("--live-db", default="stock_market_new_data")
    ap.add_argument("--password", default="Madhura@2105")
    ap.add_argument("--daily-corpus", type=Path,
                    default=Path("../branch-b/data/full_daily_corpus.parquet"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-bars", type=int, default=120,
                    help="skip stocks that cannot fill the 90-bar encoder plus horizon")
    ap.add_argument("--out", type=Path,
                    default=None)
    args = ap.parse_args()

    # pandas offset alias for each project timeframe.
    RULES = {"3m": "3min", "5m": "5min", "15m": "15min",
             "45m": "45min", "1h": "60min", "1d": "1D"}
    if args.timeframe not in RULES:
        raise SystemExit(f"unknown timeframe {args.timeframe}; pick one of {sorted(RULES)}")
    rule = RULES[args.timeframe]
    out = args.out or Path(f"../branch-b/data/live_corpus_{args.timeframe}.parquet")

    daily = pd.read_parquet(args.daily_corpus, columns=["company_id"] + META_COLS)
    meta = daily.drop_duplicates("company_id").set_index("company_id")[META_COLS]

    conn = pymysql.connect(host="127.0.0.1", port=3306, user="root",
                           password=args.password)
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s",
                (args.live_db,))
    live_tables = {r[0] for r in cur.fetchall()}
    stocks = sorted(live_tables & set(meta.index))
    if args.limit:
        stocks = stocks[:args.limit]
    print(f"{len(stocks)} stocks present in both the live capture and Branch B metadata",
          flush=True)

    pieces, skipped = [], []
    for i, stock in enumerate(stocks, 1):
        try:
            live = read_live(conn, args.live_db, stock)
            if live.empty:
                skipped.append((stock, "no rows"))
                continue
            bars = resample_tf(live, rule)
            if len(bars) < args.min_bars:
                # Too short to fill the encoder: a prediction here would be
                # padding, not a forecast.
                skipped.append((stock, f"only {len(bars)} 15m bars"))
                continue
            bars = bars.rename(columns={"timestamp": "date"})
            bars["company_id"] = stock
            row = meta.loc[stock]
            for c in META_COLS:
                bars[c] = row[c]
            pieces.append(bars[COLUMNS])
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            skipped.append((stock, f"{type(exc).__name__}: {str(exc)[:60]}"))
        if i % 100 == 0:
            print(f"  {i}/{len(stocks)}  kept {len(pieces)}  skipped {len(skipped)}",
                  flush=True)
    conn.close()

    if not pieces:
        raise SystemExit("no stock had enough live 15m bars")

    corpus = pd.concat(pieces, ignore_index=True)
    corpus["date"] = pd.to_datetime(corpus["date"])
    for c in ("open", "high", "low", "close", "volume", "market_cap"):
        corpus[c] = pd.to_numeric(corpus[c], errors="coerce").astype("float64")
    for c in ["company_id"] + [m for m in META_COLS if m != "market_cap"]:
        corpus[c] = corpus[c].fillna("Unknown").astype("category")
        if "Unknown" not in corpus[c].cat.categories:
            corpus[c] = corpus[c].cat.add_categories(["Unknown"])
    corpus = corpus.sort_values(["company_id", "date"]).reset_index(drop=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(out, index=False)
    per = corpus.groupby("company_id", observed=True).size()
    print(f"\nrows      : {len(corpus):,}")
    print(f"stocks    : {corpus.company_id.nunique()}")
    print(f"range     : {corpus.date.min()} -> {corpus.date.max()}")
    print(f"bars/stock: median {int(per.median())}, min {int(per.min())}")
    print(f"skipped   : {len(skipped)}")
    for s, why in skipped[:5]:
        print(f"    {s}: {why}")
    print(f"written   : {out}")


if __name__ == "__main__":
    main()
