"""Rebuild named stocks from MySQL with BOTH data rules applied.

Re-extracts from source rather than patching the exported parquet, because the
defect being fixed is a bar that was DELETED at extraction time -- it cannot be
recovered from a file that never contained it.

Two rules, both reused from Branch B so a single implementation governs both
branches:
  resolve_duplicate_bars  -- collapse the twice-ingested 2025-01-02/2026-01-02
                             sessions, keeping the coherent copy
  repair_ohlc_envelope    -- widen low/high to contain open/close on near-miss
                             bars (raises beyond tolerance)
"""
from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import pandas as pd
import pymysql

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "branch-b"))
for _name in ("pytorch_forecasting", "pytorch_forecasting.data", "torch",
              "lightning", "lightning.pytorch", "sklearn", "sklearn.preprocessing"):
    if _name not in sys.modules:
        _stub = types.ModuleType(_name)
        _stub.__spec__ = None
        for _attr in ("TimeSeriesDataSet", "GroupNormalizer", "NaNLabelEncoder",
                      "TemporalFusionTransformer"):
            setattr(_stub, _attr, type(_attr, (), {}))
        sys.modules[_name] = _stub

from branch_b.data import repair_ohlc_envelope, resolve_duplicate_bars  # noqa: E402

TIMEFRAMES = {"3m": "3min", "5m": "5min", "15m": "15min",
              "45m": "45min", "1h": "60min", "1d": "1D"}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last",
       "volume": "sum", "company_id": "first"}
OHLC_TOLERANCE = 0.02


def resample(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    frame = frame.set_index("timestamp").sort_index()
    days = [g.resample(rule, label="left", closed="left").agg(AGG).dropna(subset=["open", "close"])
            for _, g in frame.groupby(frame.index.date)]
    if not days:
        return pd.DataFrame(columns=["timestamp", *AGG])
    return pd.concat(days).reset_index().rename(columns={"index": "timestamp"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stocks", type=Path, required=True,
                    help="text file, one table name per line")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--password", default="Madhura@2105")
    args = ap.parse_args()

    names = [s.strip() for s in args.stocks.read_text().split() if s.strip()]
    print(f"rebuilding {len(names)} stocks from MySQL ...", flush=True)

    conn = pymysql.connect(host="127.0.0.1", port=3306, user="root",
                           password=args.password, database="stock_data")
    cur = conn.cursor()

    done, failed = 0, []
    for name in names:
        # Column names are not uniform across tables -- some carry record_date /
        # open_price etc. The original extract detects this per table; not doing
        # the same here is what aborted the first run mid-way.
        cur.execute(f"DESCRIBE `{name}`")
        cols = {c[0] for c in cur.fetchall()}
        date_col = "record_date" if "record_date" in cols else "date"
        pick = {c: (f"{c}_price" if f"{c}_price" in cols else c)
                for c in ("open", "high", "low", "close")}
        missing = {date_col, *pick.values(), "volume"} - cols
        if missing:
            failed.append((name, f"missing columns {sorted(missing)}"))
            continue

        select = ", ".join(f"`{c}`" for c in
                           [date_col, pick["open"], pick["high"], pick["low"],
                            pick["close"], "volume"])
        cur.execute(f"SELECT {select} FROM `{name}` ORDER BY `{date_col}`")
        df = pd.DataFrame(cur.fetchall(),
                          columns=["date", "open", "high", "low", "close", "volume"])
        df["company_id"] = name
        df["date"] = pd.to_datetime(df["date"])
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        before = len(df)
        df = df.dropna()

        try:
            df, dup_report = resolve_duplicate_bars(df)
            df, ohlc_report = repair_ohlc_envelope(df, OHLC_TOLERANCE)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            failed.append((name, f"{type(exc).__name__}: {exc}"))
            continue

        df = df.rename(columns={"date": "timestamp"}).sort_values("timestamp")
        df.to_parquet(args.data_dir / "1m" / f"{name}.parquet", index=False)
        for tf, rule in TIMEFRAMES.items():
            resample(df.copy(), rule).to_parquet(args.data_dir / tf / f"{name}.parquet", index=False)

        done += 1
        if done % 10 == 0 or done == len(names):
            print(f"  [{done}/{len(names)}] {name}: {before:,} -> {len(df):,} bars, "
                  f"ohlc_repaired={ohlc_report.get('repaired_bars', 0)}", flush=True)

    conn.close()
    print(f"\nrebuilt {done} stocks across 7 timeframes")
    if failed:
        print(f"FAILED {len(failed)}:")
        for fname, why in failed:
            print(f"    {fname}: {why}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
