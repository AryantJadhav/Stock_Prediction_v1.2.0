"""Run Branch C across every stock in the live database and rank them.

This is the live path at full width: for each stock present in BOTH the live
capture and the historical database, build 7 timeframes from live ticks,
normalise against that stock's own training history, run the transductive LSTM,
and rank the universe by predicted 5-day relative move.

Ranking is the output Branch C is meant to contribute -- a cross-sectional
ordering, not a point forecast per name.

COVERAGE IS REPORTED PER STOCK AND IS NOT COSMETIC. The daily encoder wants 120
trading days; the live capture holds 8-18. Those windows are zero-padded, so a
low-coverage row is a pipeline result, not a forecast. The summary prints the
distribution so the reader cannot miss it.

Stocks without a usable normalisation reference are SKIPPED and counted, never
run on raw prices -- unnormalised input produces a plausible-looking number from
a scale the model has never seen.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymysql
import torch

from branch_c.config import TIMEFRAMES, load_config
from branch_c.data.features import (apply_normalization, compute_features,
                                    fit_normalization, get_feature_columns)
from branch_c.models.tlstm import MultiTimeframeTLSTM

RULES = {"1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min",
         "45m": "45min", "1h": "60min", "1d": "1D"}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
CLASSES = ("DOWN", "NO_TRADE", "UP")


def read_table(conn, database: str, table: str, since=None) -> pd.DataFrame:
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
    where = f" WHERE `{date_col}` <= '{since}'" if since else ""
    cur.execute(f"SELECT `{date_col}`, {sel} FROM `{database}`.`{table}`{where} "
                f"ORDER BY `{date_col}`")
    frame = pd.DataFrame(cur.fetchall(),
                         columns=["timestamp", "open", "high", "low", "close", "volume"])
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    for c in ("open", "high", "low", "close", "volume"):
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame.dropna().reset_index(drop=True)


def resample(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    f = frame.set_index("timestamp").sort_index()
    days = [g.resample(rule, label="left", closed="left").agg(AGG).dropna(subset=["open", "close"])
            for _, g in f.groupby(f.index.date)]
    if not days:
        return pd.DataFrame(columns=["timestamp", *AGG])
    return pd.concat(days).reset_index().rename(columns={"index": "timestamp"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="models/branch_c_v3_weighted.ckpt")
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--live-db", default="stock_market_new_data")
    ap.add_argument("--hist-db", default="stock_data")
    ap.add_argument("--password", default="Madhura@2105")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("production/live_predictions.parquet"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    feature_cols = get_feature_columns(cfg.features)
    seq_lens = cfg.sequences.as_dict()
    train_end = pd.Timestamp(cfg.splits.train_end)

    conn = pymysql.connect(host="127.0.0.1", port=3306, user="root", password=args.password)
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s",
                (args.live_db,))
    live_tables = {r[0] for r in cur.fetchall()}
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s",
                (args.hist_db,))
    stocks = sorted(live_tables & {r[0] for r in cur.fetchall()})
    if args.limit:
        stocks = stocks[:args.limit]
    print(f"universe: {len(stocks)} stocks present in both databases", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTimeframeTLSTM(cfg.model).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)))
    model.eval()
    print(f"model   : {Path(args.checkpoint).name} epoch {ckpt.get('epoch')} on {device}\n",
          flush=True)

    rows, skipped = [], []
    started = time.time()
    for i, stock in enumerate(stocks, 1):
        try:
            live = read_table(conn, args.live_db, stock)
            if len(live) < 100:
                skipped.append((stock, f"only {len(live)} live rows"))
                continue
            hist = read_table(conn, args.hist_db, stock, since=train_end)
            if len(hist) <= 50:
                # Never run unnormalised: the model would see a scale it has
                # never been trained on and still return a plausible number.
                skipped.append((stock, f"no normalisation reference ({len(hist)} rows)"))
                continue

            tensors, assessment, real_bars, want_bars, day_cov = {}, [], 0, 0, 0.0
            for tf in TIMEFRAMES:
                feats = compute_features(resample(live.copy(), RULES[tf]), cfg.features)
                hist_feats = compute_features(resample(hist.copy(), RULES[tf]), cfg.features)
                if len(hist_feats) > 20:
                    feats = apply_normalization(
                        feats, feature_cols, fit_normalization(hist_feats, feature_cols))
                want = seq_lens[tf]
                arr = feats[feature_cols].values.astype(np.float32)
                real = min(len(arr), want)
                window = arr[-want:] if len(arr) >= want else np.concatenate(
                    [np.zeros((want - len(arr), len(feature_cols)), dtype=np.float32), arr])
                window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
                tensors[f"x_{tf}"] = torch.from_numpy(window).float().unsqueeze(0).to(device)
                assessment.append(window[-1])
                real_bars += real
                want_bars += want
                if tf == "1d":
                    day_cov = 100.0 * real / want
            tensors["assessment_features"] = torch.from_numpy(
                np.nan_to_num(np.concatenate(assessment))).float().unsqueeze(0).to(device)

            with torch.no_grad():
                out = model(tensors)
            probs = torch.softmax(out["direction_logits"].squeeze(0).cpu(), dim=-1).numpy()
            rows.append({
                "company_id": stock,
                "as_of": live.timestamp.max(),
                "sessions": int(live.timestamp.dt.normalize().nunique()),
                "predicted_return_5d": float(out["return_pred"].squeeze().cpu()),
                "predicted_direction": CLASSES[int(np.argmax(probs))],
                "p_down": float(probs[0]), "p_no_trade": float(probs[1]), "p_up": float(probs[2]),
                "memory_similarity": float(out["memory_similarity_score"].squeeze().cpu()),
                "coverage_overall_pct": 100.0 * real_bars / want_bars,
                "coverage_daily_pct": day_cov,
            })
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            skipped.append((stock, f"{type(exc).__name__}: {str(exc)[:70]}"))

        if i % 50 == 0:
            rate = (time.time() - started) / i
            print(f"  {i}/{len(stocks)}  ok={len(rows)} skipped={len(skipped)}  "
                  f"eta {(len(stocks)-i)*rate/60:.0f} min", flush=True)
    conn.close()

    if not rows:
        raise SystemExit("no stocks produced a prediction")

    df = pd.DataFrame(rows)
    df["rank"] = df["predicted_return_5d"].rank(ascending=False).astype(int)
    df["percentile"] = df["predicted_return_5d"].rank(pct=True)
    df = df.sort_values("predicted_return_5d", ascending=False).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    bar = "=" * 72
    print("\n" + bar)
    print(f"  BRANCH C LIVE RUN   {len(df)} stocks   as of {df.as_of.max()}")
    print(bar)
    print("\n  TOP 10 (most positive predicted 5-day move)")
    print("  rank  stock            pred      dir        P(dir)   1d-cov")
    for _, r in df.head(10).iterrows():
        p = max(r.p_down, r.p_no_trade, r.p_up)
        print(f"  {r['rank']:>4}  {r.company_id:<15} {r.predicted_return_5d:+8.4f}  "
              f"{r.predicted_direction:<9} {p:6.3f}   {r.coverage_daily_pct:5.1f}%")
    print("\n  BOTTOM 10")
    for _, r in df.tail(10).iterrows():
        p = max(r.p_down, r.p_no_trade, r.p_up)
        print(f"  {r['rank']:>4}  {r.company_id:<15} {r.predicted_return_5d:+8.4f}  "
              f"{r.predicted_direction:<9} {p:6.3f}   {r.coverage_daily_pct:5.1f}%")

    print("\n  DIRECTION MIX")
    for c in CLASSES:
        n = int((df.predicted_direction == c).sum())
        print(f"    {c:<9} {n:>4}  {100*n/len(df):5.1f}%")

    print("\n  INPUT COVERAGE  (this is the caveat, not a footnote)")
    print(f"    overall  median {df.coverage_overall_pct.median():5.1f}%   "
          f"min {df.coverage_overall_pct.min():5.1f}%   max {df.coverage_overall_pct.max():5.1f}%")
    print(f"    DAILY    median {df.coverage_daily_pct.median():5.1f}%   "
          f"min {df.coverage_daily_pct.min():5.1f}%   max {df.coverage_daily_pct.max():5.1f}%")
    print(f"    The daily encoder wants {seq_lens['1d']} trading days. The live capture has "
          f"{int(df.sessions.median())} (median).")
    print("    Rankings below that coverage are a working pipeline, not a tradeable signal.")

    if skipped:
        print(f"\n  SKIPPED {len(skipped)} stocks (never run unnormalised):")
        for s, why in skipped[:8]:
            print(f"    {s:<16} {why}")
        if len(skipped) > 8:
            print(f"    ... and {len(skipped)-8} more")
    print(f"\n  written -> {args.out}")


if __name__ == "__main__":
    main()
