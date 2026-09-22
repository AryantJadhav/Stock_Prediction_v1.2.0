"""Live-market simulation across the whole universe, exported to Excel.

Runs the same walk-forward as live_backtest_excel.py -- anchors through each
session, predictions from data available at that moment, realised outcomes
looked up afterwards -- but across every stock present in both the live capture
and the historical database, and aggregates the result.

WHY AT SCALE. Two stocks agreed that the model does not beat a do-nothing
baseline, but two stocks is an anecdote. Across ~500 the question becomes
answerable: does it beat the baseline anywhere, on any horizon, or not at all.

THE BASELINE IS THE POINT. At a 9-minute horizon roughly 90% of moves fall
inside +/-0.5%, so always answering NO_TRADE scores ~90%. A hit rate below that
is worse than doing nothing, and a raw accuracy figure without the baseline
beside it is meaningless. Both travel together in every output row.

NO LOOKAHEAD: a bar is used only once it has closed (start + period <= anchor).
NORMALISATION: fitted on each stock's own training history, never on live data.
"""
from __future__ import annotations

import argparse
import bisect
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
from branch_c.training.dataset import TIMEFRAME_SPAN_NS

RULES = {"1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min",
         "45m": "45min", "1h": "60min", "1d": "1D"}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
CLASSES = ("DOWN", "NO_TRADE", "UP")
THRESHOLD = 0.005


def read_table(conn, database, table, until=None):
    cur = conn.cursor()
    cur.execute(f"SHOW COLUMNS FROM `{database}`.`{table}`")
    cols = {r[0].lower(): r[0] for r in cur.fetchall()}
    date_col = cols.get("date") or cols.get("record_date") or cols.get("timestamp")
    picked = {}
    for c in ("open", "high", "low", "close", "volume"):
        name = cols.get(c) or cols.get(f"{c}_price")
        if name is None:
            raise ValueError(f"{table}: no column for '{c}'")
        picked[c] = name
    sel = ", ".join(f"`{picked[c]}`" for c in ("open", "high", "low", "close", "volume"))
    where = f" WHERE `{date_col}` <= '{until}'" if until else ""
    cur.execute(f"SELECT `{date_col}`, {sel} FROM `{database}`.`{table}`{where} "
                f"ORDER BY `{date_col}`")
    f = pd.DataFrame(cur.fetchall(),
                     columns=["timestamp", "open", "high", "low", "close", "volume"])
    if f.empty:
        return f
    f["timestamp"] = pd.to_datetime(f["timestamp"])
    for c in ("open", "high", "low", "close", "volume"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    return f.dropna().reset_index(drop=True)


def resample(frame, rule):
    f = frame.set_index("timestamp").sort_index()
    days = [g.resample(rule, label="left", closed="left").agg(AGG).dropna(subset=["open", "close"])
            for _, g in f.groupby(f.index.date)]
    if not days:
        return pd.DataFrame(columns=["timestamp", *AGG])
    return pd.concat(days).reset_index().rename(columns={"index": "timestamp"})


def run_stock(stock, live, hist, model, cfg, feature_cols, seq_lens,
              horizons, daily_days, device, every_minutes):
    tf_series = {}
    for tf in TIMEFRAMES:
        feats = compute_features(resample(live.copy(), RULES[tf]), cfg.features)
        hist_feats = compute_features(resample(hist.copy(), RULES[tf]), cfg.features)
        if len(hist_feats) > 20:
            feats = apply_normalization(
                feats, feature_cols, fit_normalization(hist_feats, feature_cols))
        tf_series[tf] = (
            list(pd.to_datetime(feats["timestamp"]).values.astype("datetime64[ns]")),
            np.nan_to_num(feats[feature_cols].values.astype(np.float32)),
        )

    minute_ts = pd.to_datetime(live["timestamp"]).values.astype("datetime64[ns]")
    minute_px = live["close"].values.astype(np.float64)
    daily = resample(live.copy(), "1D")
    day_ts = pd.to_datetime(daily["timestamp"]).values.astype("datetime64[ns]")
    day_px = daily["close"].values.astype(np.float64)

    def fwd(pos, minutes):
        t = minute_ts[pos] + np.timedelta64(minutes, "m")
        if t.astype("datetime64[D]") != minute_ts[pos].astype("datetime64[D]"):
            return None
        j = np.searchsorted(minute_ts, t, side="left")
        if j >= len(minute_ts) or minute_ts[j].astype("datetime64[D]") != minute_ts[pos].astype("datetime64[D]"):
            return None
        if (minute_ts[j] - t) > np.timedelta64(5, "m"):
            return None
        return float(minute_px[j])

    def fwd_day(ts_np, days):
        j = np.searchsorted(day_ts, ts_np.astype("datetime64[D]").astype("datetime64[ns]"),
                            side="right") + days - 1
        return float(day_px[j]) if 0 <= j < len(day_px) else None

    days_arr = minute_ts.astype("datetime64[D]")
    anchors = []
    for day in np.unique(days_arr):
        idx = np.flatnonzero(days_arr == day)
        if len(idx) < 30:
            continue
        start, offset = minute_ts[idx[0]], 0
        while start + np.timedelta64(offset, "m") <= minute_ts[idx[-1]]:
            pos = idx[0] + np.searchsorted(
                minute_ts[idx], start + np.timedelta64(offset, "m"), side="right") - 1
            if pos >= idx[0]:
                anchors.append(int(pos))
            offset += every_minutes
    anchors = sorted(set(anchors))

    batch_x, meta = [], []
    for pos in anchors:
        price = float(minute_px[pos])
        if price <= 0:
            continue
        window = {}
        cov, ok = {}, True
        for tf in TIMEFRAMES:
            ts_arr, feat_arr = tf_series[tf]
            end = bisect.bisect_right(ts_arr, minute_ts[pos] - TIMEFRAME_SPAN_NS[tf])
            want = seq_lens[tf]
            if end <= 0:
                ok = False
                break
            sl = feat_arr[max(0, end - want):end]
            cov[tf] = 100.0 * len(sl) / want
            if len(sl) < want:
                sl = np.concatenate(
                    [np.zeros((want - len(sl), feat_arr.shape[1]), dtype=np.float32), sl])
            window[tf] = sl
        if not ok:
            continue
        batch_x.append(window)
        meta.append((pos, price, cov))

    if not batch_x:
        return []

    rows = []
    B = 256
    for s in range(0, len(batch_x), B):
        chunk = batch_x[s:s + B]
        tensors = {f"x_{tf}": torch.from_numpy(np.stack([c[tf] for c in chunk])).float().to(device)
                   for tf in TIMEFRAMES}
        # Assessment point: the last (most recent, already-closed) bar of each
        # timeframe, concatenated in the fixed TIMEFRAMES order.
        tensors["assessment_features"] = torch.from_numpy(np.stack(
            [np.concatenate([c[tf][-1] for tf in TIMEFRAMES]) for c in chunk]
        )).float().to(device)
        with torch.no_grad():
            out = model(tensors)
        preds = out["return_pred"].cpu().numpy()
        probs = torch.softmax(out["direction_logits"], dim=-1).cpu().numpy()

        for k, (pos, price, cov) in enumerate(meta[s:s + B]):
            row = {"company_id": stock,
                   "anchor_time": pd.Timestamp(minute_ts[pos]),
                   "price_at_anchor": round(price, 4),
                   "daily_coverage_pct": round(cov["1d"], 1)}
            for h, (label, minutes) in enumerate(horizons):
                c_fut = fwd(pos, minutes) if minutes > 0 else fwd_day(minute_ts[pos], daily_days)
                pred_d = CLASSES[int(np.argmax(probs[k, h]))]
                row[f"{label}_pred_return"] = round(float(preds[k, h]), 6)
                row[f"{label}_pred_direction"] = pred_d
                if c_fut is None:
                    row[f"{label}_actual_return"] = None
                    row[f"{label}_actual_direction"] = "NOT_AVAILABLE"
                    row[f"{label}_direction_correct"] = None
                else:
                    a = (c_fut - price) / price
                    ad = (CLASSES[2] if a > THRESHOLD
                          else CLASSES[0] if a < -THRESHOLD else CLASSES[1])
                    row[f"{label}_actual_return"] = round(a, 6)
                    row[f"{label}_actual_direction"] = ad
                    row[f"{label}_direction_correct"] = bool(pred_d == ad)
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="models/branch_c_multihorizon.ckpt")
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--live-db", default="stock_market_new_data")
    ap.add_argument("--hist-db", default="stock_data")
    ap.add_argument("--password", default="Madhura@2105")
    ap.add_argument("--every-minutes", type=int, default=30)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--random", type=int, default=None,
                    help="sample N stocks at random instead of the first N")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the .partial.csv instead of restarting")
    ap.add_argument("--out", type=Path, default=Path("production/live_backtest_all.xlsx"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    feature_cols = get_feature_columns(cfg.features)
    seq_lens = cfg.sequences.as_dict()
    horizons = list(cfg.training.horizons)
    daily_days = int(getattr(cfg.training, "daily_horizon_days", 1) or 1)
    train_end = pd.Timestamp(cfg.splits.train_end)

    conn = pymysql.connect(host="127.0.0.1", port=3306, user="root", password=args.password)
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s",
                (args.live_db,))
    live_tables = {r[0] for r in cur.fetchall()}
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s",
                (args.hist_db,))
    stocks = sorted(live_tables & {r[0] for r in cur.fetchall()})
    if args.random:
        # Random sample rather than the alphabetical head, so the result is not
        # biased toward whatever happens to sort first.
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(stocks), size=min(args.random, len(stocks)), replace=False)
        stocks = [stocks[i] for i in sorted(pick)]
    elif args.limit:
        stocks = stocks[:args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    cfg.model.output_dim = int(state["head.return_head.weight"].shape[0])
    model = MultiTimeframeTLSTM(cfg.model).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"universe {len(stocks)} stocks | model {Path(args.checkpoint).name} "
          f"epoch {ckpt.get('epoch')} | anchors every {args.every_minutes} min\n", flush=True)

    partial_csv = args.out.with_suffix(".partial.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    done_stocks = set()
    if args.resume and partial_csv.exists():
        prior = pd.read_csv(partial_csv)
        done_stocks = set(prior["company_id"].unique())
        print(f"resuming: {len(done_stocks)} stocks already in {partial_csv.name}", flush=True)
    elif partial_csv.exists():
        partial_csv.unlink()

    all_rows, skipped = [], []
    started = time.time()
    for i, stock in enumerate(stocks, 1):
        if stock in done_stocks:
            continue
        try:
            live = read_table(conn, args.live_db, stock)
            if len(live) < 600:
                skipped.append((stock, f"only {len(live)} live rows"))
                continue
            hist = read_table(conn, args.hist_db, stock, until=train_end)
            if len(hist) <= 50:
                skipped.append((stock, "no normalisation reference"))
                continue
            stock_rows = run_stock(stock, live, hist, model, cfg, feature_cols,
                                   seq_lens, horizons, daily_days, device,
                                   args.every_minutes)
            all_rows.extend(stock_rows)
            # Append to CSV as each stock finishes. The previous version held
            # everything in memory and wrote only at the end, so stopping the
            # run discarded every completed stock -- which is exactly what
            # happened. Streaming means an interrupted run still leaves usable
            # results, and --resume can skip what is already done.
            if stock_rows:
                frame = pd.DataFrame(stock_rows)
                frame.to_csv(partial_csv, mode="a", index=False,
                             header=not partial_csv.exists())
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            skipped.append((stock, f"{type(exc).__name__}: {str(exc)[:60]}"))
        if i % 25 == 0:
            el = time.time() - started
            print(f"  {i}/{len(stocks)}  rows={len(all_rows):,} skipped={len(skipped)}  "
                  f"eta {(len(stocks)-i)*el/i/60:.0f} min", flush=True)
    conn.close()

    if partial_csv.exists():
        df = pd.read_csv(partial_csv, parse_dates=["anchor_time"])
    elif all_rows:
        df = pd.DataFrame(all_rows)
    else:
        raise SystemExit("no predictions produced")

    summary, per_stock = [], []
    for label, minutes in horizons:
        sub = df[df[f"{label}_actual_return"].notna()]
        if sub.empty:
            continue
        hit = sub[f"{label}_direction_correct"].mean() * 100
        base = sub[f"{label}_actual_direction"].value_counts(normalize=True).max() * 100
        pr, ar = sub[f"{label}_pred_return"], sub[f"{label}_actual_return"]
        corr = pr.corr(ar) if pr.std() > 0 and ar.std() > 0 else float("nan")
        by = sub.groupby("company_id")[f"{label}_direction_correct"].mean() * 100
        basebys = sub.groupby("company_id")[f"{label}_actual_direction"].apply(
            lambda s: s.value_counts(normalize=True).max() * 100)
        beat = (by > basebys).mean() * 100
        summary.append({
            "horizon": label,
            "predicts_ahead": f"{minutes}min" if minutes else f"{daily_days} trading days",
            "predictions_scored": int(len(sub)),
            "stocks": int(sub.company_id.nunique()),
            "direction_hit_rate_pct": round(hit, 2),
            "always_majority_baseline_pct": round(base, 2),
            "beats_baseline_overall": bool(hit > base),
            "pct_of_stocks_beating_baseline": round(beat, 1),
            "pred_vs_actual_correlation": None if pd.isna(corr) else round(float(corr), 4),
            "mean_abs_return_error": round(float((pr - ar).abs().mean()), 6),
        })
        for s_id in sub.company_id.unique():
            per_stock.append({"company_id": s_id, "horizon": label,
                              "hit_rate_pct": round(float(by[s_id]), 2),
                              "baseline_pct": round(float(basebys[s_id]), 2),
                              "beats_baseline": bool(by[s_id] > basebys[s_id]),
                              "n": int((sub.company_id == s_id).sum())})

    summary_df = pd.DataFrame(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xl:
        summary_df.to_excel(xl, sheet_name="Summary", index=False)
        pd.DataFrame(per_stock).to_excel(xl, sheet_name="Per Stock", index=False)
        df.head(200000).to_excel(xl, sheet_name="Predictions", index=False)
        pd.DataFrame([
            ["Universe", f"{df.company_id.nunique()} stocks"],
            ["Total predictions", f"{len(df):,}"],
            ["Live window", f"{df.anchor_time.min()} to {df.anchor_time.max()}"],
            ["Model", f"{Path(args.checkpoint).name} epoch {ckpt.get('epoch')}"],
            ["Anchor spacing", f"every {args.every_minutes} minutes"],
            ["Direction threshold", f"+/-{THRESHOLD*100:.1f}%"],
            ["Lookahead guard", "a bar is used only after it closes (start+period <= anchor)"],
            ["Normalisation", "per stock, fitted on its own training history"],
            ["Median daily coverage", f"{df.daily_coverage_pct.median():.1f}% "
                                      "(daily encoder wants 120 sessions)"],
            ["Read this", "Compare hit rate against the always-majority baseline, not "
                          "against zero. At short horizons the baseline is ~90%."],
            ["Skipped stocks", len(skipped)],
        ], columns=["Field", "Value"]).to_excel(xl, sheet_name="Run Info", index=False)

    print("\n" + summary_df.to_string(index=False))
    print(f"\nrows {len(df):,} | stocks {df.company_id.nunique()} | "
          f"skipped {len(skipped)} -> {args.out}")


if __name__ == "__main__":
    main()
