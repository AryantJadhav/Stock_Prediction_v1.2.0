"""Live-market simulation on `stock_market_new_data`, exported to Excel.

Walks a randomly chosen stock through the live capture minute by minute. At each
anchor it builds the 7 input timeframes from data available AT THAT MOMENT,
runs the model, and records the prediction for all six horizons. Because the
capture continues past each anchor, the REALISED move is then looked up -- so
every row carries prediction and outcome side by side.

NO LOOKAHEAD. A bar is admissible only once it has CLOSED: its start plus its
period must be at or before the anchor. Bars are resampled with label="left",
so a bar stamped 10:00 on the 1h series covers 10:00-11:00; selecting on the
timestamp alone would hand the model an hour of the future, and for the daily
series the whole session including its close. That bug produced an apparent IC
of 0.67 before it was found, so the rule is enforced here explicitly.

NORMALISATION uses statistics fitted on the same stock's training-period history
from `stock_data`, which is how the model was trained. Fitting fresh statistics
on three weeks of live data would present a scale the model has never seen.

COVERAGE IS REPORTED. The daily encoder wants 120 sessions; the live capture
holds 8-18, and the shortfall is zero-padded. Coverage columns travel with every
row so a reader cannot mistake a padded prediction for a fully informed one.
"""
from __future__ import annotations

import argparse
import bisect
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock", default=None, help="default: chosen at random")
    ap.add_argument("--checkpoint", default="models/branch_c_multihorizon.ckpt")
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--live-db", default="stock_market_new_data")
    ap.add_argument("--hist-db", default="stock_data")
    ap.add_argument("--password", default="Madhura@2105")
    ap.add_argument("--every-minutes", type=int, default=15,
                    help="anchor spacing through each session")
    ap.add_argument("--out", type=Path, default=Path("production/live_backtest.xlsx"))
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
    both = sorted(live_tables & {r[0] for r in cur.fetchall()})

    rng = np.random.default_rng()
    stock = args.stock
    if stock is None:
        # Pick at random, but only from stocks with enough live history to
        # anchor on -- a stock with two sessions would produce empty output.
        for _ in range(30):
            cand = both[rng.integers(len(both))]
            probe = read_table(conn, args.live_db, cand)
            if len(probe) >= 1500:
                stock, live = cand, probe
                break
        else:
            raise SystemExit("no stock with enough live data found")
    else:
        live = read_table(conn, args.live_db, stock)

    hist = read_table(conn, args.hist_db, stock, until=train_end)
    conn.close()
    if len(hist) <= 50:
        raise SystemExit(f"{stock}: no normalisation reference; refusing to run unnormalised")

    print(f"STOCK      : {stock}   (chosen at random)" if args.stock is None
          else f"STOCK      : {stock}")
    print(f"live data  : {len(live):,} rows  {live.timestamp.min()} -> {live.timestamp.max()}")
    print(f"sessions   : {live.timestamp.dt.normalize().nunique()}")
    print(f"norm ref   : {len(hist):,} historical bars", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    cfg.model.output_dim = int(state["head.return_head.weight"].shape[0])
    model = MultiTimeframeTLSTM(cfg.model).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"model      : {Path(args.checkpoint).name}  epoch {ckpt.get('epoch')}  "
          f"{cfg.model.output_dim} horizons  on {device}\n", flush=True)

    # Precompute normalised feature series per timeframe, once.
    tf_series = {}
    for tf in TIMEFRAMES:
        feats = compute_features(resample(live.copy(), RULES[tf]), cfg.features)
        hist_feats = compute_features(resample(hist.copy(), RULES[tf]), cfg.features)
        if len(hist_feats) > 20:
            feats = apply_normalization(
                feats, feature_cols, fit_normalization(hist_feats, feature_cols))
        tf_series[tf] = (
            pd.to_datetime(feats["timestamp"]).values.astype("datetime64[ns]"),
            np.nan_to_num(feats[feature_cols].values.astype(np.float32)),
        )

    minute_ts = pd.to_datetime(live["timestamp"]).values.astype("datetime64[ns]")
    minute_px = live["close"].values.astype(np.float64)
    daily = resample(live.copy(), "1D")
    day_ts = pd.to_datetime(daily["timestamp"]).values.astype("datetime64[ns]")
    day_px = daily["close"].values.astype(np.float64)

    def forward_close(pos, minutes):
        """Realised close `minutes` later, same session only."""
        target = minute_ts[pos] + np.timedelta64(minutes, "m")
        if target.astype("datetime64[D]") != minute_ts[pos].astype("datetime64[D]"):
            return None
        j = np.searchsorted(minute_ts, target, side="left")
        if j >= len(minute_ts):
            return None
        if minute_ts[j].astype("datetime64[D]") != minute_ts[pos].astype("datetime64[D]"):
            return None
        if (minute_ts[j] - target) > np.timedelta64(5, "m"):
            return None
        return float(minute_px[j])

    def forward_day_close(ts_np, days):
        j = np.searchsorted(day_ts, ts_np.astype("datetime64[D]").astype("datetime64[ns]"),
                            side="right") + days - 1
        return float(day_px[j]) if 0 <= j < len(day_px) else None

    # Anchors: every N minutes through each session.
    anchors = []
    days_arr = minute_ts.astype("datetime64[D]")
    for day in np.unique(days_arr):
        idx = np.flatnonzero(days_arr == day)
        if len(idx) < 30:
            continue
        start = minute_ts[idx[0]]
        offset = 0
        while True:
            want = start + np.timedelta64(offset, "m")
            if want > minute_ts[idx[-1]]:
                break
            pos = idx[0] + np.searchsorted(minute_ts[idx], want, side="right") - 1
            if pos >= idx[0]:
                anchors.append(int(pos))
            offset += args.every_minutes
    anchors = sorted(set(anchors))
    print(f"anchors    : {len(anchors)} across the capture\n", flush=True)

    rows = []
    for pos in anchors:
        anchor_ts = minute_ts[pos]
        price = float(minute_px[pos])
        if price <= 0:
            continue

        tensors, assessment, cov = {}, [], {}
        usable = True
        for tf in TIMEFRAMES:
            ts_arr, feat_arr = tf_series[tf]
            # A bar counts only once it has CLOSED.
            cutoff = anchor_ts - TIMEFRAME_SPAN_NS[tf]
            end = bisect.bisect_right(list(ts_arr), cutoff)
            want = seq_lens[tf]
            if end <= 0:
                usable = False
                break
            sl = feat_arr[max(0, end - want):end]
            real = len(sl)
            if real < want:
                sl = np.concatenate(
                    [np.zeros((want - real, feat_arr.shape[1]), dtype=np.float32), sl])
            tensors[f"x_{tf}"] = torch.from_numpy(sl).float().unsqueeze(0).to(device)
            assessment.append(sl[-1])
            cov[tf] = 100.0 * real / want
        if not usable:
            continue
        tensors["assessment_features"] = torch.from_numpy(
            np.concatenate(assessment)).float().unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(tensors)
        preds = out["return_pred"].squeeze(0).cpu().numpy()
        probs = torch.softmax(out["direction_logits"].squeeze(0), dim=-1).cpu().numpy()

        row = {
            "anchor_time": pd.Timestamp(anchor_ts),
            "price_at_anchor": round(price, 4),
            "daily_coverage_pct": round(cov["1d"], 1),
            "overall_coverage_pct": round(float(np.mean(list(cov.values()))), 1),
        }
        for h, (label, minutes) in enumerate(horizons):
            c_fut = (forward_close(pos, minutes) if minutes > 0
                     else forward_day_close(anchor_ts, daily_days))
            pred_r = float(preds[h])
            pred_d = CLASSES[int(np.argmax(probs[h]))]
            ahead = f"{minutes}min" if minutes else f"{daily_days}d"
            row[f"{label}_ahead"] = ahead
            row[f"{label}_pred_return"] = round(pred_r, 6)
            row[f"{label}_pred_direction"] = pred_d
            if c_fut is None:
                row[f"{label}_actual_return"] = None
                row[f"{label}_actual_direction"] = "NOT_AVAILABLE"
                row[f"{label}_direction_correct"] = None
                row[f"{label}_return_error"] = None
            else:
                act_r = (c_fut - price) / price
                act_d = (CLASSES[2] if act_r > THRESHOLD
                         else CLASSES[0] if act_r < -THRESHOLD else CLASSES[1])
                row[f"{label}_actual_return"] = round(act_r, 6)
                row[f"{label}_actual_direction"] = act_d
                row[f"{label}_direction_correct"] = bool(pred_d == act_d)
                row[f"{label}_return_error"] = round(pred_r - act_r, 6)
        rows.append(row)

    if not rows:
        raise SystemExit("no anchor produced a usable prediction")
    df = pd.DataFrame(rows)

    # Summary per horizon, computed only over rows where the outcome is known.
    summary = []
    for label, minutes in horizons:
        sub = df[df[f"{label}_actual_return"].notna()]
        if sub.empty:
            summary.append({"horizon": label, "predictions_scored": 0,
                            "note": "no realised outcome inside the capture window"})
            continue
        hit = sub[f"{label}_direction_correct"].mean() * 100
        base = sub[f"{label}_actual_direction"].value_counts(normalize=True).max() * 100
        pred_r, act_r = sub[f"{label}_pred_return"], sub[f"{label}_actual_return"]
        corr = pred_r.corr(act_r) if pred_r.std() > 0 and act_r.std() > 0 else float("nan")
        summary.append({
            "horizon": label,
            "predicts_ahead": f"{minutes}min" if minutes else f"{daily_days} trading days",
            "predictions_scored": int(len(sub)),
            "direction_hit_rate_pct": round(hit, 2),
            "always_majority_baseline_pct": round(base, 2),
            "beats_baseline": bool(hit > base),
            "mean_abs_return_error": round(float((pred_r - act_r).abs().mean()), 6),
            "pred_vs_actual_correlation": None if pd.isna(corr) else round(float(corr), 4),
        })
    summary_df = pd.DataFrame(summary)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xl:
        summary_df.to_excel(xl, sheet_name="Summary", index=False)
        df.to_excel(xl, sheet_name="Predictions", index=False)
        pd.DataFrame([
            ["Stock", stock],
            ["Data source", f"{args.live_db} (live capture)"],
            ["Live window", f"{live.timestamp.min()} to {live.timestamp.max()}"],
            ["Sessions in capture", live.timestamp.dt.normalize().nunique()],
            ["Model", Path(args.checkpoint).name],
            ["Model epoch", ckpt.get("epoch")],
            ["Anchor spacing", f"every {args.every_minutes} minutes"],
            ["Anchors evaluated", len(df)],
            ["Direction threshold", f"+/-{THRESHOLD*100:.1f}%"],
            ["Normalisation", f"fitted on {len(hist):,} bars of {args.hist_db} train history"],
            ["Lookahead guard", "a bar is used only after it has closed (start+period <= anchor)"],
            ["Daily coverage", f"median {df.daily_coverage_pct.median():.1f}% "
                               f"(needs 120 sessions, capture has "
                               f"{live.timestamp.dt.normalize().nunique()})"],
            ["Caveat", "low daily coverage means the longest encoder is mostly zero padding"],
        ], columns=["Field", "Value"]).to_excel(xl, sheet_name="Run Info", index=False)

    print(summary_df.to_string(index=False))
    print(f"\nrows: {len(df)}   written -> {args.out}")


if __name__ == "__main__":
    main()
