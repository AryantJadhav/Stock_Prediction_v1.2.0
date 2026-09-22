"""Run Branch C on live-captured ticks from `stock_market_new_data`.

WHAT THIS IS. An end-to-end test of the live path: MySQL live table -> 7
timeframes -> features -> transductive LSTM -> prediction. It exercises every
stage the deployed system would use.

WHAT IT IS NOT. A meaningful forecast. Branch C's daily encoder wants 120
trading days and the live tables hold 8-18. The missing bars are ZERO-PADDED at
the front of each window, exactly as the training dataset pads short histories,
so the model responds largely to zeros. This script therefore reports, for every
timeframe, how much of the window was REAL versus padded -- a prediction built
from 7% real input is not a prediction, and printing the coverage next to the
number is what keeps that visible.

NORMALISATION. Features are normalised with statistics fitted on the SAME
stock's training-period history from `stock_data` (2020-04-01 -> train_end),
which is how the model was trained. Fitting fresh statistics on 8 days of live
data would feed the model a scale it has never seen and quietly invalidate the
comparison.
"""
from __future__ import annotations

import argparse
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


def read_table(conn, database: str, table: str) -> pd.DataFrame:
    cur = conn.cursor()
    cur.execute(f"SHOW COLUMNS FROM `{database}`.`{table}`")
    cols = {r[0].lower(): r[0] for r in cur.fetchall()}
    date_col = cols.get("date") or cols.get("record_date") or cols.get("timestamp")
    if date_col is None:
        raise ValueError(f"{table}: no recognisable date column")
    # Column names are NOT uniform across tables: stock_data.abb uses
    # record_date/open_price/high_price/..., while stock_data.reliance uses
    # date/open/high/... Assuming one shape silently loses the other.
    picked = {}
    for c in ("open", "high", "low", "close", "volume"):
        name = cols.get(c) or cols.get(f"{c}_price")
        if name is None:
            raise ValueError(f"{table}: no column for '{c}' (have {sorted(cols)})")
        picked[c] = name
    sel = ", ".join(f"`{picked[c]}`" for c in ("open", "high", "low", "close", "volume"))
    cur.execute(f"SELECT `{date_col}`, {sel} FROM `{database}`.`{table}` ORDER BY `{date_col}`")
    frame = pd.DataFrame(cur.fetchall(),
                         columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    for c in ("open", "high", "low", "close", "volume"):
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame.dropna().reset_index(drop=True)


def resample(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample within each trading date so no bar spans the overnight gap."""
    f = frame.set_index("timestamp").sort_index()
    days = [g.resample(rule, label="left", closed="left").agg(AGG).dropna(subset=["open", "close"])
            for _, g in f.groupby(f.index.date)]
    if not days:
        return pd.DataFrame(columns=["timestamp", *AGG])
    return pd.concat(days).reset_index().rename(columns={"index": "timestamp"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock", default="reliance")
    ap.add_argument("--checkpoint", default="models/branch_c_v3_weighted.ckpt")
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--live-db", default="stock_market_new_data")
    ap.add_argument("--hist-db", default="stock_data")
    ap.add_argument("--password", default="Madhura@2105")
    args = ap.parse_args()

    cfg = load_config(args.config)
    feature_cols = get_feature_columns(cfg.features)
    seq_lens = cfg.sequences.as_dict()
    train_end = pd.Timestamp(cfg.splits.train_end)

    conn = pymysql.connect(host="127.0.0.1", port=3306, user="root",
                           password=args.password)

    live = read_table(conn, args.live_db, args.stock)
    print(f"LIVE INPUT  {args.stock}  ({args.live_db})")
    print(f"  rows      : {len(live):,}")
    print(f"  window    : {live.timestamp.min()}  ->  {live.timestamp.max()}")
    print(f"  sessions  : {live.timestamp.dt.normalize().nunique()}")

    # Normalisation reference: the same stock's TRAIN-period history.
    hist, norm_error = pd.DataFrame(), None
    try:
        hist = read_table(conn, args.hist_db, args.stock)
        hist = hist[hist.timestamp <= train_end]
    except Exception as exc:  # noqa: BLE001 - reported loudly, never swallowed
        norm_error = f"{type(exc).__name__}: {exc}"
    print(f"  norm ref  : {len(hist):,} historical bars from {args.hist_db} "
          f"(<= {train_end.date()})")
    if norm_error:
        print(f"  !! could not read history: {norm_error}")
    # Feeding raw prices to a model trained on standardised features produces a
    # number that looks fine and means nothing. Refuse rather than print it.
    if len(hist) <= 50:
        conn.close()
        message = [
            "",
            f"ABORT: no usable normalisation reference for '{args.stock}'.",
            "  The model was trained on features standardised against each stock's own",
            "  training history. Without it the input scale is one the model has never",
            "  seen, and any prediction would be meaningless -- not merely uncertain.",
        ]
        if norm_error:
            message.append(f"  Cause: {norm_error}")
        raise SystemExit(chr(10).join(message))
    conn.close()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTimeframeTLSTM(cfg.model).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)))
    model.eval()
    print(f"  model     : {Path(args.checkpoint).name}  epoch {ckpt.get('epoch')}  on {device}")

    tensors, assessment, coverage = {}, [], []
    for tf in TIMEFRAMES:
        bars = resample(live.copy(), RULES[tf])
        feats = compute_features(bars, cfg.features)

        if len(hist) > 50:
            hist_bars = resample(hist.copy(), RULES[tf])
            hist_feats = compute_features(hist_bars, cfg.features)
            if len(hist_feats) > 20:
                feats = apply_normalization(
                    feats, feature_cols, fit_normalization(hist_feats, feature_cols))

        want = seq_lens[tf]
        arr = feats[feature_cols].values.astype(np.float32)
        real = min(len(arr), want)
        window = arr[-want:] if len(arr) >= want else np.concatenate(
            [np.zeros((want - len(arr), len(feature_cols)), dtype=np.float32), arr], axis=0)
        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)

        tensors[f"x_{tf}"] = torch.from_numpy(window).float().unsqueeze(0).to(device)
        assessment.append(window[-1])
        coverage.append((tf, real, want, 100.0 * real / want))

    tensors["assessment_features"] = torch.from_numpy(
        np.nan_to_num(np.concatenate(assessment))).float().unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tensors)
    ret = float(out["return_pred"].squeeze().cpu())
    logits = out["direction_logits"].squeeze(0).cpu()
    probs = torch.softmax(logits, dim=-1).numpy()
    sim = float(out["memory_similarity_score"].squeeze().cpu())

    print("\nINPUT COVERAGE  (how much of each window was REAL data)")
    for tf, real, want, pct in coverage:
        bar = "#" * int(pct / 4) + "." * (25 - int(pct / 4))
        print(f"  {tf:>3}  {real:>4} / {want:<4} bars  [{bar}] {pct:5.1f}%")
    overall = 100.0 * sum(c[1] for c in coverage) / sum(c[2] for c in coverage)
    print(f"  OVERALL REAL INPUT: {overall:.1f}%   (the rest is zero padding)")

    print("\nMODEL OUTPUT")
    print(f"  predicted 5-day return : {ret:+.6f}  ({ret*100:+.3f}%)")
    print(f"  direction              : {CLASSES[int(np.argmax(probs))]}")
    print(f"    P(DOWN) {probs[0]:.4f}   P(NO_TRADE) {probs[1]:.4f}   P(UP) {probs[2]:.4f}")
    print(f"  memory similarity      : {sim:.4f}")

    print("\nREAD THIS BEFORE USING THE NUMBER")
    if overall < 50:
        print(f"  Only {overall:.1f}% of the model's input was real data; the rest was zeros.")
        print("  The pipeline works end to end -- the FORECAST does not mean anything.")
        print(f"  Branch C needs {seq_lens['1d']} trading days of daily history; this stock has "
              f"{live.timestamp.dt.normalize().nunique()}.")
    else:
        print(f"  {overall:.1f}% real input. Treat with the usual caution for a single sample.")


if __name__ == "__main__":
    main()
