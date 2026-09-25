"""Forward test: the deployable Branch D v2 models on data they have never seen.

Data: `stock_market_new_data` (live 1-minute capture, 2026-07-27 -> 2026-09-22), read only.
The models in models/v2/current/<tf>/ were trained to 2025-07 and validated to 2026-01, so
every bar here is out of sample. Nothing is refitted: relations, node list and feature
scales are the ones saved with each model.

Branch D is cross-sectional -- it scores every stock against the others at each bar -- so
all stocks are scored; one stock is then drawn at random for a close look.

    python test_new_data.py [--timeframes 3m 5m 15m 45m 1h] [--stock NAME] [--seed N]
Writes artifacts/new_data_test/{summary.json, scores_<tf>.parquet, minutes.parquet (cache)}.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from branch_d.config import BRANCH_ROOT, load_config
from branch_d.data.bars import abnormal_returns, bar_returns
from branch_d.data.live import macro_daily, minutes_to_bars, read_minutes
from branch_d.data.loader import load_data
from branch_d.data.relations import RELATIONS
from branch_d.data.weights import group_weights, share_panel
from branch_d.evaluation.metrics import decile_spread
from branch_d.model_v2 import RelationalGCN
from branch_d.pipeline_v2 import _xs, settings_from_yaml
from branch_d.training.bar_dataset import build_bar_tensors
from branch_d.training.bar_trainer import predict_bars
from branch_d.training.trainer import resolve_device

OUT = BRANCH_ROOT / "artifacts" / "new_data_test"
MODELS = BRANCH_ROOT / "models" / "v2" / "current"
MIN_STOCKS_PER_DAY = 200     # a session counts only if most of the universe traded


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_models(model_dir: Path, n_features: int, hidden, device):
    rels = {r: sp.load_npz(model_dir / f"relation_{r}.npz") for r in RELATIONS}
    models = []
    for p in sorted(model_dir.glob("full_seed*.pt")):
        m = RelationalGCN(n_features, rels, hidden).to(device)
        m.load_state_dict(torch.load(p, map_location=device))
        models.append(m)
    return models


def auc(score: np.ndarray, y: np.ndarray) -> float | None:
    """Mann-Whitney AUC; None if one class is missing."""
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score_timeframe(tf, minutes, calendar, mcap, w_ind, macro, cfg, s, device) -> pd.DataFrame:
    model_dir = MODELS / tf
    nodes = tuple(json.loads((model_dir / "nodes.json").read_text()))
    is_macro = np.array([n.startswith("macro:") for n in nodes])
    scales = dict(np.load(model_dir / "scales.npz"))
    bars = minutes_to_bars(minutes, tf)
    keep = bars.day.isin(calendar)
    bars.close, bars.volume, bars.day = bars.close[keep], bars.volume[keep], bars.day[keep]
    ab, _market = abnormal_returns(bar_returns(bars), bars.day, mcap)
    lag = cfg.model.lag
    t = build_bar_tensors(ab, bars.volume, bars.day, nodes, is_macro, macro, w_ind, calendar,
                          np.array([], dtype=np.int64), lag=lag, clip=cfg.model.return_clip,
                          presence=s.presence, rel_volume_window=s.rel_volume_window,
                          device=device, scales=scales)
    models = load_models(model_dir, t.n_features, cfg.model.hidden, device)
    pos = np.arange(lag - 1, len(bars.day))
    with torch.no_grad():
        preds = [predict_bars(m, t, pos) for m in models]
    p = np.mean([x[0] for x in preds], axis=0)
    y, msk = preds[0][1], preds[0][2]
    stocks = np.flatnonzero(~is_macro)
    rows, cc = np.nonzero(msk[:, stocks])
    c = stocks[cc]
    reversal = -t.raw_ab[pos]
    next_ab = np.vstack([t.raw_ab[1:], np.full((1, t.raw_ab.shape[1]), np.nan)])[pos]
    df = pd.DataFrame({"timestamp": bars.close.index[pos][rows], "day": bars.day[pos][rows],
                       "company_id": np.asarray(nodes)[c], "p": p[rows, c], "y": y[rows, c].astype(np.int8),
                       "reversal": reversal[rows, c], "next_abnormal": next_ab[rows, c],
                       "close": bars.close.reindex(columns=list(nodes)).to_numpy()[pos][rows, c]})
    df["percentile"] = df.groupby("timestamp")["p"].rank(pct=True)
    df.attrs["per_bar"] = {
        "full": _xs(p.astype(np.float32), y, msk, s.min_stocks),
        "reversal": _xs(np.nan_to_num(reversal).astype(np.float32), y, msk, s.min_stocks),
        "spread_full": decile_spread(p, next_ab, msk, min_stocks=s.min_stocks),
        "spread_rev": decile_spread(np.nan_to_num(reversal), next_ab, msk, min_stocks=s.min_stocks),
        "bar_ts": bars.close.index[pos]}
    return df


def summarise(df: pd.DataFrame) -> dict:
    pb = df.attrs["per_bar"]
    full, rev = pb["full"], pb["reversal"]
    ok = np.isfinite(full)
    per_bar = pd.Series(full, index=pb["bar_ts"]).dropna()
    day_auc = {str(k.date()): float(v) for k, v in per_bar.groupby(per_bar.index.normalize()).mean().items()}
    return {"bars_scored": int(ok.sum()), "stocks": int(df["company_id"].nunique()),
            "days": int(df["day"].nunique()), "rows": int(len(df)),
            "xs_auc_full": float(np.nanmean(full)), "xs_auc_reversal": float(np.nanmean(rev)),
            "pct_bars_full_above_half": float(np.mean(full[ok] > 0.5) * 100),
            "pct_bars_full_beats_reversal": float(np.mean((full - rev)[np.isfinite(full - rev)] > 0) * 100),
            "decile_spread_bps_full": float(np.nanmean(pb["spread_full"]) * 1e4),
            "decile_spread_bps_reversal": float(np.nanmean(pb["spread_rev"]) * 1e4),
            "xs_auc_by_day": day_auc}


def stock_view(df: pd.DataFrame, stock: str) -> dict:
    g = df[df["company_id"] == stock].sort_values("timestamp")
    if g.empty:
        return {"bars": 0}
    call = (g["percentile"] > 0.5).astype(int)            # model: beats the market next bar
    rev_call = (g["reversal"] > 0).astype(int)            # reversal: fell vs market -> beats next
    side, rev_side = np.where(call == 1, 1, -1), np.where(rev_call == 1, 1, -1)
    return {"bars": int(len(g)),
            "hit_rate_model_pct": float((call == g["y"]).mean() * 100),
            "hit_rate_reversal_pct": float((rev_call == g["y"]).mean() * 100),
            "pct_bars_actually_beat_market": float(g["y"].mean() * 100),
            "auc_model_over_time": auc(g["p"].to_numpy(), g["y"].to_numpy()),
            "gross_bps_following_model": float((side * g["next_abnormal"]).sum() * 1e4),
            "gross_bps_following_reversal": float((rev_side * g["next_abnormal"]).sum() * 1e4),
            "price_change_pct": float((g["close"].iloc[-1] / g["close"].iloc[0] - 1) * 100)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframes", nargs="+", default=["3m", "5m", "15m", "45m", "1h"])
    ap.add_argument("--stock", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--config", type=Path, default=BRANCH_ROOT / "configs" / "v2.yaml")
    a = ap.parse_args()
    cfg, s = load_config(a.config), settings_from_yaml(a.config)
    device = resolve_device(cfg.training.device)
    OUT.mkdir(parents=True, exist_ok=True)

    data = load_data(cfg.data)
    all_nodes = sorted({n for tf in a.timeframes for n in json.loads((MODELS / tf / "nodes.json").read_text())
                        if not n.startswith("macro:")})
    t0 = time.time()
    minutes = read_minutes(all_nodes, cache=OUT / "minutes.parquet")
    log(f"minute bars: {len(minutes):,} rows, {minutes.company_id.nunique()} stocks in {time.time() - t0:.0f}s")
    per_day = minutes.groupby(minutes["minute"].dt.normalize())["company_id"].nunique()
    calendar = pd.DatetimeIndex(per_day[per_day >= MIN_STOCKS_PER_DAY].index.sort_values())
    log(f"sessions: {len(calendar)} ({calendar.min().date()} -> {calendar.max().date()})")

    daily = (minutes.sort_values("minute").groupby([minutes["minute"].dt.normalize(), "company_id"])["close"]
             .last().unstack().reindex(calendar))
    shares = share_panel(calendar, list(daily.columns), s.shares_csv)
    mcap = daily[shares.columns] * shares
    meta = data.universe.set_index("company_id")
    w_ind = group_weights(mcap, meta.reindex(mcap.columns)["industry"].fillna("Unknown"))
    macro = macro_daily(calendar)

    summary = {"data": {"source": "stock_market_new_data", "sessions": [str(d.date()) for d in calendar],
                        "minute_rows": int(len(minutes)), "stocks": int(minutes.company_id.nunique())},
               "timeframes": {}}
    frames = {}
    for tf in a.timeframes:
        t0 = time.time()
        df = score_timeframe(tf, minutes, calendar, mcap, w_ind, macro, cfg, s, device)
        frames[tf] = df
        summary["timeframes"][tf] = summarise(df)
        pd.DataFrame(df).to_parquet(OUT / f"scores_{tf}.parquet", index=False)
        r = summary["timeframes"][tf]
        log(f"{tf}: xs-AUC model {r['xs_auc_full']:.4f} reversal {r['xs_auc_reversal']:.4f} | "
            f"spread {r['decile_spread_bps_full']:.1f} vs {r['decile_spread_bps_reversal']:.1f} bps | "
            f"{r['bars_scored']} bars x {r['stocks']} stocks ({time.time() - t0:.0f}s)")

    # One stock at random, among those scored on most 15m bars (or the first timeframe).
    ref = frames.get("15m", next(iter(frames.values())))
    counts = ref["company_id"].value_counts()
    eligible = sorted(counts[counts >= 0.8 * counts.max()].index)
    seed = a.seed if a.seed is not None else int(time.time()) % 100_000
    stock = a.stock or str(np.random.default_rng(seed).choice(eligible))
    info = meta.reindex([stock])[["symbol", "sector", "industry"]].iloc[0].to_dict()
    summary["random_stock"] = {"company_id": stock, "seed": seed, "drawn_from": len(eligible), **info,
                               "by_timeframe": {tf: stock_view(df, stock) for tf, df in frames.items()}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), newline="\n")
    log(f"random stock: {stock} ({info}) seed {seed} -> {OUT / 'summary.json'}")
    print(json.dumps(summary["random_stock"], indent=1, default=str))


if __name__ == "__main__":
    main()
