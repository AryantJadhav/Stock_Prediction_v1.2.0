"""Heavyweight spillover on the project's six timeframes: 3m, 5m, 15m, 45m, 1h, 1d.

    python spillover_multitf.py [--timeframes 3m 5m ...]

Read-only. Bars come from branch-c/data/<tf>/*.parquet, restricted to the repaired
calendar (branch_d/data/quality.py: 2021-01-01 onward, phantom and quarantined dates
dropped, 13 unreliable companies excluded).

Rules, fixed before any result was seen (the daily study's lesson applied: effects
are measured against the no-event baseline, not against zero):
  - bar return = log close change between consecutive bars of the SAME session
    (intraday); 1d = consecutive trading days. A bar with no volume has no return.
  - abnormal = bar return minus the cap-weighted market's bar return
    (weights: previous day's market cap, from spillover_study).
  - heavyweight = >= 10% of its industry by previous-day market cap; peers = the
    industry's smaller members; >= 5 peers with a return in the bar.
  - shock = heavyweight's abnormal bar return beyond 3 standard deviations of ITS OWN
    abnormal returns at that timeframe, the deviation measured on discovery dates only.
  - response = peers' mean abnormal return in the same bar, the next bar, and the bar
    after (a skipped bar tests that a "delay" is not just stale prints in thin peers);
    minus the baseline = peers' mean abnormal return over all bars of that leader-group.
  - discovery 2021-01-01..2023-12-31, confirmation 2024-01-01..2026-01-28. A next-bar
    effect counts only if, in confirmation, its excess has the discovery sign and |t| >= 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d.config import load_config  # noqa: E402
from branch_d.data.loader import load_data  # noqa: E402
from spillover_study import group_weights, share_panel  # noqa: E402

DATA = ROOT.parent / "branch-c" / "data"
OUT = ROOT / "artifacts" / "relations"
TIMEFRAMES = ["3m", "5m", "15m", "45m", "1h", "1d"]
HEAVY, SIGMAS, MIN_PEERS = 0.10, 3.0, 5
DISCOVERY_END, CONFIRM = pd.Timestamp("2023-12-31"), ("2024-01-01", "2026-01-28")


def load_bars(tf: str, companies: list[str], calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Index]:
    keep = set(calendar)
    closes = {}
    for cid in companies:
        path = DATA / tf / f"{cid}.parquet"
        if not path.exists():
            continue
        d = pd.read_parquet(path, columns=["timestamp", "close", "volume"])
        ts = pd.to_datetime(d["timestamp"])
        ok = ts.dt.normalize().isin(keep) & (d["volume"] > 0) & (d["close"] > 0)
        s = pd.Series(d.loc[ok, "close"].to_numpy(np.float32), index=ts[ok])
        closes[cid] = s[~s.index.duplicated(keep="last")]
    close = pd.DataFrame(closes).sort_index()
    return close, close.index.normalize()


def returns(close: pd.DataFrame, day: pd.Index, intraday: bool) -> pd.DataFrame:
    lc = np.log(close)
    r = lc - lc.shift(1)
    if intraday:
        first_bar = np.r_[True, day[1:] != day[:-1]]
        r.iloc[first_bar] = np.nan
    return r


def summarise(x: np.ndarray, base: float) -> dict:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {"n": int(len(x))}
    se = x.std(ddof=1) / np.sqrt(len(x))
    ex = x.mean() - base
    return {"n": int(len(x)), "mean_bps": round(float(x.mean()) * 1e4, 2),
            "excess_bps": round(float(ex) * 1e4, 2), "t_vs_baseline": round(float(ex / se), 2)}


def run_tf(tf: str, data, meta: pd.DataFrame, w_ind: pd.DataFrame, mcap: pd.DataFrame) -> dict:
    intraday = tf != "1d"
    close, day = load_bars(tf, list(w_ind.columns), data.calendar)
    close = close[[c for c in w_ind.columns if c in close.columns]]
    r = returns(close, day, intraday)
    prev_mcap = mcap.shift(1).reindex(day)[close.columns].to_numpy(np.float32)
    rv = r.to_numpy(np.float32)
    ok = np.isfinite(rv) & np.isfinite(prev_mcap)
    market = np.where(ok, rv * prev_mcap, 0).sum(1) / np.where(ok, prev_mcap, 0).sum(1)
    a = rv - market[:, None]
    wprev = w_ind.shift(1).reindex(day)[close.columns].to_numpy(np.float32)
    is_disc = (day <= DISCOVERY_END)
    sigma = np.nanstd(a[is_disc], axis=0, ddof=1)
    same_day_next = np.r_[day[1:] == day[:-1], False] if intraday else np.r_[np.ones(len(day) - 1, bool), False]
    same_day_next2 = np.r_[same_day_next[1:] & same_day_next[:-1], False]
    cols = list(close.columns)
    industry = meta.loc[cols, "industry"].to_numpy()
    in_confirm = (day >= pd.Timestamp(CONFIRM[0])) & (day <= pd.Timestamp(CONFIRM[1]))

    buckets = {(p, d): {"same": [], "next": [], "skip": [], "base": []}
               for p in ("discovery", "confirmation") for d in ("negative", "positive")}
    for ind in np.unique(industry):
        idx = np.flatnonzero(industry == ind)
        if len(idx) < MIN_PEERS + 1:
            continue
        w = wprev[:, idx]
        ai = a[:, idx]
        for j, leader in enumerate(idx):
            heavy = w[:, j] >= HEAVY
            if not heavy.any() or not np.isfinite(sigma[leader]):
                continue
            peers = (w < w[:, [j]]) & np.isfinite(ai)
            peers[:, j] = False
            cnt = peers.sum(1)
            pm = np.where(cnt >= MIN_PEERS, np.where(peers, ai, 0).sum(1) / np.maximum(cnt, 1), np.nan)
            pm_next = np.r_[pm[1:], np.nan]
            pm_skip = np.r_[pm[2:], np.nan, np.nan]
            al = ai[:, j]
            for period, mask_p in (("discovery", is_disc), ("confirmation", in_confirm)):
                live = heavy & mask_p & np.isfinite(pm)
                base = float(np.nanmean(pm_next[live & same_day_next])) if (live & same_day_next).any() else np.nan
                for direction, hit in (("negative", al <= -SIGMAS * sigma[leader]),
                                       ("positive", al >= SIGMAS * sigma[leader])):
                    ev = live & hit & same_day_next
                    b = buckets[(period, direction)]
                    b["same"].append(pm[ev])
                    b["next"].append(pm_next[ev])
                    b["skip"].append(pm_skip[ev & same_day_next2])
                    if ev.any() and np.isfinite(base):
                        b["base"].append(np.full(ev.sum(), base))

    res = {"bars": int(len(day)), "stocks": len(cols)}
    for (period, direction), b in buckets.items():
        cat = {k: np.concatenate(v) if v else np.array([]) for k, v in b.items()}
        base = float(np.mean(cat["base"])) if len(cat["base"]) else 0.0
        res[f"{period}|{direction}"] = {
            "events": int(len(cat["next"])), "baseline_bps": round(base * 1e4, 2),
            "same_bar": summarise(cat["same"], base), "next_bar": summarise(cat["next"], base),
            "skip_one_bar": summarise(cat["skip"], base)}
    res["confirmed_next_bar"] = {}
    for direction in ("negative", "positive"):
        d, c = res[f"discovery|{direction}"]["next_bar"], res[f"confirmation|{direction}"]["next_bar"]
        res["confirmed_next_bar"][direction] = bool(
            "t_vs_baseline" in d and "t_vs_baseline" in c
            and np.sign(d["excess_bps"]) == np.sign(c["excess_bps"]) and abs(c["t_vs_baseline"]) >= 2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframes", nargs="*", default=TIMEFRAMES)
    args = ap.parse_args()
    cfg = load_config(ROOT / "configs" / "default.yaml")
    data = load_data(cfg.data)
    stocks = data.frame[~data.frame.company_id.isin(data.macro_ids)]
    daily = stocks.pivot(index="date", columns="company_id", values="close").reindex(data.calendar)
    meta = data.universe.set_index("company_id")
    shares = share_panel(data.calendar, list(daily.columns))
    mcap = daily[shares.columns] * shares
    w_ind = group_weights(mcap, meta.loc[mcap.columns, "industry"])

    path = OUT / "spillover_multitf_results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for tf in args.timeframes:
        results[tf] = run_tf(tf, data, meta, w_ind, mcap)
        path.write_text(json.dumps(results, indent=2), newline="\n")
        r = results[tf]
        print(f"\n== {tf}  ({r['bars']} bars, {r['stocks']} stocks)", flush=True)
        for k in ("discovery|negative", "confirmation|negative", "discovery|positive", "confirmation|positive"):
            x = r[k]
            print(f"  {k:<22} events {x['events']:>6}  same {x['same_bar'].get('excess_bps')}bps "
                  f"(t {x['same_bar'].get('t_vs_baseline')})  next {x['next_bar'].get('excess_bps')}bps "
                  f"(t {x['next_bar'].get('t_vs_baseline')})  skip {x['skip_one_bar'].get('excess_bps')}bps "
                  f"(t {x['skip_one_bar'].get('t_vs_baseline')})", flush=True)
        print(f"  confirmed next-bar: {r['confirmed_next_bar']}", flush=True)


if __name__ == "__main__":
    main()
