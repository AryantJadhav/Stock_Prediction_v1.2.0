"""Sector weights and heavyweight spillover. Read-only on all data.

    python spillover_study.py

STEP 1 - WEIGHTAGE. Market cap = close x share count (stock_data.fundamentals,
'Ordinary Shares Number', as of its available_from date; before the first
figure, the earliest one is used -- share counts barely move and are already
bonus-adjusted like the prices). Weight = a stock's market cap / its group's
total that day, for industry and for sector. FULL market cap, not NSE's
free-float, so promoter/government-heavy names (ONGC, Coal India, SBI) look
heavier than in official index weights.

STEP 2 - SPILLOVER. Rules fixed before any result was looked at:
  - abnormal return = stock's daily log return minus the cap-weighted market's
  - HEAVYWEIGHT: weight >= 10% of its industry on the PREVIOUS day, industry
    labelled and with >= 5 smaller peers trading that day
  - SHOCK: heavyweight abnormal return <= -3% (negative) or >= +3% (positive).
    No earnings-date data exists, so a large stock-specific move stands in for
    "bad report / bad news"
  - PEERS: the same industry's other members with a smaller previous-day weight
  - measured: peers' mean abnormal return on the shock day (contagion) and on
    the NEXT day (the part that would be predictable), plus days 1-5
  - CONTROL: the same test when a SMALL stock (weight < 2%) has the shock --
    does the size of the stock matter, as the market intuition says?
  - DISCOVERY 2021-01-01..2023-12-31, CONFIRMATION 2024-01-01..2026-01-28.
    A next-day spillover counts as real only if, in the confirmation period,
    it has the discovery period's sign and |t| >= 2 (t over events).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d.config import load_config  # noqa: E402
from branch_d.data.loader import load_data  # noqa: E402
from branch_d.graph import _UNLABELLED  # noqa: E402

OUT = ROOT / "artifacts" / "relations"
HEAVY, SMALL, SHOCK, MIN_PEERS = 0.10, 0.02, 0.03, 5
PERIODS = {"discovery": ("2021-01-01", "2023-12-31"), "confirmation": ("2024-01-01", "2026-01-28")}


def share_panel(calendar: pd.DatetimeIndex, companies: list[str]) -> pd.DataFrame:
    sh = pd.read_csv(OUT / "shares_outstanding.csv", parse_dates=["available_from"])
    cols = {}
    for cid in companies:
        s = sh[sh.company_id == cid].drop_duplicates("available_from", keep="last")
        if s.empty:
            continue
        s = s.set_index("available_from").shares.sort_index()
        cols[cid] = s.reindex(calendar.union(s.index)).ffill().reindex(calendar).fillna(s.iloc[0])
    return pd.DataFrame(cols, index=calendar)


def group_weights(mcap: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    labelled = groups[~groups.str.strip().str.lower().isin(_UNLABELLED)]
    cols = [c for c in mcap.columns if c in labelled.index]
    m = mcap[cols]
    totals = m.T.groupby(labelled[cols]).transform("sum").T
    return m / totals


def summarise(ev: pd.DataFrame) -> dict:
    out = {}
    for col in ("peer_same_day", "peer_next_day", "peer_days_1_to_5", "leader_next_day"):
        x = ev[col].dropna()
        t = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else None
        out[col] = {"mean_pct": round(float(x.mean()) * 100, 3), "t": None if t is None else round(t, 2),
                    "share_negative": round(float((x < 0).mean()), 3), "n": int(len(x))}
    return out


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    data = load_data(cfg.data)
    stocks = data.frame[~data.frame.company_id.isin(data.macro_ids)]
    close = stocks.pivot(index="date", columns="company_id", values="close").reindex(data.calendar)
    meta = data.universe.set_index("company_id")
    shares = share_panel(data.calendar, list(close.columns))
    close = close[shares.columns]
    mcap = close * shares
    r = np.log(close).diff()
    w_prev = mcap.shift(1)
    both = r.notna() & w_prev.notna()
    market = (r.where(both, 0) * w_prev.where(both, 0)).sum(axis=1) / w_prev.where(both, 0).sum(axis=1)
    a = r.sub(market, axis=0)

    # STEP 1: latest weights
    w_ind = group_weights(mcap, meta.loc[mcap.columns, "industry"])
    w_sec = group_weights(mcap, meta.loc[mcap.columns, "sector"])
    last = mcap.index[-1]
    latest = pd.DataFrame({"symbol": meta.loc[mcap.columns, "symbol"],
                           "sector": meta.loc[mcap.columns, "sector"],
                           "industry": meta.loc[mcap.columns, "industry"],
                           "market_cap_cr": (mcap.loc[last] / 1e7).round(0),
                           "weight_in_industry_pct": (w_ind.loc[last] * 100).round(2),
                           "weight_in_sector_pct": (w_sec.loc[last] * 100).round(2)})
    latest = latest.dropna(subset=["market_cap_cr"])
    latest["rank_in_industry"] = latest.groupby("industry").market_cap_cr.rank(ascending=False).astype("Int64")
    latest = latest.sort_values(["industry", "rank_in_industry"])
    latest.to_csv(OUT / "stock_weights_latest.csv", index_label="company_id")

    # STEP 2: events
    wp = w_ind.shift(1)
    industry = meta.loc[w_ind.columns, "industry"]
    rows = []
    dates = list(a.index)
    for t_i in range(1, len(dates) - 5):
        t = dates[t_i]
        for ind, members in industry.groupby(industry).groups.items():
            members = list(members)
            wrow, arow = wp.loc[t, members], a.loc[t, members]
            for leader in members:
                wl, al = wrow[leader], arow[leader]
                if pd.isna(wl) or pd.isna(al) or abs(al) < SHOCK:
                    continue
                kind = "heavyweight" if wl >= HEAVY else "small" if wl < SMALL else None
                if kind is None:
                    continue
                peers = [p for p in members if p != leader and pd.notna(arow[p]) and pd.notna(wrow[p])
                         and (wrow[p] < wl if kind == "heavyweight" else True)]
                if len(peers) < MIN_PEERS:
                    continue
                nxt = a.iloc[t_i + 1][peers]
                five = a.iloc[t_i + 1:t_i + 6][peers].sum(min_count=1)
                rows.append({"date": t, "industry": ind, "leader": meta.at[leader, "symbol"], "kind": kind,
                             "direction": "negative" if al < 0 else "positive",
                             "leader_weight": wl, "leader_abnormal": al, "peers": len(peers),
                             "peer_same_day": arow[peers].mean(), "peer_next_day": nxt.mean(),
                             "peer_days_1_to_5": five.mean(), "leader_next_day": a.iloc[t_i + 1][leader]})
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "spillover_events.csv", index=False)

    results = {"rules": {"heavyweight_weight": HEAVY, "small_weight": SMALL, "shock_abnormal": SHOCK,
                         "min_peers": MIN_PEERS, "periods": PERIODS},
               "baseline_all_industry_days_next_day_mean_pct": round(float(a.stack().mean()) * 100, 4),
               "results": {}, "confirmed": {}}
    for period, (lo, hi) in PERIODS.items():
        sub = ev[(ev.date >= lo) & (ev.date <= hi)]
        for (kind, direction), g in sub.groupby(["kind", "direction"]):
            results["results"][f"{period}|{kind}|{direction}"] = summarise(g)
    for direction in ("negative", "positive"):
        d = results["results"].get(f"discovery|heavyweight|{direction}", {}).get("peer_next_day")
        c = results["results"].get(f"confirmation|heavyweight|{direction}", {}).get("peer_next_day")
        ok = bool(d and c and c["t"] is not None and np.sign(d["mean_pct"]) == np.sign(c["mean_pct"])
                  and abs(c["t"]) >= 2)
        results["confirmed"][f"heavyweight_{direction}_next_day"] = ok
    (OUT / "spillover_results.json").write_text(json.dumps(results, indent=2), newline="\n")
    print(json.dumps(results, indent=2))
    print(f"\nlatest weights -> {OUT / 'stock_weights_latest.csv'} ({len(latest)} stocks)")
    print(f"events -> {OUT / 'spillover_events.csv'} ({len(ev)})")


if __name__ == "__main__":
    main()
