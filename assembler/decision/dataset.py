"""The short-term decision table: one row per (decision date, stock).

Rows are the dates where Branch B has out-of-sample forecasts (its walk-forward test
windows), for the stocks Branch B covers. Features are every branch's output known at the
close of t plus technical indicators at the close of t; all are turned into within-date
percentile ranks (0-1) so a model trained in one market regime reads the same in another.
Missing branch outputs stay missing (XGBoost handles them). Raw ATR and price are kept for
position sizing; targets are forward-looking and never used as features.
"""
from __future__ import annotations

import pandas as pd

from assembler.decision import branches as br
from assembler.decision.market import INDICATORS, build_panel, forward_abnormal, indicators, read_bhavcopy
from assembler.decision.settings import SHORT, ShortTerm

BRANCH_FEATURES = ("b_p1", "b_p5", "b_p10", "c_pred", "d_full", "d_nograph", "e_risk", "e_count", "e_risk_5d")


def build(s: ShortTerm = SHORT, log=print) -> tuple[pd.DataFrame, object]:
    cmap = br.symbol_map()
    b = br.branch_b(cmap)
    universe = sorted(b["symbol"].unique())
    panel = build_panel(read_bhavcopy(universe))
    cal = panel.close.index
    log(f"prices: {len(cal)} days {cal.min().date()} -> {cal.max().date()}, {panel.close.shape[1]} stocks")

    rows = b[b["date"].isin(cal)].copy()
    for frame in (br.branch_c(cmap), br.branch_d(cmap)):
        rows = rows.merge(frame, on=["date", "symbol"], how="left")
    e = br.branch_e(cal)
    e_wide = e.pivot(index="date", columns="symbol", values="e_risk").reindex(cal)
    e5 = e_wide.rolling(5, min_periods=1).max().stack().rename("e_risk_5d").reset_index()
    e5.columns = ["date", "symbol", "e_risk_5d"]
    rows = rows.merge(e, on=["date", "symbol"], how="left").merge(e5, on=["date", "symbol"], how="left")
    # E's scores exist only from its own out-of-sample periods (2024 on); before that its
    # columns stay missing rather than 0. Inside them, "no announcement" means no news risk.
    e_live = rows["date"] >= e["date"].min()
    rows.loc[e_live, "e_count"] = rows.loc[e_live, "e_count"].fillna(0)

    ind = indicators(panel)
    for name in INDICATORS:
        st = ind[name].stack().rename(name)
        rows = rows.merge(st, left_on=["date", "symbol"], right_index=True, how="left")
    raw = {"atr_raw": ind["atr_pct_14"], "close_raw": panel.close_actual}
    for name, frame in raw.items():
        rows = rows.merge(frame.stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    for h in s.horizons_reported:
        tgt = forward_abnormal(panel, h, universe).stack().rename(f"fwd_{h}")
        rows = rows.merge(tgt, left_on=["date", "symbol"], right_index=True, how="left")

    features = list(BRANCH_FEATURES) + list(INDICATORS)
    rows[features] = rows.groupby("date")[features].rank(pct=True)
    rows = rows.dropna(subset=[f"fwd_{s.horizon}"]).sort_values(["date", "symbol"]).reset_index(drop=True)
    rows["y"] = (rows[f"fwd_{s.horizon}"] > 0).astype(int)
    log(f"rows: {len(rows):,} ({rows['date'].nunique()} dates x ~{len(rows) // max(rows['date'].nunique(), 1)} stocks); "
        f"coverage C {rows['c_pred'].notna().mean():.0%}, D {rows['d_full'].notna().mean():.0%}, "
        f"E {rows['e_risk_5d'].notna().mean():.0%}")
    return rows, panel
