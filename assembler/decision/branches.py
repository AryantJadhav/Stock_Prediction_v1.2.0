"""Every branch's out-of-sample output, keyed by (decision date, NSE symbol).

The decision date t means "known at the close of t". Each branch's own timing:
- B: `date` is the forecast origin (last known close)                     -> t = date
- C: `timestamp` is the forecast origin                                    -> t = timestamp
- D: `day` is the bar whose close the score was made at                    -> t = day
- E: an announcement is known at the close of t if published by 15:30 on t; one published
     after 15:30, or on a non-trading day, is first usable at the close of the next
     trading day.
Only out-of-sample outputs are used (each branch's own walk-forward / test periods).
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from assembler.decision.settings import B_SCORED, C_PRED, CORPUS, D_SCORES, E_SCORES

CLOSE = pd.Timestamp("1970-01-01 15:30").time()


def symbol_map() -> dict[str, str]:
    u = pd.read_parquet(CORPUS, columns=["company_id", "symbol"]).drop_duplicates("company_id")
    return dict(zip(u["company_id"].astype(str), u["symbol"].astype(str)))


def branch_b(cmap: dict) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(B_SCORED / "fold_*_scored.parquet"))):
        d = pd.read_parquet(f, columns=["date", "company_id", "p1", "p5", "p10"])
        d["b_fold"] = int(f.rsplit("_", 2)[-2])
        parts.append(d)
    b = pd.concat(parts, ignore_index=True)
    b["symbol"] = b["company_id"].astype(str).map(cmap)
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    return (b.dropna(subset=["symbol"]).rename(columns={"p1": "b_p1", "p5": "b_p5", "p10": "b_p10"})
            .drop_duplicates(["date", "symbol"])[["date", "symbol", "b_fold", "b_p1", "b_p5", "b_p10"]])


def branch_c(cmap: dict) -> pd.DataFrame:
    c = pd.read_parquet(C_PRED, columns=["company_id", "timestamp", "pred"])
    c["symbol"] = c["company_id"].astype(str).map(cmap)
    c["date"] = pd.to_datetime(c["timestamp"]).dt.normalize()
    return c.dropna(subset=["symbol"]).rename(columns={"pred": "c_pred"}).drop_duplicates(
        ["date", "symbol"])[["date", "symbol", "c_pred"]]


def branch_d(cmap: dict) -> pd.DataFrame:
    d = pd.read_parquet(D_SCORES, columns=["day", "company_id", "full", "no_graph"])
    d["symbol"] = d["company_id"].astype(str).map(cmap)
    d["date"] = pd.to_datetime(d["day"]).dt.normalize()
    return d.dropna(subset=["symbol"]).rename(columns={"full": "d_full", "no_graph": "d_nograph"}).drop_duplicates(
        ["date", "symbol"])[["date", "symbol", "d_full", "d_nograph"]]


def decision_day(published: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """The first trading day at whose close the announcement was already public."""
    day = published.dt.normalize()
    left = calendar.searchsorted(day, side="left")
    right = calendar.searchsorted(day, side="right")
    n = len(calendar)
    same = (left < n) & (calendar[np.minimum(left, n - 1)] == day.values)
    by_close = (published.dt.time <= CLOSE).to_numpy()
    pos = np.where(same & by_close, left, right)
    out = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    ok = pos < n
    out[ok] = calendar[pos[ok]]
    return out


def branch_e(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Branch E (deployed Combo Loss head): the day's highest news-risk score and count."""
    e = pd.read_parquet(E_SCORES, columns=["symbol", "published", "score_combo"])
    e["date"] = decision_day(pd.to_datetime(e["published"]), calendar)
    e = e.dropna(subset=["date"])
    return (e.groupby(["date", "symbol"]).agg(e_risk=("score_combo", "max"), e_count=("score_combo", "size"))
            .reset_index())
