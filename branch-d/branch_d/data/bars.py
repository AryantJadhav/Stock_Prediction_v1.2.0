"""Bars for the project's six timeframes, on the repaired calendar.

Bars are read from branch-c/data/<tf>/<company>.parquet, kept only on trading dates of
the repaired calendar (branch_d/data/quality.py), and only where the bar traded.
Intraday returns stay inside one session: the first bar of a day has no return, so the
overnight move never enters a feature or a label. 1d returns run between consecutive
trading days.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from branch_d.config import BRANCH_ROOT

DATA_DIR = BRANCH_ROOT.parent / "branch-c" / "data"
TIMEFRAMES = ("3m", "5m", "15m", "45m", "1h", "1d")


@dataclass
class Bars:
    tf: str
    close: pd.DataFrame      # [bar x company], float32, NaN where no traded bar
    volume: pd.DataFrame
    day: pd.DatetimeIndex    # trading date of each bar

    @property
    def intraday(self) -> bool:
        return self.tf != "1d"


def load_bars(tf: str, companies: list[str], calendar: pd.DatetimeIndex,
              data_dir: Path = DATA_DIR) -> Bars:
    keep = set(calendar)
    closes, volumes = {}, {}
    for cid in companies:
        path = Path(data_dir) / tf / f"{cid}.parquet"
        if not path.exists():
            continue
        d = pd.read_parquet(path, columns=["timestamp", "close", "volume"])
        ts = pd.to_datetime(d["timestamp"])
        ok = ts.dt.normalize().isin(keep) & (d["volume"] > 0) & (d["close"] > 0)
        idx = pd.DatetimeIndex(ts[ok])
        c = pd.Series(d.loc[ok, "close"].to_numpy(np.float32), index=idx)
        v = pd.Series(d.loc[ok, "volume"].to_numpy(np.float32), index=idx)
        dup = idx.duplicated(keep="last")
        closes[cid], volumes[cid] = c[~dup], v[~dup]
    close = pd.DataFrame(closes).sort_index()
    volume = pd.DataFrame(volumes).reindex(index=close.index, columns=close.columns)
    return Bars(tf=tf, close=close, volume=volume, day=close.index.normalize())


def first_bar_of_day(day: pd.DatetimeIndex) -> np.ndarray:
    return np.r_[True, day[1:] != day[:-1]]


def bar_returns(bars: Bars) -> pd.DataFrame:
    lc = np.log(bars.close)
    r = lc - lc.shift(1)
    if bars.intraday:
        r.iloc[first_bar_of_day(bars.day)] = np.nan
    return r


def previous_day_rows(daily: pd.DataFrame, day: pd.DatetimeIndex) -> pd.DataFrame:
    """For each bar, the row of `daily` dated strictly before the bar's day (NaN if none)."""
    daily = daily.sort_index()
    pos = daily.index.searchsorted(day, side="left") - 1
    out = daily.to_numpy(np.float64)[np.clip(pos, 0, None)]
    out[pos < 0] = np.nan
    return pd.DataFrame(out, index=day, columns=daily.columns)


def abnormal_returns(r: pd.DataFrame, day: pd.DatetimeIndex,
                     daily_mcap: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return minus the cap-weighted market's return in the same bar.

    Weights are the previous trading day's market caps, so nothing in a bar's market
    return depends on prices after that bar.
    """
    # A stock with no share count has no cap: it gets an abnormal return but no market weight.
    w = previous_day_rows(daily_mcap, day).reindex(columns=r.columns).to_numpy(np.float64)
    rv = r.to_numpy(np.float64)
    ok = np.isfinite(rv) & np.isfinite(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        market = np.where(ok, rv * w, 0).sum(1) / np.where(ok, w, 0).sum(1)
    market = pd.Series(market, index=r.index)
    return r.sub(market, axis=0), market
