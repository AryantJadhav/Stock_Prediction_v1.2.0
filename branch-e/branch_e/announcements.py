"""NSE announcements -> the trading day whose price move they can explain, and its label.

THE TIMING RULE (the leak guard). A day's return runs from the previous close to the
day's close. An announcement may only be labelled with a day whose WHOLE return window
starts after the announcement was public, or started before it with no trading in
between:
  - published before 09:15 on a trading day d  -> reaction day d
        (window close(d-1) -> close(d); nothing traded between close(d-1) and publication)
  - published 09:15-15:30 on trading day d      -> the next trading day
        (day d already traded before the news; using it would label the news with the
        move that may have caused it -- e.g. an exchange "clarification" after a crash)
  - published after 15:30, or on a non-trading day -> the next trading day
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from branch_e.prices import Prices
from branch_e.settings import ANNOUNCEMENTS_DIR, SETTINGS, Settings

TIME_FORMAT = "%d-%b-%Y %H:%M:%S"


def load_announcements(folder: Path = ANNOUNCEMENTS_DIR) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(folder) / "*.csv")))
    cols = ["news_id", "symbol", "company", "category", "headline", "announced_at"]
    df = pd.concat((pd.read_csv(f, usecols=cols, dtype=str) for f in files), ignore_index=True)
    df = df.drop_duplicates("news_id")
    df["published"] = pd.to_datetime(df["announced_at"], format=TIME_FORMAT, errors="coerce")
    df["category"] = df["category"].fillna("").str.strip()
    df["headline"] = df["headline"].fillna("").str.strip()
    df["symbol"] = df["symbol"].fillna("").str.strip().str.upper()
    return df.dropna(subset=["published"]).loc[lambda x: x["symbol"] != ""].reset_index(drop=True)


def drop_routine(df: pd.DataFrame, s: Settings = SETTINGS) -> pd.DataFrame:
    return df[~df["category"].str.lower().isin(s.routine)].reset_index(drop=True)


def session_bucket(published: pd.Series, s: Settings = SETTINGS) -> pd.Series:
    t = published.dt.time
    return np.select([t < s.open_time, t < s.close_time], ["pre_open", "in_session"], "after_close")


def reaction_day(published: pd.Series, calendar: pd.DatetimeIndex, s: Settings = SETTINGS) -> pd.Series:
    """The trading day whose close-to-close return the announcement may explain (see module doc)."""
    day = published.dt.normalize()
    left = calendar.searchsorted(day, side="left")
    right = calendar.searchsorted(day, side="right")
    same_day = (left < len(calendar)) & (calendar[np.minimum(left, len(calendar) - 1)] == day.values)
    pre_open = (published.dt.time < s.open_time).to_numpy()
    pos = np.where(same_day & pre_open, left, right)
    out = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    ok = pos < len(calendar)
    out[ok] = calendar[pos[ok]]
    return out


def attach_labels(df: pd.DataFrame, prices: Prices, s: Settings = SETTINGS) -> pd.DataFrame:
    """Reaction day, its abnormal return, liquidity and the crash label for each announcement."""
    out = df.copy()
    out["session"] = session_bucket(out["published"], s)
    out["reaction_day"] = reaction_day(out["published"], prices.calendar, s)
    out = out.dropna(subset=["reaction_day"])
    ab = prices.abnormal.stack(future_stack=True).rename("abnormal")
    lq = prices.liquid.stack(future_stack=True).rename("liquid")
    keys = pd.MultiIndex.from_arrays([out["reaction_day"], out["symbol"]])
    out["abnormal"] = ab.reindex(keys).to_numpy()
    out["liquid"] = lq.reindex(keys).fillna(False).to_numpy().astype(bool)
    out = out[out["liquid"] & out["abnormal"].notna()].copy()
    out["crash"] = (out["abnormal"] <= s.crash_threshold).astype(np.int8)
    out["text"] = (out["category"] + ". " + out["headline"]).str.slice(0, 1000)
    return out.reset_index(drop=True)


def split_of(day: pd.Series, calendar: pd.DatetimeIndex, s: Settings = SETTINGS) -> pd.Series:
    """train / val / test by reaction day, with `embargo_days` trading days dropped before
    the validation and test starts."""
    def embargo_start(start):
        i = calendar.searchsorted(pd.Timestamp(start))
        return calendar[max(i - s.embargo_days, 0)]
    v0, t0 = pd.Timestamp(s.val_start), pd.Timestamp(s.test_start)
    ev, et = embargo_start(s.val_start), embargo_start(s.test_start)
    return pd.Series(np.select(
        [day < ev, (day >= v0) & (day < et), day >= t0], ["train", "val", "test"], "embargo"), index=day.index)
