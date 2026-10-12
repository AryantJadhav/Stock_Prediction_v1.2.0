"""Daily prices from NSE's official bhavcopy (stock_data.nse_bhavcopy_daily).

A day's return is close / previous close - 1, where the previous close is the one NSE
prints in the same file -- NSE adjusts it on ex-dates, so splits and bonuses do not show
up as crashes. The market's return is the median return of the liquid stocks that day,
and a stock's abnormal return is its return minus that.

Liquidity is point-in-time: the median turnover of the 20 trading days BEFORE a day.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from branch_e.settings import REPO_ROOT, SETTINGS, Settings

MAX_ABS_RETURN = 0.40      # larger one-day moves are treated as data / corporate-action errors
MIN_STOCKS_PER_DAY = 1000  # a date counts as a trading day only if the file is complete


@dataclass
class Prices:
    calendar: pd.DatetimeIndex        # trading days
    ret: pd.DataFrame                 # [day x symbol] close-to-close return, NaN if not traded
    abnormal: pd.DataFrame            # ret minus the market's median return that day
    liquid: pd.DataFrame              # [day x symbol] bool: passed the turnover filter that day
    market: pd.Series                 # median return of liquid stocks


def connect():
    import pymysql
    pw = os.environ.get("BRANCH_A_MYSQL_PASSWORD")
    secrets = REPO_ROOT / "secrets.local.ps1"
    if not pw and secrets.exists():
        m = re.search(r'BRANCH_A_MYSQL_PASSWORD\s*=\s*"([^"]*)"', secrets.read_text(encoding="utf-8"))
        pw = m.group(1) if m else None
    return pymysql.connect(host=os.environ.get("BRANCH_A_MYSQL_HOST", "localhost"),
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ.get("BRANCH_A_MYSQL_USER", "root"),
                           password=pw, database="stock_data", connect_timeout=10)


def read_bhavcopy(s: Settings = SETTINGS) -> pd.DataFrame:
    conn = connect()
    marks = ", ".join(["%s"] * len(s.series))
    df = pd.read_sql(f"SELECT trade_date, symbol, series, close, prev_close, turnover "
                     f"FROM nse_bhavcopy_daily WHERE series IN ({marks})", conn, params=list(s.series))
    conn.close()
    return df


def build_prices(raw: pd.DataFrame, s: Settings = SETTINGS) -> Prices:
    df = raw.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for c in ("close", "prev_close", "turnover"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    # One row per symbol per day; EQ wins over the trade-to-trade series.
    rank = {name: i for i, name in enumerate(s.series)}
    df = df.assign(_r=df["series"].map(rank)).sort_values(["trade_date", "symbol", "_r"])
    df = df.drop_duplicates(["trade_date", "symbol"], keep="first")

    per_day = df.groupby("trade_date")["symbol"].size()
    calendar = pd.DatetimeIndex(per_day[per_day >= MIN_STOCKS_PER_DAY].index.sort_values())
    df = df[df["trade_date"].isin(calendar)]

    with np.errstate(divide="ignore", invalid="ignore"):
        df["ret"] = df["close"] / df["prev_close"] - 1.0
    df.loc[~np.isfinite(df["ret"]) | (df["ret"].abs() > MAX_ABS_RETURN), "ret"] = np.nan

    ret = df.pivot(index="trade_date", columns="symbol", values="ret").reindex(calendar)
    turnover = df.pivot(index="trade_date", columns="symbol", values="turnover").reindex(calendar)
    prior = turnover.shift(1).rolling(s.turnover_window, min_periods=s.turnover_window // 2).median()
    liquid = (prior >= s.min_turnover) & ret.notna()

    market = ret.where(liquid).median(axis=1)
    abnormal = ret.sub(market, axis=0)
    return Prices(calendar=calendar, ret=ret, abnormal=abnormal, liquid=liquid, market=market)
