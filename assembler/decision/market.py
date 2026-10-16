"""Daily prices (NSE bhavcopy), technical indicators and forward targets.

Prices are put on an adjusted scale by chaining NSE's own daily returns (close / NSE's
previous close, which NSE adjusts on ex-dates), so splits and bonuses do not look like
crashes. Every indicator on day t uses data up to and including the close of t only.
Targets look forward from the close of t; they are never used as features.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from assembler.decision.settings import REPO

MAX_ABS_RETURN = 0.40
INDICATORS = ("mom_5", "mom_10", "mom_20", "mom_60", "mom_120", "rev_1", "vol_20", "vol_60",
              "rsi_14", "macd_hist", "bb_pctb_20", "atr_pct_14", "dist_sma_20", "dist_sma_50",
              "dist_sma_200", "dist_52w_high", "dist_52w_low", "volume_z_20", "turnover_20",
              "gap", "range_pct")


def connect():
    import pymysql
    pw = os.environ.get("BRANCH_A_MYSQL_PASSWORD")
    secrets = REPO / "secrets.local.ps1"
    if not pw and secrets.exists():
        m = re.search(r'BRANCH_A_MYSQL_PASSWORD\s*=\s*"([^"]*)"', secrets.read_text(encoding="utf-8"))
        pw = m.group(1) if m else None
    return pymysql.connect(host=os.environ.get("BRANCH_A_MYSQL_HOST", "localhost"),
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ.get("BRANCH_A_MYSQL_USER", "root"),
                           password=pw, database="stock_data", connect_timeout=10)


@dataclass
class Panel:
    """Wide [date x symbol] frames on the adjusted scale."""
    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    open: pd.DataFrame
    volume: pd.DataFrame
    turnover: pd.DataFrame
    ret: pd.DataFrame
    close_actual: pd.DataFrame        # NSE's printed close (for share counts), not adjusted


def read_bhavcopy(symbols: list[str] | None = None) -> pd.DataFrame:
    conn = connect()
    sql = ("SELECT trade_date, symbol, series, open, high, low, close, prev_close, volume, turnover "
           "FROM nse_bhavcopy_daily WHERE series IN ('EQ','BE','BZ')")
    df = pd.read_sql(sql, conn)
    conn.close()
    if symbols is not None:
        df = df[df["symbol"].isin(set(symbols))]
    return df


def build_panel(raw: pd.DataFrame) -> Panel:
    df = raw.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for c in ("open", "high", "low", "close", "prev_close", "volume", "turnover"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    order = {"EQ": 0, "BE": 1, "BZ": 2}
    df = (df.assign(_r=df["series"].map(order)).sort_values(["trade_date", "symbol", "_r"])
          .drop_duplicates(["trade_date", "symbol"], keep="first"))
    per_day = df.groupby("trade_date")["symbol"].size()
    days = per_day[per_day >= max(50, int(per_day.median() * 0.5))].index
    df = df[df["trade_date"].isin(days)]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["ret"] = df["close"] / df["prev_close"] - 1.0
    df.loc[~np.isfinite(df["ret"]) | (df["ret"].abs() > MAX_ABS_RETURN), "ret"] = np.nan

    piv = lambda c: df.pivot(index="trade_date", columns="symbol", values=c).sort_index()
    ret = piv("ret")
    close_raw = piv("close")
    idx = (1 + ret.fillna(0)).cumprod().where(close_raw.notna())   # adjusted close index
    factor = idx / close_raw                                         # today's adjustment
    return Panel(close=idx, high=piv("high") * factor, low=piv("low") * factor,
                 open=piv("open") * factor, volume=piv("volume"), turnover=piv("turnover"), ret=ret,
                 close_actual=close_raw)


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def indicators(p: Panel) -> dict[str, pd.DataFrame]:
    c, h, l, o = p.close, p.high, p.low, p.open
    out = {}
    for n in (5, 10, 20, 60, 120):
        out[f"mom_{n}"] = c / c.shift(n) - 1
    out["rev_1"] = p.ret
    out["vol_20"] = p.ret.rolling(20, min_periods=15).std()
    out["vol_60"] = p.ret.rolling(60, min_periods=40).std()
    out["rsi_14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    m20, s20 = c.rolling(20, min_periods=15).mean(), c.rolling(20, min_periods=15).std()
    out["bb_pctb_20"] = (c - (m20 - 2 * s20)) / (4 * s20)
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()]).groupby(level=0).max()
    out["atr_pct_14"] = tr.rolling(14, min_periods=10).mean() / c
    for n in (20, 50, 200):
        out[f"dist_sma_{n}"] = c / c.rolling(n, min_periods=int(n * 0.75)).mean() - 1
    out["dist_52w_high"] = c / c.rolling(250, min_periods=120).max() - 1
    out["dist_52w_low"] = c / c.rolling(250, min_periods=120).min() - 1
    lv = np.log(p.volume.where(p.volume > 0))
    out["volume_z_20"] = (lv - lv.rolling(20, min_periods=15).mean()) / lv.rolling(20, min_periods=15).std()
    out["turnover_20"] = np.log(p.turnover.rolling(20, min_periods=15).median())
    out["gap"] = o / c.shift(1) - 1
    out["range_pct"] = (h - l) / c
    return out


def forward_abnormal(p: Panel, h: int, universe: list[str]) -> pd.DataFrame:
    """Return from the close of t to the close of t+h, minus the median of the universe."""
    c = p.close.reindex(columns=universe)
    fwd = c.shift(-h) / c - 1
    return fwd.sub(fwd.median(axis=1), axis=0)
