"""Read-only access to the live capture database `stock_market_new_data`.

Stocks: one table per company of 1-minute bars (timestamps carry the capture second,
e.g. 09:15:58 is the 09:15 minute). They are floored to the minute and resampled within
each session exactly as Branch C built the training bars (label and close on the left,
default origin), so 45m and 1h bars start at 09:00 as in training.

Macro: MCX crude and gold futures and NSE USDINR futures (com_crudeoil, com_gold,
cur_usdinr). Training used WTI crude, gold and USDINR spot series; the MCX / NSE
contracts are the closest instruments this database holds. The macro timing rule is
kept: the value on Indian date t is the last close dated strictly before t.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from branch_d.config import BRANCH_ROOT
from branch_d.data.bars import Bars

LIVE_DB = "stock_market_new_data"
SECRETS = BRANCH_ROOT.parent / "secrets.local.ps1"
RULES = {"3m": "3min", "5m": "5min", "15m": "15min", "45m": "45min", "1h": "1h", "1d": "1D"}
# Training company_id -> live table, where the names differ.
TABLE_ALIASES = {"360one_minute": "360one", "bajaj-auto": "bajajauto", "nam-india": "namindia"}
MACRO_TABLES = {"macro:CRUDEOIL": "com_crudeoil", "macro:GOLD": "com_gold", "macro:USDINR": "cur_usdinr"}
AGG = {"close": "last", "volume": "sum"}


def connect(database: str = LIVE_DB):
    import pymysql
    pw = os.environ.get("BRANCH_A_MYSQL_PASSWORD")
    if not pw and SECRETS.exists():
        m = re.search(r'BRANCH_A_MYSQL_PASSWORD\s*=\s*"([^"]*)"', SECRETS.read_text(encoding="utf-8"))
        pw = m.group(1) if m else None
    return pymysql.connect(host=os.environ.get("BRANCH_A_MYSQL_HOST", "localhost"),
                           port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                           user=os.environ.get("BRANCH_A_MYSQL_USER", "root"),
                           password=pw, database=database, connect_timeout=10)


def read_minutes(companies: list[str], cache: Path | None = None) -> pd.DataFrame:
    """Long frame (company_id, minute, close, volume) for the training company ids."""
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    conn = connect()
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s", (LIVE_DB,))
    tables = {r[0] for r in cur.fetchall()}
    parts = []
    for cid in companies:
        table = TABLE_ALIASES.get(cid, cid)
        if table not in tables:
            continue
        cur.execute(f"SELECT `date`, `close`, `volume` FROM `{table}` ORDER BY `date`")
        f = pd.DataFrame(cur.fetchall(), columns=["ts", "close", "volume"])
        if f.empty:
            continue
        f["company_id"] = cid
        parts.append(f)
    conn.close()
    out = pd.concat(parts, ignore_index=True)
    out["minute"] = pd.to_datetime(out.pop("ts")).dt.floor("min")
    out["close"] = pd.to_numeric(out["close"], errors="coerce").astype(np.float32)
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").astype(np.float32)
    out = out.dropna().drop_duplicates(["company_id", "minute"], keep="last")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache, index=False)
    return out


def minutes_to_bars(minutes: pd.DataFrame, tf: str) -> Bars:
    """Resample within each session (no bar spans the overnight gap), keep traded bars."""
    m = minutes[(minutes["volume"] > 0) & (minutes["close"] > 0)]
    closes, volumes = {}, {}
    for cid, g in m.groupby("company_id"):
        g = g.set_index("minute").sort_index()[["close", "volume"]]
        days = [d.resample(RULES[tf], label="left", closed="left").agg(AGG).dropna(subset=["close"])
                for _, d in g.groupby(g.index.date)]
        b = pd.concat(days)
        b = b[b["volume"] > 0]
        if tf == "1d":
            b.index = b.index.normalize()
        closes[cid], volumes[cid] = b["close"], b["volume"]
    close = pd.DataFrame(closes).sort_index()
    volume = pd.DataFrame(volumes).reindex(index=close.index, columns=close.columns)
    return Bars(tf=tf, close=close.astype(np.float32), volume=volume.astype(np.float32),
                day=close.index.normalize())


def macro_daily(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Per calendar date, each macro's last close dated strictly before that date."""
    conn = connect()
    cur = conn.cursor()
    cols = {}
    for node, table in MACRO_TABLES.items():
        cur.execute(f"SELECT `date`, `close` FROM `{table}` ORDER BY `date`")
        f = pd.DataFrame(cur.fetchall(), columns=["ts", "close"])
        if f.empty:
            cols[node] = pd.Series(np.nan, index=calendar)
            continue
        f["ts"] = pd.to_datetime(f["ts"])
        f["close"] = pd.to_numeric(f["close"], errors="coerce")
        daily = f.dropna().groupby(f["ts"].dt.normalize())["close"].last().sort_index()
        pos = daily.index.searchsorted(calendar, side="left") - 1
        vals = np.where(pos >= 0, daily.to_numpy()[np.clip(pos, 0, None)], np.nan)
        cols[node] = pd.Series(vals, index=calendar)
    conn.close()
    return pd.DataFrame(cols)
