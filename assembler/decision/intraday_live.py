"""Live intraday decisions, every 15 minutes during market hours.

One cycle:
  1. bars     each stock's last weeks of 1-minute bars (its live table) plus today's bars from
              the app's recorder (`live_bars_today`, written every few seconds while the broker
              session is active), resampled to 15 minutes exactly as in testing (`intraday.bars_panel`)
  2. Branch E fresh NSE announcements for the month, scored by the deployed Combo Loss heads
  3. Branch A each company's 15m model on today's bars (branch-a/score_live.py --today, its own
              TensorFlow environment and feature code)
  4. Branch D the deployable 15m relational model on the same bars (no refit)
  5. layer    the intraday features as trained (`intraday.build`), ranked within each bar, scored
              by models/intraday; the latest bar of every stock is sized by the Fuzzy Logic
              controller (period "intraday": stop 1 x / target 1.5 x the 1-hour ATR) and written to
              artifacts/live/intraday_latest.parquet, which the prediction service serves.
A position is only suggested when at least 4 bars (one hour) remain in the session.

    python -m assembler.decision.intraday_live --once     # one cycle now
    python -m assembler.decision.intraday_live --loop     # every 15 minutes, 09:30-15:15 IST

Branch A is OFF by default: scoring ~500 per-company TensorFlow models takes ~35 minutes on this
PC (far longer than a 15-minute bar), and it showed no skill on unseen data (intraday gate result).
Without it the model sees its inputs as missing, as in ~28 % of its training rows. --with-a turns
it back on (decisions then arrive one A-run late).
"""
from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from assembler.decision import branches as br
from assembler.decision.fuzzy import size_positions
from assembler.decision.intraday import ALIASES, BRANCH, INTRA, INTRA_IND, LIVE_DB, bars_panel
from assembler.decision.live import load_models, score
from assembler.decision.market import connect, indicators
from assembler.decision.settings import MODELS, OUT, REPO

LIVE = OUT / "live"
A_TODAY = REPO / "branch-a" / "artifacts" / "live_scores_today" / "15m"
A_PYTHON = REPO / "branch-a" / ".venv-tf312" / "Scripts" / "python.exe"
MODEL_PYTHON = Path(sys.executable)
LATEST_COLS = ["date", "symbol", "S", "rank_pct", "universe", "close_raw", "atr_raw", "e_risk_5d", "stop_pct",
               "target_pct", "risk_reward", "allocation", "fraction", "amount", "shares", "stop_price",
               "target_price", "bars_left"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _history(cur, symbols: list[str], history_days: int) -> pd.DataFrame:
    """Earlier sessions' 1-minute bars from each stock's live table (before today)."""
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s", (LIVE_DB,))
    tables = {r[0] for r in cur.fetchall()}
    today = pd.Timestamp.now().normalize()
    since = (today - pd.Timedelta(days=history_days)).to_pydatetime()
    parts = []
    for sym in symbols:
        for name in (ALIASES.get(sym), sym.lower(), re.sub(r"[^a-z0-9]", "", sym.lower())):
            if name and name in tables:
                cur.execute(f"SELECT `date`, `open`, `high`, `low`, `close`, `volume` FROM `{name}` "
                            "WHERE `date` >= %s AND `date` < %s", (since, today.to_pydatetime()))
                f = pd.DataFrame(cur.fetchall(), columns=["ts", "open", "high", "low", "close", "volume"])
                if len(f):
                    parts.append(f.assign(symbol=sym))
                break
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "symbol"])


def read_minutes(symbols: list[str], history_days: int = 45) -> pd.DataFrame:
    """Recent 1-minute bars for every symbol: earlier sessions from its live table (read once per day
    and cached -- they do not change during the session), plus today's bars from the recorder."""
    conn = connect()
    cur = conn.cursor()
    cur.execute(f"USE `{LIVE_DB}`")
    cache = LIVE / f"intraday_history_{pd.Timestamp.now():%Y%m%d}.parquet"
    if cache.exists():
        hist = pd.read_parquet(cache)
    else:
        hist = _history(cur, symbols, history_days)
        LIVE.mkdir(parents=True, exist_ok=True)
        hist.to_parquet(cache, index=False)
        for old in LIVE.glob("intraday_history_*.parquet"):
            if old != cache:
                old.unlink()
    hist = hist[hist["symbol"].isin(set(symbols))]
    cur.execute("SELECT symbol, bar_time, `open`, `high`, `low`, `close`, volume FROM live_bars_today "
                "WHERE DATE(bar_time) = CURDATE()")
    today = pd.DataFrame(cur.fetchall(), columns=["symbol", "ts", "open", "high", "low", "close", "volume"])
    conn.close()
    m = pd.concat([hist, today[today["symbol"].isin(set(symbols))]], ignore_index=True)
    m["minute"] = pd.to_datetime(m.pop("ts")).dt.floor("min")
    for c in ("open", "high", "low", "close", "volume"):
        m[c] = pd.to_numeric(m[c], errors="coerce").astype(np.float32)
    return m.dropna().sort_values("minute").drop_duplicates(["symbol", "minute"], keep="last").reset_index(drop=True)


def refresh_branch_e() -> None:
    """New announcements for this month, then score everything since yesterday."""
    root = REPO / "branch-e"
    since = (pd.Timestamp.now() - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    for cmd in ([str(MODEL_PYTHON), "backfill.py", "--start", pd.Timestamp.now().strftime("%Y-%m")],
                [str(MODEL_PYTHON), "-W", "ignore", "score_live.py", "--since", since]):
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            log(f"Branch E step failed ({' '.join(cmd[1:3])}): {r.stderr[-300:]}")


def run_branch_a(symbols: list[str]) -> None:
    syms = LIVE / "intraday_symbols.txt"
    syms.write_text("\n".join(symbols), encoding="utf-8")
    r = subprocess.run([str(A_PYTHON), "-u", "score_live.py", "--today", "--symbols-file", str(syms)],
                       cwd=REPO / "branch-a", capture_output=True, text=True, timeout=3000)
    tail = [l for l in r.stdout.splitlines() if l.startswith("DONE")]
    log(f"Branch A: {tail[-1] if tail else 'no summary'}{' (exit ' + str(r.returncode) + ')' if r.returncode else ''}")


def branch_d_scores(minutes: pd.DataFrame, cmap: dict) -> pd.DataFrame:
    """Deployable D 15m model on the same bars (branch-d/test_new_data.py's scorer)."""
    sys.path.insert(0, str(REPO / "branch-d"))
    from branch_d.config import load_config
    from branch_d.data.live import macro_daily
    from branch_d.data.loader import load_data
    from branch_d.data.weights import group_weights, share_panel
    from branch_d.pipeline_v2 import settings_from_yaml
    from branch_d.training.trainer import resolve_device
    from test_new_data import score_timeframe

    cfg_path = REPO / "branch-d" / "configs" / "v2.yaml"
    cfg, s = load_config(cfg_path), settings_from_yaml(cfg_path)
    cid_of = {v: k for k, v in cmap.items()}
    mins = minutes.assign(company_id=minutes["symbol"].map(cid_of)).dropna(subset=["company_id"])
    mins = mins[["company_id", "minute", "close", "volume"]]
    per_day = mins.groupby(mins["minute"].dt.normalize())["company_id"].nunique()
    calendar = pd.DatetimeIndex(per_day[per_day >= 200].index.sort_values())
    daily = (mins.sort_values("minute").groupby([mins["minute"].dt.normalize(), "company_id"])["close"].last()
             .unstack().reindex(calendar))
    shares = share_panel(calendar, list(daily.columns), s.shares_csv)
    mcap = daily[shares.columns] * shares
    uni = load_data(cfg.data).universe.set_index("company_id")
    w_ind = group_weights(mcap, uni.reindex(mcap.columns)["industry"].fillna("Unknown"))
    df = score_timeframe("15m", mins, calendar, mcap, w_ind, macro_daily(calendar), cfg, s, resolve_device(cfg.training.device))
    df["symbol"] = df["company_id"].astype(str).map(cmap)
    return df.rename(columns={"timestamp": "date", "p": "d_score", "percentile": "d_pct"})[["date", "symbol", "d_score", "d_pct"]]


def assemble(minutes: pd.DataFrame, d: pd.DataFrame, fund: float) -> pd.DataFrame:
    s = INTRA
    p = bars_panel(minutes, s.bar)
    cal = p.close.index
    day = pd.Series(cal.normalize(), index=cal)
    today = pd.Timestamp.now().normalize()
    ind = indicators(p)
    bar_no = pd.Series(cal, index=cal).groupby(day.values).cumcount()
    ind["bar_of_day"] = pd.DataFrame(np.repeat(bar_no.to_numpy()[:, None], p.close.shape[1], 1), index=cal, columns=p.close.columns)
    ind["ret_since_open"] = p.close / p.open.groupby(day.values).transform("first") - 1
    tr = pd.concat([(p.high - p.low), (p.high - p.close.shift(1)).abs(), (p.low - p.close.shift(1)).abs()]).groupby(level=0).max()
    # Each stock's OWN last 14 bars: a stock whose recording began late today has empty slots for
    # the morning, and a rolling window over the shared bar index would count those as missing.
    atr_bars = tr.where(p.close.notna()).apply(lambda col: col.dropna().rolling(14, min_periods=10).mean())
    atr_h = atr_bars.reindex(index=tr.index).ffill(limit=2) / p.close * math.sqrt(s.horizon)

    todays = cal[cal.normalize() == today]
    if len(todays) == 0:
        raise RuntimeError("no 15-minute bar recorded today yet")
    rows = pd.DataFrame([(t, sym) for t in todays for sym in p.close.columns], columns=["date", "symbol"])
    for name in INTRA_IND:
        rows = rows.merge(ind[name].stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    for name, frame in (("atr_raw", atr_h), ("close_raw", p.close)):
        rows = rows.merge(frame.stack().rename(name), left_on=["date", "symbol"], right_index=True, how="left")
    rows = rows.dropna(subset=["close_raw"])
    # 25 bars in a full session (09:15 .. 15:15): how many are still to come after this one
    rows["bars_left"] = 24 - ((rows["date"] - rows["date"].dt.normalize() - pd.Timedelta(hours=9, minutes=15))
                              // pd.Timedelta(minutes=15)).astype(int)

    a_parts = [pd.read_csv(f).assign(symbol=f.stem) for f in A_TODAY.glob("*.csv") if not f.name.startswith("_")]
    if a_parts:
        a = pd.concat(a_parts, ignore_index=True)
        a["date"] = pd.to_datetime(a["timestamp"])
        a = a.rename(columns={"p_BULLISH": "a_bull", "p_BEARISH": "a_bear"}).assign(a_edge=lambda x: x["a_bull"] - x["a_bear"])
        rows = rows.merge(a[["date", "symbol", "a_bull", "a_bear", "a_edge"]], on=["date", "symbol"], how="left")
    else:
        rows[["a_bull", "a_bear", "a_edge"]] = np.nan
    rows = rows.merge(d, on=["date", "symbol"], how="left")

    e_path = REPO / "branch-e" / "artifacts" / "live" / "scores.parquet"
    e = pd.read_parquet(e_path, columns=["symbol", "published", "risk"]) if e_path.exists() else pd.DataFrame(columns=["symbol", "published", "risk"])
    e["published"] = pd.to_datetime(e["published"])
    # Exactly as in training (intraday.build): the latest announcement published before the bar's
    # close, counted only if it came after the previous day's 15:30 close.
    rows["bar_end"] = rows["date"] + pd.Timedelta(minutes=15)
    rows["since"] = rows["date"].dt.normalize() - pd.Timedelta(hours=8, minutes=30)
    rows = pd.merge_asof(rows.sort_values("bar_end"), e.sort_values("published").rename(columns={"published": "pub"}),
                         left_on="bar_end", right_on="pub", by="symbol", direction="backward")
    rows["e_risk_today"] = rows["risk"].where(rows["pub"] > rows["since"], 0.0).fillna(0.0)
    rows = rows.drop(columns=["bar_end", "since", "pub", "risk"])

    feats = list(BRANCH) + list(INTRA_IND)
    rows[feats] = rows.groupby("date")[feats].rank(pct=True)
    models, meta = load_models(MODELS / "intraday")
    rows["S"] = score(models, meta["features"], rows)
    rows["e_risk_5d"] = rows["e_risk_today"]

    last = rows.sort_values("date").groupby("symbol").tail(1)
    last = last[last["date"] == last["date"].max()]            # only stocks that have the newest bar
    out = size_positions(last, fund, "intraday")
    out["rank_pct"] = out["S"].rank(pct=True)
    out["universe"] = len(out)
    no_trade = (out["S"] < s.min_confidence) | (out["bars_left"] < s.horizon)
    out.loc[no_trade, ["allocation", "fraction", "amount"]] = 0.0
    out.loc[no_trade, "shares"] = 0
    LIVE.mkdir(parents=True, exist_ok=True)
    tmp = LIVE / "intraday_latest.tmp.parquet"
    out[LATEST_COLS].to_parquet(tmp, index=False)
    os.replace(tmp, LIVE / "intraday_latest.parquet")
    rows[["date", "symbol", "S", "a_edge", "d_score", "e_risk_today"]].to_parquet(LIVE / "intraday_today_scores.parquet", index=False)
    return out


def cycle(fund: float, with_a: bool = True, with_e: bool = True) -> None:
    t0 = time.time()
    cmap = br.symbol_map()
    conn = connect()
    cur = conn.cursor()
    cur.execute(f"SELECT symbol FROM `{LIVE_DB}`.live_watchlist")
    recorded = {r[0] for r in cur.fetchall()}
    conn.close()
    symbols = sorted(set(cmap.values()) & recorded)
    minutes = read_minutes(symbols)
    today_n = minutes.loc[minutes["minute"].dt.normalize() == pd.Timestamp.now().normalize(), "symbol"].nunique()
    log(f"bars: {len(minutes):,} minutes for {minutes['symbol'].nunique()} stocks; {today_n} recorded today")
    if with_e:
        refresh_branch_e()
    if with_a:
        run_branch_a(symbols)
    d = branch_d_scores(minutes, cmap)
    out = assemble(minutes, d, fund)
    buys = int((out["shares"] > 0).sum())
    log(f"intraday decisions at {pd.Timestamp(out['date'].max()):%H:%M} bar for {len(out)} stocks, {buys} buys "
        f"({time.time() - t0:.0f}s)")


def in_session(now: datetime) -> bool:
    return now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) <= (15, 15)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fund", type=float, default=1_000_000.0)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--loop", action="store_true")
    ap.add_argument("--with-a", action="store_true", help="also run Branch A (~35 min per cycle on this PC)")
    a = ap.parse_args()
    if a.once:
        cycle(a.fund, with_a=a.with_a)
        return
    while True:
        now = datetime.now()
        if in_session(now):
            try:
                cycle(a.fund, with_a=a.with_a)
            except Exception as exc:          # the loop must survive one bad cycle
                log(f"cycle failed: {exc!r}")
        # wake one minute after the next quarter-hour bar closes
        nxt = (now.replace(second=0, microsecond=0) + timedelta(minutes=15 - now.minute % 15)) + timedelta(minutes=1)
        time.sleep(max(30.0, (nxt - datetime.now()).total_seconds()))


if __name__ == "__main__":
    main()
