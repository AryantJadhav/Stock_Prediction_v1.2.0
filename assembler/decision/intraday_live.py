"""Live intraday decisions for the next 5, 15 and 45 minutes.

Every 5 minutes in market hours (one minute after each 5-minute bar closes):
  1. bars     each stock's earlier sessions (its live table, read once per day and cached) plus
              today's 1-minute bars from the app's recorder (`live_bars_today`, written while the
              broker session is active). A bar still being formed is never used.
  2. Branch E fresh NSE announcements, scored by the deployed Combo Loss heads (every 15 minutes)
  3. Branch D the deployable relational model for the horizon's bar size (5m or 15m), no refit
  4. layer    `intraday_multi.build_rows` -- the SAME feature builder the models were tested with --
              for today's bars, scored by models/intraday_<h>; each stock's latest bar is sized by
              the Fuzzy Logic controller -- a buy when S >= 0.55, a short sale (sold first, bought
              back the same day) when S <= 0.45 -- and written to
              artifacts/live/intraday_<h>_latest.parquet, which the prediction service serves.
The 5-minute horizon is refreshed every cycle; 15 and 45 minutes when a 15-minute bar has closed.
No position is suggested when the look-ahead would run past the session's end.
  5. paper    the 5-minute buys are traded by a Rs 1 lakh paper account (paper_live), replayed
              on the recorded bars every cycle and once more after the close (the Live P&L page).

    python -m assembler.decision.intraday_live --once     # all three horizons now
    python -m assembler.decision.intraday_live --loop     # every 5 minutes, 09:20-15:25 IST

Branch A is not used: the horizon models were trained without it (it showed no skill on unseen
data, and scoring its ~500 TensorFlow models takes far longer than a bar).
"""
from __future__ import annotations

import argparse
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
from assembler.decision import paper_live
from assembler.decision.fuzzy import size_both_sides
from assembler.decision.intraday import ALIASES, LIVE_DB
from assembler.decision.intraday_multi import HORIZONS, Horizon, build_rows
from assembler.decision.live import load_models, score
from assembler.decision.market import connect
from assembler.decision.settings import MODELS, OUT, REPO

LIVE = OUT / "live"
MODEL_PYTHON = Path(sys.executable)
LATEST_COLS = ["date", "symbol", "S", "rank_pct", "universe", "close_raw", "atr_raw", "e_risk_5d", "stop_pct",
               "target_pct", "risk_reward", "allocation", "fraction", "amount", "shares", "stop_price",
               "target_price", "bars_left", "side"]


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
    """New announcements for this month, then score everything of the last few days."""
    root = REPO / "branch-e"
    since = (pd.Timestamp.now() - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    for cmd in ([str(MODEL_PYTHON), "backfill.py", "--start", pd.Timestamp.now().strftime("%Y-%m")],
                [str(MODEL_PYTHON), "-W", "ignore", "score_live.py", "--since", since]):
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            log(f"Branch E step failed ({' '.join(cmd[1:3])}): {r.stderr[-300:]}")


def branch_e_scores() -> pd.DataFrame:
    path = REPO / "branch-e" / "artifacts" / "live" / "scores.parquet"
    if not path.exists():
        return pd.DataFrame({"symbol": pd.Series(dtype=str), "published": pd.Series(dtype="datetime64[ns]"),
                             "risk": pd.Series(dtype=float)})
    e = pd.read_parquet(path, columns=["symbol", "published", "risk"])
    e["published"] = pd.to_datetime(e["published"])
    return e


def branch_d_scores(minutes: pd.DataFrame, cmap: dict, tf: str) -> pd.DataFrame:
    """The deployable Branch D model for bar size `tf` on the same bars (branch-d/test_new_data.py's scorer)."""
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
    df = score_timeframe(tf, mins, calendar, mcap, w_ind, macro_daily(calendar), cfg, s, resolve_device(cfg.training.device))
    df["symbol"] = df["company_id"].astype(str).map(cmap)
    return df.rename(columns={"timestamp": "date", "p": "d_score", "percentile": "d_pct"})[["date", "symbol", "d_score", "d_pct"]]


def closed_bars(minutes: pd.DataFrame, bar_minutes: int, now: pd.Timestamp) -> pd.DataFrame:
    """Drop the minutes of a bar that is still being formed (it would be scored on partial data)."""
    return minutes[minutes["minute"] < now.floor(f"{bar_minutes}min")]


def decide(h: Horizon, minutes: pd.DataFrame, d: pd.DataFrame, e: pd.DataFrame, fund: float) -> pd.DataFrame:
    now = pd.Timestamp.now()
    rows, _ = build_rows(closed_bars(minutes, h.bar_minutes, now), h, d, e, only_day=now.normalize(), with_target=False)
    rows = rows.dropna(subset=["close_raw"])
    if rows.empty:
        raise RuntimeError(f"{h.name}: no closed bar recorded today yet")
    models, meta = load_models(MODELS / f"intraday_{h.name}")
    rows["S"] = score(models, meta["features"], rows)
    last = rows.sort_values("date").groupby("symbol").tail(1)
    last = last[last["date"] == last["date"].max()]            # only stocks that have the newest bar
    out = size_both_sides(last, fund, "intraday", h.min_confidence)
    out["rank_pct"] = out["S"].rank(pct=True)
    out["universe"] = len(out)
    no_trade = (out["side"] == "none") | (out["bars_left"] < h.horizon)
    out.loc[no_trade, ["allocation", "fraction", "amount"]] = 0.0
    out.loc[no_trade, "shares"] = 0
    LIVE.mkdir(parents=True, exist_ok=True)
    tmp = LIVE / f"intraday_{h.name}_latest.tmp.parquet"
    out[LATEST_COLS].to_parquet(tmp, index=False)
    os.replace(tmp, LIVE / f"intraday_{h.name}_latest.parquet")
    return out


def recorded_symbols(cmap: dict) -> list[str]:
    conn = connect()
    cur = conn.cursor()
    cur.execute(f"SELECT symbol FROM `{LIVE_DB}`.live_watchlist")
    recorded = {r[0] for r in cur.fetchall()}
    conn.close()
    return sorted(set(cmap.values()) & recorded)


def cycle(fund: float, horizons: list[str], with_e: bool = True) -> None:
    t0 = time.time()
    cmap = br.symbol_map()
    minutes = read_minutes(recorded_symbols(cmap))
    today_n = minutes.loc[minutes["minute"].dt.normalize() == pd.Timestamp.now().normalize(), "symbol"].nunique()
    log(f"bars: {len(minutes):,} minutes for {minutes['symbol'].nunique()} stocks; {today_n} recorded today")
    if with_e:
        refresh_branch_e()
    e = branch_e_scores()
    d_by_tf: dict[str, pd.DataFrame] = {}
    for name in horizons:
        h = HORIZONS[name]
        try:
            if h.d_tf not in d_by_tf:
                d_by_tf[h.d_tf] = branch_d_scores(minutes, cmap, h.d_tf)
            out = decide(h, minutes, d_by_tf[h.d_tf], e, fund)
        except Exception as exc:               # one horizon failing must not stop the others
            log(f"{name}: failed: {exc!r}")
            continue
        trades = out[out["shares"] > 0]
        log(f"{name}: decisions at the {pd.Timestamp(out['date'].max()):%H:%M} bar for {len(out)} stocks, "
            f"{int((trades['side'] == 'long').sum())} buys, {int((trades['side'] == 'short').sum())} shorts")
        if name == "5m":
            paper(minutes, out)
    log(f"cycle done in {time.time() - t0:.0f}s")


def paper(minutes: pd.DataFrame, out: pd.DataFrame | None = None) -> None:
    """Trade the 5-minute buys in the live paper account; a failure here never stops the decisions."""
    try:
        if out is not None:
            paper_live.record(out)
        body = paper_live.update(minutes, pd.Timestamp.now())
    except Exception as exc:
        log(f"paper accounts: failed: {exc!r}")
        return
    if body:
        a = body["accounts"]["no_cost"]
        log(f"paper account at {body['last_bar']}: Rs {a['value']:,.0f} ({a['trades']} trades, {len(a['open_positions'])} open)")


def in_session(now: datetime) -> bool:
    return now.weekday() < 5 and (9, 20) <= (now.hour, now.minute) <= (15, 25)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fund", type=float, default=1_000_000.0)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--loop", action="store_true")
    a = ap.parse_args()
    if a.once:
        cycle(a.fund, list(HORIZONS))
        return
    while True:
        now = datetime.now()
        if in_session(now):
            quarter = now.minute % 15 < 5      # a 15-minute bar closed within the last 5 minutes
            try:
                cycle(a.fund, list(HORIZONS) if quarter else ["5m"], with_e=quarter)
            except Exception as exc:           # the loop must survive one bad cycle
                log(f"cycle failed: {exc!r}")
        elif paper_live.needs_close_out(pd.Timestamp(now)):     # the session's last bar, for the paper accounts
            try:
                paper(read_minutes(recorded_symbols(br.symbol_map())))
            except Exception as exc:
                log(f"paper close-out failed: {exc!r}")
        # wake one minute after the next 5-minute bar closes
        nxt = now.replace(second=0, microsecond=0) + timedelta(minutes=5 - now.minute % 5) + timedelta(minutes=1)
        time.sleep(max(30.0, (nxt - datetime.now()).total_seconds()))


if __name__ == "__main__":
    main()
