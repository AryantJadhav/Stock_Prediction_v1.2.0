"""Score Branch A's per-company models on the live capture (stock_market_new_data).

The models (fetched from Drive into models_drive/<SYMBOL>/<SYMBOL>_<tf>.best.keras) were
trained on stock_data history up to about April 2026; the live capture (2026-07-27 on) is
data they never saw. Bars and inputs are built with Branch A's OWN functions -- the same
resampler (complete bars only, anchored 09:15), indicators sliced per window, GAF images,
sequence, tactical features and company context -- so the inputs match training.

    python score_live.py --timeframe 15m              # all companies, resumable
    python score_live.py --timeframe 15m --symbols RELIANCE,TCS
    python score_live.py --today --symbols-file syms.txt   # live: today's windows only, with
                                                           # today's bars from live_bars_today

Writes artifacts/live_scores/<tf>/<SYMBOL>.csv: timestamp, close, p_BEARISH,
p_NEUTRAL, p_BULLISH (one row per window end).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
MODELS = ROOT / "models_drive"
OUT = ROOT / "artifacts" / "live_scores"
LIVE_DB = "stock_market_new_data"
ALIASES = {"BAJAJ-AUTO": "bajajauto", "NAM-INDIA": "namindia", "M&M": "mm", "M&MFIN": "mmfin"}


def _env() -> None:
    """Branch A reads its MySQL settings from the environment; the context tables live in stock_data."""
    text = (REPO / "secrets.local.ps1").read_text(encoding="utf-8") if (REPO / "secrets.local.ps1").exists() else ""
    for key in ("BRANCH_A_MYSQL_HOST", "BRANCH_A_MYSQL_PORT", "BRANCH_A_MYSQL_USER", "BRANCH_A_MYSQL_PASSWORD"):
        m = re.search(rf'{key}\s*=\s*"([^"]*)"', text)
        if m and not os.environ.get(key):
            os.environ[key] = m.group(1)
    os.environ["BRANCH_A_MYSQL_DATABASE"] = "stock_data"


def live_minutes(conn, symbol: str, tables: set[str], since=None, with_today: bool = False) -> pd.DataFrame | None:
    """The symbol's 1-minute bars from its live table; with `with_today`, also the bars the app's
    recorder is writing to `live_bars_today` (the per-symbol table only gets a day after the close)."""
    parts = []
    for name in (ALIASES.get(symbol), symbol.lower(), re.sub(r"[^a-z0-9]", "", symbol.lower())):
        if name and name in tables:
            cur = conn.cursor()
            where = " WHERE `date` >= %s" if since is not None else ""
            cur.execute(f"SELECT `date`, `open`, `high`, `low`, `close`, `volume` FROM `{name}`{where} ORDER BY `date`",
                        (since,) if since is not None else ())
            parts.append(pd.DataFrame(cur.fetchall(), columns=["timestamp", "open", "high", "low", "close", "volume"]))
            break
    if with_today and "live_bars_today" in tables:
        cur = conn.cursor()
        cur.execute("SELECT bar_time, `open`, `high`, `low`, `close`, volume FROM live_bars_today "
                    "WHERE symbol = %s AND DATE(bar_time) = CURDATE() ORDER BY bar_time", (symbol,))
        parts.append(pd.DataFrame(cur.fetchall(), columns=["timestamp", "open", "high", "low", "close", "volume"]))
    df = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) else None
    if df is None:
        return None
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.floor("min")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna().sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--today", action="store_true",
                    help="live mode: add today's recorded bars, score only today's windows, overwrite outputs")
    ap.add_argument("--symbols-file", type=Path, default=None, help="one symbol per line")
    ap.add_argument("--history-days", type=int, default=45, help="live mode: days of earlier bars to read")
    a = ap.parse_args()
    _env()
    sys.path.insert(0, str(ROOT))
    import mysql.connector
    import tensorflow as tf
    from app import phase1_training  # noqa: F401  (registers the custom layers)
    from app.contextual_tfrecord_builder import load_company_context
    from app.phase1_predict_series import build_window_inputs
    from app.tactical_features import CLASS_NAMES, series_indicators
    from app.tfrecord_builder import resample_ohlcv

    conn = mysql.connector.connect(host=os.environ["BRANCH_A_MYSQL_HOST"],
                                   port=int(os.environ.get("BRANCH_A_MYSQL_PORT", "3306")),
                                   user=os.environ["BRANCH_A_MYSQL_USER"], password=os.environ["BRANCH_A_MYSQL_PASSWORD"],
                                   database=LIVE_DB, connection_timeout=15)
    cur = conn.cursor()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema=%s", (LIVE_DB,))
    tables = {r[0] for r in cur.fetchall()}
    out_dir = (OUT.parent / "live_scores_today" if a.today else OUT) / a.timeframe
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.symbols_file:
        symbols = [x.strip() for x in a.symbols_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        symbols = a.symbols.split(",") if a.symbols else sorted(p.name for p in MODELS.iterdir() if p.is_dir())
    since = (pd.Timestamp.now().normalize() - pd.Timedelta(days=a.history_days)).to_pydatetime() if a.today else None
    today = pd.Timestamp.now().normalize()
    t0, done, skipped = time.time(), 0, {}
    for i, sym in enumerate(symbols, 1):
        target = out_dir / f"{sym}.csv"
        model_path = MODELS / sym / f"{sym}_{a.timeframe}.best.keras"
        if target.exists() and not a.today:
            continue
        if not model_path.exists():
            skipped[sym] = "no model"
            continue
        try:
            minutes = live_minutes(conn, sym, tables, since=since, with_today=a.today)
            if minutes is None:
                skipped[sym] = "no live table"
                continue
            bars = resample_ohlcv(minutes, a.timeframe).reset_index(drop=True)
            if len(bars) <= a.window:
                skipped[sym] = f"only {len(bars)} complete bars"
                continue
            context = load_company_context(sym)
            ind = series_indicators(bars)
            ends = range(a.window, len(bars) + 1)
            if a.today:
                ends = [e for e in ends if pd.Timestamp(bars["timestamp"].iloc[e - 1]).normalize() == today]
                if not ends:
                    skipped[sym] = "no complete bar today yet"
                    continue
            samples = [build_window_inputs(bars, e, context, a.timeframe, a.window, ind) for e in ends]
            stacked = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
            try:
                model = tf.keras.models.load_model(model_path)
            except TypeError:
                # Models trained on the GPU machine used mixed precision; their custom
                # attention layers only rebuild under the same policy.
                tf.keras.mixed_precision.set_global_policy("mixed_float16")
                try:
                    model = tf.keras.models.load_model(model_path)
                finally:
                    tf.keras.mixed_precision.set_global_policy("float32")
            prob = np.asarray(model.predict(stacked, batch_size=256, verbose=0), dtype="float64")
            pos = np.fromiter(ends, dtype=int) - 1
            frame = pd.DataFrame({"timestamp": bars["timestamp"].to_numpy()[pos], "close": bars["close"].to_numpy()[pos]})
            for k, name in enumerate(CLASS_NAMES):
                frame[f"p_{name}"] = prob[:, k]
            frame.to_csv(target, index=False)
            done += 1
            del model
            if not a.today:
                tf.keras.backend.clear_session()
        except Exception as exc:                     # one bad company must not stop the run
            skipped[sym] = f"error: {exc!r:.160}"
            traceback.print_exc(limit=1)
        if i % 10 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(symbols)} scored {done}, skipped {len(skipped)}, "
                  f"{(time.time() - t0) / max(done, 1):.1f}s per company", flush=True)
    pd.Series(skipped, name="reason").to_csv(out_dir / "_skipped.csv")
    print(f"DONE {a.timeframe}: scored {done}, skipped {len(skipped)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
