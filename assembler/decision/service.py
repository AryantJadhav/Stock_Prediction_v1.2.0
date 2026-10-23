"""Prediction service for the app (the backend's PREDICTION_SERVICE_URL, default
http://127.0.0.1:8100). Loopback only; the backend proxies it behind its own sign-in.

    python -m assembler.decision.service            # serves until stopped

GET /health                       which decisions are loaded, and from when
GET /symbols                      the stocks the decision layer covers (in both daily periods)
GET /predict?symbol=&timeframe=&period=intraday_5m|intraday_15m|intraday_45m|short|long[&asOf=]
                                  (period=intraday is kept as an alias of intraday_15m)
GET /pnl                          the live paper account trading the 5-minute decisions (paper_live)

It serves the decision layer's latest decisions, written by `assembler.decision.live` (short and
long term, after a close) and `assembler.decision.intraday_live` (every 5 minutes in market hours)
to artifacts/live/<period>_latest.parquet: every stock's composite confidence S from the
saved XGBoost models, its rank that day, and the Fuzzy Logic controller's position size,
stop and target for the configured fund -- for intraday, a buy (S >= 0.55) or a short sale (S <= 0.45,
"side": "short"; daily periods only ever buy). Files are re-read whenever they change, so a new
daily run shows up without a restart. Decisions are made at a daily close, so the chart
timeframe does not change them.

Errors follow what the backend passes through: {"error": <sentence>, "reason": <code>}.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from assembler.decision.settings import OUT

LIVE = OUT / "live"
PERIODS = {
    "intraday_5m": {"file": "intraday_5m_latest.parquet", "label": "Intraday 5 min", "horizon": 1, "bar": 5,
                    "about": "next 5 minutes (one 5-minute bar), closed the same day",
                    "gate": "gate FAIL: moves smaller than trading costs, and Branch D alone ranked better"},
    "intraday_15m": {"file": "intraday_15m_latest.parquet", "label": "Intraday 15 min", "horizon": 1, "bar": 15,
                     "about": "next 15 minutes (one 15-minute bar), closed the same day",
                     "gate": "gate FAIL: moves smaller than trading costs, and Branch D alone ranked better"},
    "intraday_45m": {"file": "intraday_45m_latest.parquet", "label": "Intraday 45 min", "horizon": 3, "bar": 15,
                     "about": "next 45 minutes (three 15-minute bars), closed the same day",
                     "gate": "gate FAIL: moves smaller than trading costs, and Branch D alone ranked better"},
    "short": {"file": "short_term_latest.parquet", "label": "Short Term", "horizon": 10,
              "about": "next 10 sessions (1-2 weeks)", "gate": "gate FAIL on its significance test only; beats every single branch"},
    "long": {"file": "long_term_latest.parquet", "label": "Long Term", "horizon": 63,
             "about": "next 63 sessions (about 3 months)", "gate": "gate FAIL: plain 12-1 momentum ranked better"},
}
ALIASES = {"intraday": "intraday_15m"}          # the app's older single Intraday button

BUY, AVOID = 0.55, 0.45
INTRADAY_REASON = ("No intraday decision for today yet. They are made every 5 minutes during market hours "
                   "(python -m assembler.decision.intraday_live --loop, started by start.ps1) from the bars the "
                   "app's live recorder saves, which needs an active broker session.")


PNL_FILE = "paper_5m_latest.json"
PNL_REASON = ("No live paper trading yet. The Rs 1 lakh paper account trades the 5-minute decisions as the "
              "live loop publishes them, from the first 5-minute decision of the day.")


def pnl(folder: Path = LIVE) -> tuple[int, dict]:
    """The paper account's latest replay; `today` says whether it is from today's session."""
    path = folder / PNL_FILE
    if not path.exists():
        return 404, {"error": PNL_REASON, "reason": "no_data"}
    body = json.loads(path.read_text(encoding="utf-8"))
    body["today"] = body.get("day") == f"{pd.Timestamp.now():%Y-%m-%d}"
    return 200, body


class Store:
    """Latest decisions per period, re-read when the file on disk changes."""

    def __init__(self, folder: Path = LIVE):
        self.folder = folder
        self.cache: dict[str, tuple[float, pd.DataFrame]] = {}

    def get(self, period: str) -> tuple[pd.DataFrame | None, float | None]:
        path = self.folder / PERIODS[period]["file"]
        if not path.exists():
            return None, None
        mtime = path.stat().st_mtime
        cached = self.cache.get(period)
        if cached is None or cached[0] != mtime:
            df = pd.read_parquet(path)
            df["symbol"] = df["symbol"].astype(str).str.upper()
            self.cache[period] = (mtime, df.set_index("symbol"))
        return self.cache[period][1], mtime


def _num(x, digits=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), digits)


def decide(store: Store, symbol: str, timeframe: str, period: str, fund: float) -> tuple[int, dict]:
    period = ALIASES.get(period, period)
    if period not in PERIODS:
        return 400, {"error": f"period must be one of: {', '.join(PERIODS)}.", "reason": "bad_request"}
    intraday = period.startswith("intraday")
    df, mtime = store.get(period)
    if intraday and (df is None or pd.Timestamp(df["date"].max()).normalize() != pd.Timestamp.now().normalize()):
        last = "" if df is None else f" The last one was made on the {pd.Timestamp(df['date'].max()):%d %b %H:%M} bar."
        return 422, {"error": INTRADAY_REASON + last, "reason": "insufficient_data"}
    if df is None:
        return 404, {"error": f"No {PERIODS[period]['label']} decisions yet: run `python -m assembler.decision.live`.",
                     "reason": "model_missing"}
    if symbol not in df.index:
        return 404, {"error": f"{symbol} is not among the {len(df)} stocks the decision layer covers.",
                     "reason": "model_missing"}
    r = df.loc[symbol]
    s = float(r["S"])
    direction = "UP" if s >= BUY else "DOWN" if s <= AVOID else "NEUTRAL"
    stamp = pd.Timestamp(r["date"])
    if intraday:                                   # decided at the close of an intraday bar
        end = stamp + pd.Timedelta(minutes=PERIODS[period]["bar"])
        day, window_end = end.strftime("%Y-%m-%dT%H:%M"), end.strftime("%Y-%m-%dT%H:%M:%S")
    else:                                          # decided at a daily close
        day, window_end = stamp.date().isoformat(), f"{stamp.date().isoformat()}T15:30:00"
    meta = PERIODS[period]
    universe = int(r["universe"])
    if "side" in r and isinstance(r["side"], str):
        side = r["side"] if int(r["shares"]) > 0 else "none"
    else:                                          # daily periods, and files from before shorts existed
        side = "long" if int(r["shares"]) > 0 else "none"
    return 200, {
        "symbol": symbol, "timeframe": timeframe, "period": period,
        "window_end": window_end, "bars_used": universe, "bars_available": universe,
        "last_close": _num(r["close_raw"], 2), "pattern": "none", "pattern_reason": "",
        "horizon_bars": meta["horizon"], "direction": direction, "confidence": _num(max(s, 1 - s)),
        "probabilities": {"UP": _num(s), "DOWN": _num(1 - s)},
        "confidence_calibrated": False,
        "experiment": f"Decision layer · {meta['label']} (XGBoost + GA + fuzzy sizing)",
        "generated_at": datetime.fromtimestamp(mtime).strftime("%Y-%m-%dT%H:%M:%S"),
        "decision": {
            "about": meta["about"], "decided_at": day, "rank_pct": _num(r["rank_pct"]), "universe": universe,
            "buy_threshold": BUY, "risk_reward": _num(r["risk_reward"], 2),
            "news_risk": _num(r["e_risk_5d"]) if pd.notna(r["e_risk_5d"]) else None,
            "stop_price": _num(r["stop_price"], 2), "target_price": _num(r["target_price"], 2),
            "stop_pct": _num(r["stop_pct"]), "target_pct": _num(r["target_pct"]),
            "shares": int(r["shares"]), "side": side, "short_allowed": intraday,
            "amount": _num(r["amount"], 0), "fund": fund, "gate": meta["gate"],
            "bars_left": int(r["bars_left"]) if "bars_left" in r and pd.notna(r["bars_left"]) else None,
        },
    }


def covered(store: Store) -> list[str]:
    """Stocks with a decision in both daily periods (short and long term) -- the app's watchlist."""
    sets = [set(df.index) for df, _ in (store.get("short"), store.get("long")) if df is not None]
    return sorted(set.intersection(*sets)) if sets else []


def make_handler(store: Store, fund: float):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/health":
                loaded = {}
                for p in PERIODS:
                    df, mtime = store.get(p)
                    loaded[p] = None if df is None else {
                        "stocks": len(df), "decided_at": str(pd.Timestamp(df["date"].max())),
                        "file_updated": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")}
                self._send(200, {"status": "ok", "service": "decision-layer", "fund": fund, "periods": loaded,
                                 "intraday": INTRADAY_REASON})
            elif url.path == "/symbols":
                self._send(200, {"symbols": covered(store)})
            elif url.path == "/pnl":
                self._send(*pnl(store.folder))
            elif url.path == "/predict":
                symbol = q.get("symbol", "").strip().upper()
                status, body = decide(store, symbol, q.get("timeframe", "1d"), q.get("period", "short"), fund)
                self._send(status, body)
            else:
                self._send(404, {"error": "not found", "reason": "not_found"})

        def log_message(self, fmt, *args):     # quiet: one line per request
            print(f"[{datetime.now():%H:%M:%S}] {self.address_string()} {fmt % args}", flush=True)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--fund", type=float, default=1_000_000.0, help="fund the sizes in the files were made for")
    a = ap.parse_args()
    server = ThreadingHTTPServer((a.host, a.port), make_handler(Store(), a.fund))
    print(f"decision-layer prediction service on http://{a.host}:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
