"""Real-world accuracy of the app's intraday answers, October 2026 (BACKTEST_OCT_2026_PLAN.md).

Replays, bar by bar, the answer the Prediction panel would have shown for every stock -- the live
loop's own readers, Branch D / E scoring, `build_rows` features, the deployed models and Fuzzy
Logic sizing for a Rs 1 lakh account -- and checks it against what prices did next.

    python -m assembler.decision.backtest_oct            # all three intraday predictions
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time

import numpy as np
import pandas as pd

from assembler.decision import branches as br
from assembler.decision.fuzzy import size_positions
from assembler.decision.intraday_live import MODEL_PYTHON, _history, branch_d_scores
from assembler.decision.intraday_multi import HORIZONS, Horizon, bars_left, build_rows
from assembler.decision.live import load_models, score
from assembler.decision.market import Panel, connect
from assembler.decision.intraday import LIVE_DB
from assembler.decision.settings import MODELS, OUT, REPO

FUND = 100_000.0
START, END = pd.Timestamp("2026-10-05"), pd.Timestamp("2026-10-19")
LAST_WEEK = pd.Timestamp("2026-10-12")
HISTORY_DAYS = 60                       # warm-up for indicators, ATR and Branch D's windows
BUY, AVOID = 0.55, 0.45                 # the app's UP / DOWN thresholds (service.py)
BANDS = [(0.55, 0.60), (0.60, 0.65), (0.65, 1.01)]
ART = OUT / "backtest_oct2026"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_models() -> dict:
    """The deployed models must be byte-for-byte the ones saved after the gate run."""
    out = {}
    for name in HORIZONS:
        folder = MODELS / f"intraday_{name}"
        for line in (folder / "CHECKSUMS.sha256").read_text().split("\n"):
            if line.strip():
                digest, fname = line.split()
                if hashlib.sha256((folder / fname).read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f"{folder / fname} changed since it was deployed")
        out[name] = json.loads((folder / "model_meta.json").read_text())["trained_until"]
    return out


def read_minutes(symbols: list[str]) -> pd.DataFrame:
    conn = connect()
    cur = conn.cursor()
    cur.execute(f"USE `{LIVE_DB}`")
    m = _history(cur, symbols, HISTORY_DAYS)          # every session before today (20 Oct: holiday)
    conn.close()
    m["minute"] = pd.to_datetime(m.pop("ts")).dt.floor("min")
    for c in ("open", "high", "low", "close", "volume"):
        m[c] = pd.to_numeric(m[c], errors="coerce").astype(np.float32)
    return m.dropna().sort_values("minute").drop_duplicates(["symbol", "minute"], keep="last").reset_index(drop=True)


def news_scores() -> pd.DataFrame:
    """Announcements through 19 Oct, scored by the deployed Combo Loss heads (as the live loop does)."""
    root = REPO / "branch-e"
    for cmd in ([str(MODEL_PYTHON), "backfill.py", "--start", "2026-10"],
                [str(MODEL_PYTHON), "-W", "ignore", "score_live.py", "--since", "2026-08-01"]):
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"Branch E step failed ({' '.join(cmd[1:3])}): {r.stderr[-400:]}")
    e = pd.read_parquet(root / "artifacts" / "live" / "scores.parquet", columns=["symbol", "published", "risk"])
    e["published"] = pd.to_datetime(e["published"])
    return e


def forward(p: Panel, h: Horizon) -> dict[int, dict[str, pd.DataFrame]]:
    """For k = 1..look-ahead: the bar k ahead's high / low / close, blanked when it is another session."""
    day = pd.Series(p.close.index.normalize(), index=p.close.index)
    out = {}
    for k in range(1, h.horizon + 1):
        same = day.shift(-k).to_numpy() == day.to_numpy()
        out[k] = {f: getattr(p, f).shift(-k).where(pd.Series(same, index=day.index), axis=0) for f in ("high", "low", "close")}
    return out


def outcomes(buys: pd.DataFrame, fw: dict, h: Horizon, cost: float | None = None) -> pd.DataFrame:
    """Target first / stop first / neither, for every suggested buy (stop wins a tie: the worse case)."""
    n = len(buys)
    res, why, done = np.full(n, np.nan), np.full(n, "time", dtype=object), np.zeros(n, bool)
    key = pd.MultiIndex.from_arrays([buys["date"], buys["symbol"]])
    stop, target = buys["stop_price"].to_numpy(float), buys["target_price"].to_numpy(float)
    for k in range(1, h.horizon + 1):
        hi, lo, cl = (fw[k][f].stack().reindex(key).to_numpy(float) for f in ("high", "low", "close"))
        hit_stop = ~done & (lo <= stop)
        hit_target = ~done & ~hit_stop & (hi >= target)
        res[hit_stop], why[hit_stop] = stop[hit_stop], "stop"
        res[hit_target], why[hit_target] = target[hit_target], "target"
        done |= hit_stop | hit_target
        if k == h.horizon:
            last = ~done & np.isfinite(cl)
            res[last] = cl[last]
    out = buys.assign(exit_px=res, why=why)
    out["ret"] = out["exit_px"] / out["close_raw"] - 1 - (h.cost_round_trip if cost is None else cost)
    return out


def _worth(q: dict, px: float) -> float:
    """What an open position returns to cash if closed at `px`: a buy's market value; a short's
    margin (its entry value) plus its gain, shares x (entry - px)."""
    return q["shares"] * (px if q["side"] != "short" else 2 * q["entry_px"] - px)


def account(sized: pd.DataFrame, p: Panel, h: Horizon, start: pd.Timestamp = START, end: pd.Timestamp = END,
            cost: float | None = None, fund: float = FUND, open_end: bool = False) -> tuple[dict, pd.DataFrame, pd.Series]:
    """Rs 1 lakh following the app's suggested buys, whole shares only (BACKTEST_OCT_2026_PLAN.md 2.4).

    `open_end`: the newest bar is the latest recorded one, not necessarily the session's last (the live
    paper account): positions still open there stay open, and are listed in summary["open_positions"].
    A row with side == "short" is a short sale: sold at the close, bought back at the stop (price rises
    to it), the target (price falls to it), after the look-ahead or at the session's end. Its value is
    blocked as margin while it is open. Without a `side` column every row is a buy.
    """
    rt = h.cost_round_trip if cost is None else cost
    cal = p.close.index[(p.close.index >= start) & (p.close.index < end + pd.Timedelta(days=1))]
    day = pd.Series(cal.normalize(), index=cal)
    last_bar = day.ne(day.shift(-1)).to_numpy()
    if open_end and len(cal):
        last_bar[-1] = bool(bars_left(pd.Series(cal[-1:]), h).iloc[0] <= 0)
    sized = sized.assign(side=sized["side"] if "side" in sized else "long")
    sized = sized.assign(conf=np.where(sized["side"] == "short", 1 - sized["S"], sized["S"]))
    cands = {t: g.sort_values("conf", ascending=False) for t, g in sized.groupby("date")}
    close, high, low = p.close, p.high, p.low
    cash, pos, trades, equity = fund, [], [], []
    for i, t in enumerate(cal):
        keep = []
        for q in pos:
            s = q["symbol"]
            hi, lo, c = high.at[t, s], low.at[t, s], close.at[t, s]
            q["held"] += 1
            px, why = None, None
            short = q["side"] == "short"
            if np.isfinite(hi if short else lo) and ((hi >= q["stop"]) if short else (lo <= q["stop"])):
                px, why = q["stop"], "stop"
            elif np.isfinite(lo if short else hi) and ((lo <= q["target"]) if short else (hi >= q["target"])):
                px, why = q["target"], "target"
            elif q["held"] >= h.horizon and np.isfinite(c):
                px, why = c, "time"
            elif last_bar[i]:                           # never carried overnight
                px, why = (c if np.isfinite(c) else q["last"]), "session_end"
            if px is None:
                q["last"] = c if np.isfinite(c) else q["last"]
                keep.append(q)
                continue
            back = _worth(q, px)
            fee = q["shares"] * px * rt / 2
            cash += back - fee
            trades.append({"symbol": s, "side": q["side"], "entry": q["entry"], "exit": t, "why": why,
                           "shares": q["shares"], "entry_px": q["entry_px"], "exit_px": px,
                           "pnl": back - fee - q["shares"] * q["entry_px"] - q["cost_in"]})
        pos = keep
        eq = cash + sum(_worth(q, q["last"]) for q in pos)
        equity.append(eq)
        if t in cands and not last_bar[i]:
            held = {q["symbol"] for q in pos}
            for _, r in cands[t].iterrows():
                if len(pos) >= h.max_positions:
                    break
                if r["symbol"] in held:
                    continue
                px = r["close_raw"]
                shares = math.floor(min(r["fraction"] * eq, cash / (1 + rt / 2)) / px)
                if shares <= 0:
                    continue
                cost_in = shares * px * rt / 2
                cash -= shares * px + cost_in
                pos.append({"symbol": r["symbol"], "side": r["side"], "entry": t, "entry_px": px, "shares": shares,
                            "held": 0, "stop": r["stop_price"], "target": r["target_price"], "last": px,
                            "cost_in": cost_in})
                held.add(r["symbol"])
    eq = pd.Series(equity, index=cal)
    tr = pd.DataFrame(trades)
    peak = eq.cummax()
    summary = {"start": fund, "final": float(eq.iloc[-1]), "profit": float(eq.iloc[-1] - fund),
               "return": float(eq.iloc[-1] / fund - 1), "max_drawdown": float(((eq - peak) / peak).min()),
               "trades": int(len(tr)), "winning_trades": float((tr["pnl"] > 0).mean()) if len(tr) else float("nan"),
               "exits": tr["why"].value_counts().to_dict() if len(tr) else {},
               "costs_paid": float(tr.eval("shares * (entry_px + exit_px)").sum() * rt / 2) if len(tr) else 0.0}
    if open_end:
        summary["cash"] = float(cash)
        summary["open_positions"] = [{k: q[k] for k in ("symbol", "side", "entry", "entry_px", "shares", "stop",
                                                        "target", "last", "cost_in")} for q in pos]
    return summary, tr, eq


def accuracy(a: pd.DataFrame, h: Horizon) -> dict:
    """Direction accuracy of UP / DOWN answers against the real price, and the base rates."""
    up, down = a[a["direction"] == "UP"], a[a["direction"] == "DOWN"]
    per_bar = a.groupby("date").agg(base=("went_up", "mean"))
    per_bar["up_acc"] = up.groupby("date")["went_up"].mean()
    diff = (per_bar["up_acc"] - per_bar["base"]).dropna()
    t = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))) / math.sqrt(h.horizon)) if len(diff) > 2 else float("nan")
    bands = {}
    for lo, hi in BANDS:
        b = up[(up["S"] >= lo) & (up["S"] < hi)]
        bands[f"{lo:.2f}-{min(hi, 1):.2f}"] = {"calls": int(len(b)), "accuracy": float(b["went_up"].mean()) if len(b) else None}
    return {
        "answers": int(len(a)), "up_calls": int(len(up)), "down_calls": int(len(down)),
        "neutral": int((a["direction"] == "NEUTRAL").sum()),
        "base_rate_up": float(a["went_up"].mean()), "base_rate_down": float(a["went_down"].mean()),
        "unchanged_share": float((a["fwd_abs"] == 0).mean()),
        "up_accuracy": float(up["went_up"].mean()) if len(up) else None,
        "down_accuracy": float(down["went_down"].mean()) if len(down) else None,
        "up_edge_points": float(diff.mean() * 100) if len(diff) else None, "up_edge_t": t, "bars_with_up_calls": int(len(diff)),
        "vs_market": {"up_beat_market": float((up["fwd"] > 0).mean()) if len(up) else None,
                      "base_beat_market": float((a["fwd"] > 0).mean()),
                      "down_lagged_market": float((down["fwd"] < 0).mean()) if len(down) else None},
        "by_confidence": bands,
    }


def run_horizon(name: str, minutes: pd.DataFrame, d: pd.DataFrame, e: pd.DataFrame) -> dict:
    h = HORIZONS[name]
    rows, p = build_rows(minutes, h, d, e, with_target=True)
    per_day = rows.groupby("session")["symbol"].nunique()
    sessions = per_day[(per_day >= 200) & (per_day.index >= START) & (per_day.index <= END)]
    rows = rows[rows["session"].isin(sessions.index)].copy()
    models, meta = load_models(MODELS / f"intraday_{name}")
    rows["S"] = score(models, meta["features"], rows)
    rows["direction"] = np.where(rows["S"] >= BUY, "UP", np.where(rows["S"] <= AVOID, "DOWN", "NEUTRAL"))
    fa = p.close.shift(-h.horizon) / p.close - 1
    same = pd.Series(p.close.index.normalize(), index=p.close.index)
    fa = fa.where(pd.Series(same.shift(-h.horizon).to_numpy() == same.to_numpy(), index=same.index), axis=0)
    rows = rows.merge(fa.stack().rename("fwd_abs"), left_on=["date", "symbol"], right_index=True, how="left")
    sized = size_positions(rows, FUND, "intraday")       # the app's suggested buy for a Rs 1 lakh fund
    no_trade = (sized["S"] < h.min_confidence) | (sized["bars_left"] < h.horizon) | sized["stop_price"].isna()
    sized.loc[no_trade, ["fraction", "amount"]] = 0.0
    sized.loc[no_trade, "shares"] = 0

    a = sized.dropna(subset=["fwd_abs"]).copy()          # answers whose window ends inside the session
    a["went_up"], a["went_down"] = a["fwd_abs"] > 0, a["fwd_abs"] < 0
    fw = forward(p, h)
    buys = outcomes(a[a["shares"] > 0], fw, h)
    acct, trades, eq = account(sized[sized["shares"] > 0], p, h)

    def buy_stats(b: pd.DataFrame) -> dict:
        return {"buys": int(len(b)), "target_first": float((b["why"] == "target").mean()) if len(b) else None,
                "stop_first": float((b["why"] == "stop").mean()) if len(b) else None,
                "neither": float((b["why"] == "time").mean()) if len(b) else None,
                "avg_trade_after_cost": float(b["ret"].mean()) if len(b) else None,
                "winning": float((b["ret"] > 0).mean()) if len(b) else None}

    days = []
    for sess, n in sessions.items():
        x, xb = a[a["session"] == sess], buys[buys["session"] == sess]
        e_day = eq[eq.index.normalize() == sess]
        prev = eq[eq.index.normalize() < sess]
        start_val = float(prev.iloc[-1]) if len(prev) else FUND
        up = x[x["direction"] == "UP"]
        days.append({"day": str(sess.date()), "stocks": int(n), "up_calls": int(len(up)),
                     "up_accuracy": float(up["went_up"].mean()) if len(up) else None,
                     "base_rate_up": float(x["went_up"].mean()), "buys": int(len(xb)),
                     "avg_buy_after_cost": float(xb["ret"].mean()) if len(xb) else None,
                     "account_start": start_val, "account_end": float(e_day.iloc[-1]) if len(e_day) else start_val})
    lw = a[a["session"] >= LAST_WEEK]
    lw_prev = eq[eq.index < LAST_WEEK]
    res = {
        "prediction": name, "about": f"next {name} ({h.horizon} x {h.bar_minutes}-minute bar)",
        "model_trained_until": meta["trained_until"], "sessions": {str(k.date()): int(v) for k, v in sessions.items()},
        "accuracy": accuracy(a, h), "suggested_buys": buy_stats(buys), "account": acct, "per_day": days,
        "last_week": {"accuracy": accuracy(lw, h), "suggested_buys": buy_stats(buys[buys["session"] >= LAST_WEEK]),
                      "account_start": float(lw_prev.iloc[-1]) if len(lw_prev) else FUND, "account_end": float(eq.iloc[-1])},
    }
    acc, sb = res["accuracy"], res["suggested_buys"]
    hi_band = [v for v in acc["by_confidence"].values() if v["calls"] >= 100]
    res["rules"] = {
        "R1_direction_beats_chance": bool(acc["up_edge_points"] is not None and acc["up_edge_points"] >= 2.0 and acc["up_edge_t"] >= 1.65),
        "R2_confidence_means_more_correct": bool(len(hi_band) >= 2 and hi_band[-1]["accuracy"] > acc["by_confidence"]["0.55-0.60"]["accuracy"]),
        "R3_buys_profitable_after_cost": bool(sb["avg_trade_after_cost"] is not None and sb["avg_trade_after_cost"] > 0),
        "R4_account_grew": bool(acct["final"] > FUND),
    }
    out = ART / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float), newline="\n")
    a[["date", "symbol", "S", "direction", "close_raw", "fwd_abs", "fwd", "shares", "amount", "stop_price",
       "target_price", "bars_left"]].to_parquet(out / "answers.parquet", index=False)
    buys[["date", "symbol", "S", "shares", "close_raw", "stop_price", "target_price", "exit_px", "why", "ret"]].to_csv(out / "suggested_buys.csv", index=False)
    trades.to_csv(out / "account_trades.csv", index=False)
    eq.rename("account_value").to_csv(out / "account_value.csv")
    log(f"{name}: UP right {acc['up_accuracy']:.1%} vs base {acc['base_rate_up']:.1%} "
        f"({acc['up_edge_points']:+.1f} pts, t {acc['up_edge_t']:.2f}); account Rs {acct['final']:,.0f} "
        f"({acct['trades']} trades); rules {res['rules']}")
    return res


def chart(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.5))
    days = None
    for name in results:
        eq = pd.read_csv(ART / name / "account_value.csv", index_col=0, parse_dates=True)["account_value"]
        days = sorted({t.normalize() for t in eq.index})
        # one unit per session, so 5-, 15- and 45-minute accounts share the same time axis
        x = [days.index(t.normalize()) + ((t - t.normalize()).total_seconds() / 60 - 555) / 375 for t in eq.index]
        ax.plot(x, eq.to_numpy(), label=f"Intraday {name}: Rs {eq.iloc[-1]:,.0f}")
    ax.set_xticks([i + 0.5 for i in range(len(days))], [d.strftime("%d %b") for d in days], fontsize=8)
    ax.axhline(FUND, color="grey", lw=0.8, ls="--")
    ax.set_title("Rs 1 lakh following the app's intraday suggested buys, 5-19 Oct 2026 (after 0.10% costs)")
    ax.set_ylabel("account value (Rs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ART / "account_value.png", dpi=130)


def main() -> None:
    trained = verify_models()
    log(f"models verified (trained until {trained})")
    cmap = br.symbol_map()
    covered = sorted(set(pd.read_parquet(OUT / "live" / "long_term_latest.parquet", columns=["symbol"])["symbol"]))
    minutes = read_minutes(covered)
    log(f"bars: {len(minutes):,} minutes, {minutes['symbol'].nunique()} stocks, "
        f"{minutes['minute'].min():%d %b} -> {minutes['minute'].max():%d %b %H:%M}")
    e = news_scores()
    log(f"news: {len(e):,} scored announcements, {e['published'].min():%d %b} -> {e['published'].max():%d %b}")
    d_by_tf, results = {}, {}
    for name in ("5m", "15m", "45m"):
        h = HORIZONS[name]
        if h.d_tf not in d_by_tf:
            d_by_tf[h.d_tf] = branch_d_scores(minutes, cmap, h.d_tf)
            log(f"Branch D {h.d_tf}: {len(d_by_tf[h.d_tf]):,} scores")
        results[name] = run_horizon(name, minutes, d_by_tf[h.d_tf], e)
    chart(results)
    (ART / "summary.json").write_text(json.dumps({k: {"accuracy": v["accuracy"], "suggested_buys": v["suggested_buys"],
                                                      "account": v["account"], "rules": v["rules"]}
                                                  for k, v in results.items()}, indent=2, default=float), newline="\n")
    log("done")


if __name__ == "__main__":
    main()
