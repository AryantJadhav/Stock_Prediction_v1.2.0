"""Fuzzy Logic position sizing: how much of the fund to put on a trade, for a time period.

Inputs, per stock and decision:
  confidence  S      XGBoost's probability that the stock beats the market (0-1)
  risk-reward RR     expected gain / expected loss, from the period's stop and target:
                       stop   = stop_atr[period]   x ATR%   (how far price may go against us)
                       target = target_atr[period] x ATR%
                       RR = (S x target) / ((1 - S) x stop)
  news risk   N      Branch E's recent news-risk rank (0-1); missing = no news
  fund               money available

Fuzzy sets (triangles / shoulders) and a zero-order Sugeno rule base:
  S low  or  RR poor                    -> none   (0.00)
  S medium and RR fair                  -> small  (0.25)
  S medium and RR good                  -> medium (0.50)
  S high   and RR fair                  -> medium (0.50)
  S high   and RR good                  -> large  (1.00)
  output = weighted average of the rules' levels (by how true each rule is);
  then N high scales it down: x (1 - 0.5 * membership(N high)).

The allocation level becomes a fraction of the fund, capped so that hitting the stop never
loses more than `risk_per_trade` of the fund, and never more than `max_fraction` in one stock.

A short sale (intraday only) is sized the same way from the confidence that the stock lags,
1 - S, with the stop above the price and the target below it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from assembler.decision.settings import FUZZY, Fuzzy

LEVELS = {"none": 0.0, "small": 0.25, "medium": 0.5, "large": 1.0}


def tri(x, a, b, c):
    x = np.asarray(x, float)
    return np.clip(np.minimum((x - a) / (b - a + 1e-12), (c - x) / (c - b + 1e-12)), 0, 1)


def shoulder_up(x, a, b):        # 0 below a, rising to 1 at b and above
    return np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)


def shoulder_down(x, a, b):      # 1 below a, falling to 0 at b
    return np.clip((b - np.asarray(x, float)) / (b - a), 0, 1)


def memberships(confidence, rr, news) -> dict:
    news = np.nan_to_num(np.asarray(news, float), nan=0.0)
    return {
        "s_low": shoulder_down(confidence, 0.50, 0.56),
        "s_med": tri(confidence, 0.52, 0.58, 0.66),
        "s_high": shoulder_up(confidence, 0.60, 0.70),
        "rr_poor": shoulder_down(rr, 0.9, 1.2),
        "rr_fair": tri(rr, 1.0, 1.4, 1.9),
        "rr_good": shoulder_up(rr, 1.6, 2.2),
        "news_high": shoulder_up(news, 0.70, 0.90),
    }


def allocation(confidence, rr, news) -> np.ndarray:
    m = memberships(confidence, rr, news)
    rules = [
        (np.maximum(m["s_low"], m["rr_poor"]), LEVELS["none"]),
        (np.minimum(m["s_med"], m["rr_fair"]), LEVELS["small"]),
        (np.minimum(m["s_med"], m["rr_good"]), LEVELS["medium"]),
        (np.minimum(m["s_high"], m["rr_fair"]), LEVELS["medium"]),
        (np.minimum(m["s_high"], m["rr_good"]), LEVELS["large"]),
    ]
    w = np.stack([r[0] for r in rules])
    z = np.array([r[1] for r in rules])[:, None]
    out = (w * z).sum(0) / np.maximum(w.sum(0), 1e-12)
    return out * (1 - 0.5 * m["news_high"])


def size_positions(df: pd.DataFrame, fund: float, period: str, f: Fuzzy = FUZZY,
                   confidence: str = "S", atr: str = "atr_raw", price: str = "close_raw",
                   news: str = "e_risk_5d", side: str = "long") -> pd.DataFrame:
    """Add stop, target, RR, allocation level, fund fraction, amount and shares to `df`
    (`side="short"`: for a short sale, from the confidence 1 - S)."""
    out = df.copy()
    s = out[confidence].to_numpy(float)
    if side == "short":
        s = 1 - s
    stop = f.stop_atr[period] * out[atr].to_numpy(float)
    target = f.target_atr[period] * out[atr].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = (s * target) / ((1 - s) * stop)
    level = allocation(s, np.nan_to_num(rr), out[news] if news in out else np.zeros(len(out)))
    with np.errstate(divide="ignore", invalid="ignore"):
        risk_cap = np.where(stop > 0, f.risk_per_trade / stop, 0.0)
    fraction = np.minimum(level * f.max_fraction, risk_cap)
    out["stop_pct"], out["target_pct"], out["risk_reward"] = stop, target, rr
    out["allocation"], out["fraction"] = level, fraction
    out["amount"] = fraction * fund
    px = out[price].to_numpy(float)
    out["shares"] = np.where(px > 0, np.floor(out["amount"].to_numpy() / px), 0).astype(int)
    sign = -1 if side == "short" else 1
    out["stop_price"], out["target_price"] = px * (1 - sign * stop), px * (1 + sign * target)
    return out


def size_both_sides(df: pd.DataFrame, fund: float, period: str, min_confidence: float, f: Fuzzy = FUZZY) -> pd.DataFrame:
    """Intraday: a buy when S >= min_confidence, a short sale when S <= 1 - min_confidence, else no
    trade (`side` = "long" / "short" / "none"; a no-trade row keeps the long-side stop and target)."""
    long_ = size_positions(df, fund, period, f)
    short = size_positions(df, fund, period, f, side="short")
    s = df["S"].to_numpy(float)
    is_short = s <= 1 - min_confidence
    out = long_.copy()
    for col in ("stop_pct", "target_pct", "risk_reward", "allocation", "fraction", "amount", "shares",
                "stop_price", "target_price"):
        out[col] = np.where(is_short, short[col].to_numpy(), long_[col].to_numpy())
    out["side"] = np.where(s >= min_confidence, "long", np.where(is_short, "short", "none"))
    none = out["side"] == "none"
    out.loc[none, ["allocation", "fraction", "amount"]] = 0.0
    out.loc[none, "shares"] = 0
    out["shares"] = out["shares"].astype(int)
    return out
