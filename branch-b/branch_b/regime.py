"""Market-regime classification, as an input feature and as a forecast output.

Two things live here.

``classify_market_regime`` is the OBSERVED regime: what the market has been
doing up to now, derived from trend strength and volatility. It is a richer
replacement for the three-state ``price_regime`` that ``data.py`` already
computes, and both the minute and daily models attach it.

``forecast_regime`` is the PREDICTED regime: what the model expects over a
given horizon, derived from the forecast distribution rather than from history.
This is the piece that makes regime an output instead of only an input.

ON THE TAXONOMY. The requested state list was:

    strong bullish / weak bullish / sideways / high-volatility /
    low-volatility / bearish / possible transition

Two problems with using it literally. It is not mutually exclusive -- a market
can be both bearish and high-volatility, so "which label wins" is undefined --
and it is asymmetric, offering two grades of bullish but only one of bearish,
which would teach a model that upward moves deserve finer resolution than
downward ones. That asymmetry is exactly the kind of bias worth avoiding in a
trading model.

So the eight states below are PRECEDENCE-ORDERED and mutually exclusive, and
the bear side is split to mirror the bull side. Every concept in the original
list survives; only the ambiguity is removed.

CAUSALITY. Volatility is graded against each company's OWN recent history via a
trailing rolling window, never against a percentile of the whole sample. A
global percentile would let a stock's calm period be labelled using volatility
that had not happened yet -- lookahead that a backtest would silently reward.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Precedence order matters: earlier entries win when several would apply.
REGIME_LABELS = (
    "transition",        # trend just changed sign -- the least stable state
    "high_volatility",   # movement dominated by noise, direction unreliable
    "low_volatility",    # unusually quiet, compression
    "strong_bull",
    "weak_bull",
    "sideways",
    "weak_bear",
    "strong_bear",
)

# Defaults are for DAILY bars. The minute model passes its own, far smaller,
# thresholds -- intraday SMAs separate by fractions of a percent where daily
# ones separate by whole percent.
DEFAULT_WEAK_TREND = 0.01
DEFAULT_STRONG_TREND = 0.03
DEFAULT_VOLATILITY_WINDOW = 60
DEFAULT_HIGH_VOLATILITY_QUANTILE = 0.80
DEFAULT_LOW_VOLATILITY_QUANTILE = 0.20
DEFAULT_TRANSITION_LOOKBACK = 3


def _trailing_quantile(values: pd.Series, groups: pd.Series, window: int, quantile: float) -> pd.Series:
    """Rolling quantile over each group's own PAST values, shifted by one.

    The shift is what keeps this causal: without it the window would include
    the current bar, so a bar could help decide whether it was itself extreme.
    """
    return (values.groupby(groups, sort=False)
            .transform(lambda s: s.rolling(window, min_periods=max(2, window // 4))
                       .quantile(quantile).shift(1)))


def classify_market_regime(
    trend_strength: pd.Series,
    volatility: pd.Series,
    groups: pd.Series,
    *,
    weak_trend: float = DEFAULT_WEAK_TREND,
    strong_trend: float = DEFAULT_STRONG_TREND,
    volatility_window: int = DEFAULT_VOLATILITY_WINDOW,
    high_quantile: float = DEFAULT_HIGH_VOLATILITY_QUANTILE,
    low_quantile: float = DEFAULT_LOW_VOLATILITY_QUANTILE,
    transition_lookback: int = DEFAULT_TRANSITION_LOOKBACK,
) -> pd.Series:
    """Label each row with one of REGIME_LABELS. Causal throughout.

    ``groups`` is what history is measured within, and matches whatever the
    calling model resets on: series_id for the minute model (per session),
    company_id for the daily model (continuous).
    """
    if not 0.0 <= weak_trend <= strong_trend:
        raise ValueError(f"need 0 <= weak_trend <= strong_trend, got {weak_trend}, {strong_trend}")
    if not 0.0 < low_quantile < high_quantile < 1.0:
        raise ValueError(f"need 0 < low < high < 1, got {low_quantile}, {high_quantile}")

    high_cut = _trailing_quantile(volatility, groups, volatility_window, high_quantile)
    low_cut = _trailing_quantile(volatility, groups, volatility_window, low_quantile)
    # A NaN cut means not enough history to judge yet; treat as "not extreme"
    # rather than guessing, so warm-up rows fall through to the trend states.
    is_high_volatility = (volatility > high_cut).fillna(False)
    is_low_volatility = (volatility < low_cut).fillna(False)

    # Transition: the trend changed sign within the lookback. Compared against
    # the sign `transition_lookback` bars ago, so a single-bar wobble around
    # zero does not flag every row that follows it.
    sign = np.sign(trend_strength)
    previous_sign = sign.groupby(groups, sort=False).shift(transition_lookback)
    is_transition = ((sign != previous_sign) & (sign != 0) & (previous_sign != 0)
                     & previous_sign.notna()).fillna(False)

    return pd.Series(
        np.select(
            [
                is_transition,
                is_high_volatility,
                is_low_volatility,
                trend_strength > strong_trend,
                trend_strength > weak_trend,
                trend_strength >= -weak_trend,
                trend_strength >= -strong_trend,
            ],
            ["transition", "high_volatility", "low_volatility",
             "strong_bull", "weak_bull", "sideways", "weak_bear"],
            default="strong_bear",
        ),
        index=trend_strength.index,
    )


# --- predicted regime -------------------------------------------------------
#
# Thresholds here are ABSOLUTE and configurable rather than percentiles of the
# batch. A batch percentile would make a stock's predicted regime depend on
# which other stocks happened to be scored alongside it -- the same
# frame-dependence trap the cross-sectional features carry, but far more
# surprising in something labelled a per-stock forecast.
DEFAULT_FORECAST_WEAK_MOVE = 0.002
DEFAULT_FORECAST_STRONG_MOVE = 0.006
DEFAULT_FORECAST_WIDE_INTERVAL = 0.020
DEFAULT_FORECAST_TIGHT_INTERVAL = 0.004


def forecast_regime(
    expected_return: np.ndarray,
    interval_width: np.ndarray,
    *,
    weak_move: float = DEFAULT_FORECAST_WEAK_MOVE,
    strong_move: float = DEFAULT_FORECAST_STRONG_MOVE,
    wide_interval: float = DEFAULT_FORECAST_WIDE_INTERVAL,
    tight_interval: float = DEFAULT_FORECAST_TIGHT_INTERVAL,
) -> np.ndarray:
    """Regime the model EXPECTS over a horizon, from its own forecast.

    ``expected_return`` is the median forecast as a fraction of the reference
    price; ``interval_width`` is the 80% interval, likewise as a fraction. The
    interval is the model's own uncertainty, which is the natural forecast-side
    analogue of realised volatility.

    Note "transition" is absent by construction: a transition is defined by a
    change relative to the recent past, and a single forecast carries no past.
    Detecting a predicted transition means comparing this label against the
    observed regime at the forecast origin, which the caller can do because the
    feature export carries both.
    """
    if not 0.0 <= weak_move <= strong_move:
        raise ValueError(f"need 0 <= weak_move <= strong_move, got {weak_move}, {strong_move}")
    if not 0.0 < tight_interval < wide_interval:
        raise ValueError(f"need 0 < tight < wide, got {tight_interval}, {wide_interval}")

    expected_return = np.asarray(expected_return, dtype="float64")
    interval_width = np.asarray(interval_width, dtype="float64")
    return np.select(
        [
            interval_width > wide_interval,
            interval_width < tight_interval,
            expected_return > strong_move,
            expected_return > weak_move,
            expected_return >= -weak_move,
            expected_return >= -strong_move,
        ],
        ["high_volatility", "low_volatility", "strong_bull", "weak_bull", "sideways", "weak_bear"],
        default="strong_bear",
    )
