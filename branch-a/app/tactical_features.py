"""Phase 1 tactical features: horizons, volatility labels, multi-channel GAF.

Separate from `features.py` on purpose. That module backs every existing
artifact and runner, so changing it would silently alter datasets already built.
Everything new lives here and the old path stays byte-identical.

NO-LOOK-AHEAD GUARANTEE
-----------------------
Every indicator here is causal: the value at index i is a function of indices
<= i only. Concretely:

  true_range[i]        bars i and i-1
  atr[i]               ranges over [i-period+1, i]
  rsi[i]               deltas over [i-period+1, i]
  rolling_volatility[i] log returns over [i-period+1, i]
  moving_average[i]    values over [i-period+1, i]

`tactical_features` and `multi_channel_gaf` receive a slice `bars[start:end]`
and read only that slice, reporting the state at its LAST bar. `pattern_flag`
compares the last bar against the ones before it -- the prior-high/low window is
`[last-lookback, last)`, excluding the bar being classified, and the volume
average excludes it too, so a bar is never compared against itself.

The only forward-looking value in the pipeline is the LABEL, which reads
`close[end-1+horizon]` by design. It is never fed back as a feature.

Three things drove the design:

1. A one-bar horizon on intraday data is mostly microstructure noise. Predicting
   several bars ahead gives the signal room to exceed the spread.
2. A fixed 0.1% threshold means something different at 09:20 than at 14:00, and
   something different for IDEA than for ASIANPAINT. A volatility-scaled band
   makes "meaningful move" comparable across time and across symbols.
3. Close-price GAF discards volume and momentum entirely. Multi-channel GAF
   keeps them in a form the CNN can actually use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from .features import scale_to_unit_interval

# ── labels ──────────────────────────────────────────────────────────────────
CLASS_BEARISH = 0
CLASS_NEUTRAL = 1
CLASS_BULLISH = 2
CLASS_NAMES = ("BEARISH", "NEUTRAL", "BULLISH")

# ── pattern flags ───────────────────────────────────────────────────────────
PATTERN_NONE = 0
PATTERN_BULLISH_BREAKOUT = 1
PATTERN_BEARISH_BREAKDOWN = 2
PATTERN_BULLISH_REVERSAL = 3
PATTERN_BEARISH_REVERSAL = 4
PATTERN_CONTINUATION = 5
PATTERN_NAMES = (
    "NONE", "BULLISH_BREAKOUT", "BEARISH_BREAKDOWN",
    "BULLISH_REVERSAL", "BEARISH_REVERSAL", "CONTINUATION",
)

# These are NOT classical chart patterns. They are explicit arithmetic rules on
# price, volume and RSI, named after the situations they approximate. Every
# emitted flag carries the rule and the numbers that produced it, so a label can
# always be audited rather than trusted.

# ── horizons ────────────────────────────────────────────────────────────────
# Bars ahead per timeframe, as specified. Intraday frames look further because a
# single 3-minute bar is dominated by spread and queue position; a daily bar is
# not.
HORIZON_BARS: dict[str, int] = {
    "3m": 5, "5m": 5, "15m": 4, "45m": 3, "1h": 3, "1d": 3,
}


def horizon_for(timeframe: str) -> int:
    if timeframe not in HORIZON_BARS:
        raise ValueError(f"no horizon defined for timeframe {timeframe!r}")
    return HORIZON_BARS[timeframe]


# ── indicators ──────────────────────────────────────────────────────────────

def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Wilder true range. First bar has no previous close, so it is high-low."""
    previous_close = np.concatenate(([close[0]], close[:-1]))
    return np.maximum.reduce([
        high - low,
        np.abs(high - previous_close),
        np.abs(low - previous_close),
    ])


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Simple-moving ATR over the last `period` bars.

    Correcting an earlier claim of mine: Wilder's smoothed ATR is NOT look-ahead
    leakage. It is a recursive filter over past bars only, so it never sees the
    future. The reason for a plain rolling mean here is different and much
    narrower: this function is called on a SLICED window, so a recursive filter
    would start from that slice's first bar rather than from a long warm-up, and
    two windows overlapping the same bars would disagree on its value. A fixed
    lookback mean gives the same answer for the same bars regardless of where
    the window happens to start, which makes the feature reproducible.

    No-look-ahead guarantee: output[i] depends only on ranges[max(0, i-period+1)
    ... i], and ranges[i] depends only on bars i and i-1. Nothing at index > i is
    read.
    """
    ranges = true_range(high, low, close)
    out = np.empty_like(ranges)
    cumulative = np.cumsum(ranges)
    for index in range(len(ranges)):
        start = max(0, index - period + 1)
        total = cumulative[index] - (cumulative[start - 1] if start > 0 else 0.0)
        out[index] = total / (index - start + 1)
    return out


def rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative strength index, seeded on the first `period` bars.

    Values before the window is full are computed on however many bars exist,
    so early entries are noisier but never NaN -- a NaN here would propagate
    into the GAF and poison an entire image.
    """
    deltas = np.diff(close, prepend=close[0])
    gains = np.clip(deltas, 0.0, None)
    losses = np.clip(-deltas, 0.0, None)
    out = np.full(len(close), 50.0, dtype=np.float64)
    for index in range(1, len(close)):
        start = max(0, index - period + 1)
        average_gain = gains[start:index + 1].mean()
        average_loss = losses[start:index + 1].mean()
        if average_loss <= 0.0:
            out[index] = 100.0 if average_gain > 0.0 else 50.0
        else:
            out[index] = 100.0 - 100.0 / (1.0 + average_gain / average_loss)
    return out


def rolling_volatility(close: np.ndarray, period: int = 20) -> np.ndarray:
    """Rolling standard deviation of log returns, expressed per bar."""
    returns = np.diff(np.log(close), prepend=np.log(close[0]))
    returns[0] = 0.0
    out = np.zeros(len(close), dtype=np.float64)
    for index in range(len(close)):
        start = max(0, index - period + 1)
        segment = returns[start:index + 1]
        out[index] = float(segment.std(ddof=1)) if len(segment) > 1 else 0.0
    return out


def moving_average(values: np.ndarray, period: int) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    cumulative = np.cumsum(values, dtype=np.float64)
    for index in range(len(values)):
        start = max(0, index - period + 1)
        total = cumulative[index] - (cumulative[start - 1] if start > 0 else 0.0)
        out[index] = total / (index - start + 1)
    return out


# ── volatility-adjusted labelling ───────────────────────────────────────────

@dataclass(frozen=True)
class LabelRule:
    """The numbers behind one label, kept so a label can be re-derived."""
    forward_return: float
    band: float
    sigma_per_bar: float
    horizon: int
    cost_floor: float
    method: str


def volatility_band(sigma_per_bar: float, horizon: int, k: float, cost_floor: float) -> float:
    """Threshold for a `horizon`-bar move to count as directional.

    Scales with sqrt(horizon) because independent per-bar returns accumulate
    variance linearly, not the return itself. Using sigma unscaled would make
    long horizons trivially "significant" and collapse the neutral class.

    `cost_floor` is a hard minimum covering brokerage, STT and slippage: a move
    smaller than the round-trip cost is not tradable however calm the market is,
    so it must not be labelled directional.
    """
    return max(k * sigma_per_bar * np.sqrt(max(horizon, 1)), cost_floor)


def volatility_label(current_close: float, future_close: float, sigma_per_bar: float,
                     horizon: int, k: float = 1.0, cost_floor: float = 0.0015
                     ) -> tuple[int, LabelRule]:
    forward_return = float(np.log(future_close / current_close))
    band = volatility_band(sigma_per_bar, horizon, k, cost_floor)
    if forward_return > band:
        label = CLASS_BULLISH
    elif forward_return < -band:
        label = CLASS_BEARISH
    else:
        label = CLASS_NEUTRAL
    return label, LabelRule(forward_return, band, sigma_per_bar, horizon, cost_floor,
                            f"|r| vs max({k}*sigma*sqrt(h), {cost_floor})")


# ── tactical numeric features ───────────────────────────────────────────────

TACTICAL_FEATURE_NAMES: tuple[str, ...] = (
    "return_1", "return_3", "return_5", "return_window",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "close_position_in_range",
    "log_volume", "relative_volume", "volume_trend",
    "rsi", "rsi_slope",
    "atr_ratio", "volatility_ratio",
    "ma_fast_distance", "ma_slow_distance", "ma_trend",
    "range_expansion", "close_vs_window_high", "close_vs_window_low",
    "minute_of_session_sin", "minute_of_session_cos", "session_progress",
    "market_return_window", "market_relative_strength",
)


def tactical_features(window: pd.DataFrame, market_window: pd.Series | None = None,
                      intraday: bool = True,
                      indicators: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """One fixed-length vector describing the last bar of `window`.

    Everything is a RATIO or a bounded quantity, never a raw price. A model fed
    absolute prices learns the price level of whichever symbols dominate the
    training set and transfers to nothing; ratios are comparable across symbols
    and across years, which is the whole point of a shared tactical model.
    """
    high = window["high"].to_numpy(dtype=np.float64)
    low = window["low"].to_numpy(dtype=np.float64)
    close = window["close"].to_numpy(dtype=np.float64)
    open_ = window["open"].to_numpy(dtype=np.float64)
    volume = window["volume"].to_numpy(dtype=np.float64)
    size = len(close)

    log_close = np.log(close)
    last = size - 1

    def horizon_return(bars: int) -> float:
        if size <= bars:
            return 0.0
        return float(log_close[last] - log_close[last - bars])

    candle_range = max(high[last] - low[last], 1e-12)
    body = abs(close[last] - open_[last])
    upper_wick = high[last] - max(close[last], open_[last])
    lower_wick = min(close[last], open_[last]) - low[last]

    average_volume = float(volume.mean()) if volume.size else 0.0
    recent_volume = float(volume[-5:].mean()) if size >= 5 else average_volume
    relative_volume = volume[last] / average_volume if average_volume > 0 else 1.0
    volume_trend = recent_volume / average_volume if average_volume > 0 else 1.0

    # Precomputed slices when the caller has them; otherwise compute in-window.
    # Both are causal; see `series_indicators` for the difference.
    if indicators is not None:
        rsi_series = indicators["rsi"]
        atr_series = indicators["atr"]
        volatility_series = indicators["volatility"]
        fast = indicators["ma_fast"]
        slow = indicators["ma_slow"]
    else:
        rsi_series = rsi(close)
        atr_series = atr(high, low, close)
        volatility_series = rolling_volatility(close)
        fast = moving_average(close, min(10, size))
        slow = moving_average(close, min(30, size))

    atr_ratio = atr_series[last] / close[last] if close[last] > 0 else 0.0
    window_volatility = float(np.std(np.diff(log_close), ddof=1)) if size > 2 else 0.0

    # Floor, not `> 0`. On a flat or perfectly linear series the true volatility
    # is zero and both terms are pure floating-point residue -- dividing them
    # yields an arbitrary number that changes with the PRICE MAGNITUDE, because
    # the residue of log() scales with the value being logged. A halted or
    # untraded stock would therefore emit a different feature value depending on
    # whether it trades at 50 or 5000, which is exactly the price dependence the
    # rest of the vector avoids. Real intraday volatility is around 1e-3 per
    # bar, so this threshold only ever catches the degenerate case.
    VOLATILITY_FLOOR = 1e-8
    volatility_ratio = (
        volatility_series[last] / window_volatility
        if window_volatility > VOLATILITY_FLOOR and volatility_series[last] > VOLATILITY_FLOOR
        else 1.0
    )

    early_range = float(np.mean(high[: size // 2] - low[: size // 2])) if size >= 4 else candle_range
    late_range = float(np.mean(high[size // 2:] - low[size // 2:])) if size >= 4 else candle_range
    range_expansion = late_range / early_range if early_range > 0 else 1.0

    window_high = float(high.max())
    window_low = float(low.min())

    # Intraday clock as sine/cosine. A raw minute count would tell the model that
    # 15:29 is numerically far from 09:15 while both are session edges; the
    # circular encoding keeps open and close adjacent, which is how they behave.
    if intraday and isinstance(window.index, pd.DatetimeIndex):
        stamp = window.index[last]
    elif intraday and "timestamp" in window.columns:
        stamp = pd.Timestamp(window["timestamp"].iloc[last])
    else:
        stamp = None
    if intraday and stamp is not None:
        minutes = (stamp.hour * 60 + stamp.minute) - (9 * 60 + 15)
        progress = float(np.clip(minutes / 375.0, 0.0, 1.0))
        angle = 2.0 * np.pi * progress
        minute_sin, minute_cos = float(np.sin(angle)), float(np.cos(angle))
    else:
        progress, minute_sin, minute_cos = 0.0, 0.0, 0.0

    if market_window is not None and len(market_window) >= 2:
        market_values = market_window.to_numpy(dtype=np.float64)
        market_return = float(np.log(market_values[-1] / market_values[0]))
    else:
        market_return = 0.0
    own_return = horizon_return(size - 1)
    relative_strength = own_return - market_return

    values = (
        horizon_return(1), horizon_return(3), horizon_return(5), own_return,
        body / candle_range, upper_wick / candle_range, lower_wick / candle_range,
        (close[last] - low[last]) / candle_range,
        float(np.log1p(max(volume[last], 0.0))), relative_volume, volume_trend,
        rsi_series[last] / 100.0,
        (rsi_series[last] - rsi_series[max(0, last - 3)]) / 100.0,
        atr_ratio, volatility_ratio,
        (close[last] - fast[last]) / close[last],
        (close[last] - slow[last]) / close[last],
        (fast[last] - slow[last]) / close[last],
        range_expansion,
        (close[last] - window_high) / close[last],
        (close[last] - window_low) / close[last],
        minute_sin, minute_cos, progress,
        market_return, relative_strength,
    )
    vector = np.asarray(values, dtype=np.float32)
    # Any non-finite value would spread through batch statistics and destroy a
    # whole training step, so clamp at the source rather than downstream.
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


assert len(TACTICAL_FEATURE_NAMES) == 26, "feature names must match the vector length"


# ── multi-channel GAF ───────────────────────────────────────────────────────

def _gaf_pair(signal: np.ndarray) -> np.ndarray:
    """GASF and GADF for one already-scaled signal."""
    x = scale_to_unit_interval(signal)
    sin_phi = np.sqrt(np.clip(1.0 - x * x, 0.0, 1.0))
    gasf = np.outer(x, x) - np.outer(sin_phi, sin_phi)
    gadf = np.outer(sin_phi, x) - np.outer(x, sin_phi)
    return np.stack((gasf, gadf), axis=0).astype(np.float32)


GAF_CHANNEL_NAMES: tuple[str, ...] = (
    "return_gasf", "return_gadf",
    "relvolume_gasf", "relvolume_gadf",
    "rsi_gasf", "rsi_gadf",
)


def multi_channel_gaf(window: pd.DataFrame,
                      indicators: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Six-channel GAF: price return, relative volume, RSI.

    Each signal is scaled INDEPENDENTLY within its own window before encoding.
    Scaling them jointly would let a volume spike compress the return signal
    into a flat band, which is precisely the information the model needs most.
    """
    close = window["close"].to_numpy(dtype=np.float64)
    volume = window["volume"].to_numpy(dtype=np.float64)

    returns = np.diff(np.log(close), prepend=np.log(close[0]))
    returns[0] = 0.0

    average_volume = volume.mean()
    relative_volume = volume / average_volume if average_volume > 0 else np.zeros_like(volume)

    rsi_series = indicators["rsi"] if indicators is not None else rsi(close)

    return np.concatenate((
        _gaf_pair(returns),
        _gaf_pair(relative_volume),
        _gaf_pair(rsi_series),
    ), axis=0)


# ── rule-based pattern flags ────────────────────────────────────────────────

@dataclass(frozen=True)
class PatternDecision:
    flag: int
    name: str
    reason: str
    thresholds: dict[str, float] = field(default_factory=dict)


def pattern_flag(window: pd.DataFrame,
                 breakout_lookback: int = 20,
                 volume_multiple: float = 1.5,
                 rsi_oversold: float = 30.0,
                 rsi_overbought: float = 70.0,
                 trend_threshold: float = 0.002,
                 indicators: dict[str, np.ndarray] | None = None) -> PatternDecision:
    """Classify the window's last bar by transparent arithmetic rules.

    These are approximations, not chart patterns. "Bullish breakout" means the
    close exceeded the prior N-bar high on above-average volume -- nothing more.
    The rule and its numbers are returned with every decision so a flag can be
    checked rather than believed.

    Order matters: breakouts are tested before reversals because a bar can
    satisfy both, and a confirmed break of a level is the stronger statement.
    """
    high = window["high"].to_numpy(dtype=np.float64)
    low = window["low"].to_numpy(dtype=np.float64)
    close = window["close"].to_numpy(dtype=np.float64)
    volume = window["volume"].to_numpy(dtype=np.float64)
    size = len(close)
    last = size - 1

    lookback = min(breakout_lookback, size - 1)
    if lookback < 2:
        return PatternDecision(PATTERN_NONE, "NONE", "window too short for any rule", {})

    prior_high = float(high[last - lookback:last].max())
    prior_low = float(low[last - lookback:last].min())
    average_volume = float(volume[:-1].mean()) if size > 1 else 0.0
    volume_ratio = volume[last] / average_volume if average_volume > 0 else 1.0

    if indicators is not None:
        rsi_series, fast, slow = indicators["rsi"], indicators["ma_fast"], indicators["ma_slow"]
    else:
        rsi_series = rsi(close)
        fast = moving_average(close, min(10, size))
        slow = moving_average(close, min(30, size))
    trend = (fast[last] - slow[last]) / close[last] if close[last] > 0 else 0.0

    thresholds = {
        "prior_high": prior_high, "prior_low": prior_low,
        "volume_ratio": float(volume_ratio), "volume_multiple": volume_multiple,
        "rsi": float(rsi_series[last]), "trend": float(trend),
        "trend_threshold": trend_threshold, "lookback": float(lookback),
    }

    if close[last] > prior_high and volume_ratio >= volume_multiple:
        return PatternDecision(PATTERN_BULLISH_BREAKOUT, "BULLISH_BREAKOUT",
                               f"close {close[last]:.2f} > prior {lookback}-bar high {prior_high:.2f} "
                               f"with volume {volume_ratio:.2f}x average", thresholds)

    if close[last] < prior_low and volume_ratio >= volume_multiple:
        return PatternDecision(PATTERN_BEARISH_BREAKDOWN, "BEARISH_BREAKDOWN",
                               f"close {close[last]:.2f} < prior {lookback}-bar low {prior_low:.2f} "
                               f"with volume {volume_ratio:.2f}x average", thresholds)

    # Reversal: an extreme RSI reading that has begun to turn back. Requiring the
    # turn matters -- RSI below 30 alone marks a downtrend, not a reversal.
    if rsi_series[last] <= rsi_oversold and rsi_series[last] > rsi_series[max(0, last - 1)]:
        return PatternDecision(PATTERN_BULLISH_REVERSAL, "BULLISH_REVERSAL",
                               f"RSI {rsi_series[last]:.1f} <= {rsi_oversold} and turning up", thresholds)

    if rsi_series[last] >= rsi_overbought and rsi_series[last] < rsi_series[max(0, last - 1)]:
        return PatternDecision(PATTERN_BEARISH_REVERSAL, "BEARISH_REVERSAL",
                               f"RSI {rsi_series[last]:.1f} >= {rsi_overbought} and turning down", thresholds)

    if abs(trend) >= trend_threshold:
        direction = "up" if trend > 0 else "down"
        return PatternDecision(PATTERN_CONTINUATION, "CONTINUATION",
                               f"fast MA {direction} of slow MA by {abs(trend):.4f} of price", thresholds)

    return PatternDecision(PATTERN_NONE, "NONE",
                           "no breakout, reversal or trend condition met", thresholds)


SEQUENCE_CHANNEL_NAMES: tuple[str, ...] = (
    "log_open", "log_high", "log_low", "log_close", "relative_volume",
)


def window_sequence(window: pd.DataFrame) -> np.ndarray:
    """The raw bar sequence, scale-free, for the recurrent stream.

    The GAF encodes pairwise correlation structure; it does not preserve the
    ordered series itself, and a CNN over it cannot express "this happened, then
    that happened". HCLA needs both, so the sequence is stored alongside the
    image rather than reconstructed from it -- GAF is not invertible.

    Normalisation is window-local and price-free: OHLC become log ratios to the
    window's LAST close, volume becomes a multiple of the window mean. So a
    stock at 50 and one at 5000 with the same shape produce the same array,
    which is what allows one model to serve every symbol.

    Uses the last close as the reference rather than the first because the last
    bar is the decision point: every value then reads as "how far from here".
    """
    close = window["close"].to_numpy(dtype=np.float64)
    reference = close[-1] if close[-1] > 0 else 1.0
    volume = window["volume"].to_numpy(dtype=np.float64)
    average_volume = volume.mean()

    columns = [
        np.log(window["open"].to_numpy(dtype=np.float64) / reference),
        np.log(window["high"].to_numpy(dtype=np.float64) / reference),
        np.log(window["low"].to_numpy(dtype=np.float64) / reference),
        np.log(close / reference),
        volume / average_volume if average_volume > 0 else np.zeros_like(volume),
    ]
    sequence = np.stack(columns, axis=1).astype(np.float32)
    return np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0)


def series_indicators(bars: pd.DataFrame, rsi_period: int = 14, atr_period: int = 14,
                      volatility_period: int = 20) -> dict[str, np.ndarray]:
    """Compute every indicator ONCE for a whole timeframe.

    Why this exists: the per-window path recomputed RSI, ATR, volatility and two
    moving averages inside every window, and `multi_channel_gaf`,
    `tactical_features` and `pattern_flag` each did it independently -- so RSI
    was calculated three times per window. Over tens of thousands of windows
    that is the difference between minutes and hours, and it looks like a hang
    because nothing prints.

    Semantics: values here use all history up to index i, whereas the per-window
    path restarted at each window's first bar. Both are causal -- neither reads
    the future -- but the series version is the more faithful indicator, since
    a 14-period RSI computed from only 14 bars of context is not really a
    14-period RSI. The trade-off is that an identical window appearing at two
    positions can now differ, which is why the per-window path is kept for tests
    and for callers that want window-independence.
    """
    close = bars["close"].to_numpy(dtype=np.float64)
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    return {
        "rsi": rsi(close, rsi_period),
        "atr": atr(high, low, close, atr_period),
        "volatility": rolling_volatility(close, volatility_period),
        "ma_fast": moving_average(close, 10),
        "ma_slow": moving_average(close, 30),
    }


def slice_indicators(indicators: dict[str, np.ndarray], start: int, end: int) -> dict[str, np.ndarray]:
    """Window view of precomputed series. Pure slicing, no recomputation."""
    return {name: values[start:end] for name, values in indicators.items()}


def sigma_series(bars: pd.DataFrame, period: int = 20) -> np.ndarray:
    """Per-bar volatility used for labelling, computed once for the whole frame.

    Computed on the full resampled series rather than per window because the
    label describes a FUTURE move, and the volatility estimate that scales it
    should reflect the regime at that point rather than the 60 bars that happen
    to be in view.
    """
    close = bars["close"].to_numpy(dtype=np.float64)
    return rolling_volatility(close, period)
