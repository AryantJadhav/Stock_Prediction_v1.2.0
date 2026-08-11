"""Tests for the Phase 1 tactical feature layer.

Focused on the properties that would silently corrupt a dataset rather than
raise: label leakage, non-finite values reaching the GAF, and horizon scaling.
A wrong number here produces a model that trains happily and means nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.tactical_features import (
    CLASS_BEARISH, CLASS_BULLISH, CLASS_NEUTRAL, GAF_CHANNEL_NAMES, HORIZON_BARS,
    PATTERN_BEARISH_BREAKDOWN, PATTERN_BULLISH_BREAKOUT, TACTICAL_FEATURE_NAMES,
    atr, horizon_for, multi_channel_gaf, pattern_flag, rsi, tactical_features,
    volatility_band, volatility_label,
)


def make_bars(count: int = 60, start: float = 100.0, drift: float = 0.0,
              volume: float = 1000.0) -> pd.DataFrame:
    index = pd.date_range("2026-01-01 09:15", periods=count, freq="1min")
    close = start * np.exp(np.cumsum(np.full(count, drift)))
    return pd.DataFrame({
        "timestamp": index,
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.998,
        "close": close,
        "volume": np.full(count, volume),
    })


def test_horizons_match_specification():
    assert HORIZON_BARS == {"3m": 5, "5m": 5, "15m": 4, "45m": 3, "1h": 3, "1d": 3}
    assert horizon_for("15m") == 4
    with pytest.raises(ValueError):
        horizon_for("7m")


def test_band_scales_with_square_root_of_horizon():
    single = volatility_band(0.01, 1, k=1.0, cost_floor=0.0)
    quadruple = volatility_band(0.01, 4, k=1.0, cost_floor=0.0)
    # Four bars should widen the band by 2x, not 4x -- variance accumulates
    # linearly, the return does not.
    assert quadruple == pytest.approx(2.0 * single)


def test_cost_floor_prevents_labelling_untradable_moves():
    # A calm market would otherwise make a 0.02% move "bullish".
    label, rule = volatility_label(100.0, 100.02, sigma_per_bar=1e-6, horizon=1,
                                   k=1.0, cost_floor=0.0015)
    assert label == CLASS_NEUTRAL
    assert rule.band == pytest.approx(0.0015)


def test_directional_labels_respond_to_volatility():
    quiet = volatility_label(100.0, 101.0, sigma_per_bar=0.001, horizon=1)[0]
    wild = volatility_label(100.0, 101.0, sigma_per_bar=0.05, horizon=1)[0]
    # Same 1% move: decisive when the market is calm, noise when it is not.
    assert quiet == CLASS_BULLISH
    assert wild == CLASS_NEUTRAL
    assert volatility_label(100.0, 99.0, sigma_per_bar=0.001, horizon=1)[0] == CLASS_BEARISH


def test_label_rule_is_auditable():
    _, rule = volatility_label(100.0, 102.0, sigma_per_bar=0.002, horizon=4)
    assert rule.horizon == 4
    assert rule.forward_return == pytest.approx(np.log(1.02))
    assert "sigma" in rule.method


def test_multi_channel_gaf_shape_and_range():
    image = multi_channel_gaf(make_bars(60, drift=0.0005))
    assert image.shape == (len(GAF_CHANNEL_NAMES), 60, 60)
    assert np.isfinite(image).all()
    # GAF entries are cosines of summed angles, so they cannot leave [-1, 1].
    assert image.min() >= -1.0001 and image.max() <= 1.0001


def test_gaf_survives_a_flat_window():
    # Zero variance would divide by zero in a naive scaler; the result must be
    # finite rather than NaN, because one NaN poisons a whole training batch.
    flat = make_bars(60, drift=0.0)
    flat["volume"] = 0.0
    image = multi_channel_gaf(flat)
    assert np.isfinite(image).all()


def test_tactical_vector_length_and_finiteness():
    vector = tactical_features(make_bars(60, drift=0.0004))
    assert vector.shape == (len(TACTICAL_FEATURE_NAMES),)
    assert np.isfinite(vector).all()


def test_tactical_vector_uses_no_absolute_price():
    """A 100x price change must not move the features.

    Tolerance note: the vector is float32 and several features are ratios of
    DIFFERENCES of similar large numbers, e.g. (close - moving_average) / close.
    At a price of 5000 those differences lose precision relative to a price of
    50, so bit-identical output is not achievable and demanding it tests the
    floating-point format rather than the code.

    A relative tolerance of 1e-3 still catches what this test is for: genuine
    price-level dependence would show up as a difference of order 1, not 1e-5.
    The per-feature report exists so a failure names the offending feature
    instead of dumping two arrays.
    """
    cheap = tactical_features(make_bars(60, start=50.0, drift=0.0004))
    expensive = tactical_features(make_bars(60, start=5000.0, drift=0.0004))

    # log_volume is expected to differ only if volume differs; here it does not,
    # but it is excluded because it is the one feature that is deliberately not
    # scale-free.
    volume_index = TACTICAL_FEATURE_NAMES.index("log_volume")

    offenders = []
    for index, name in enumerate(TACTICAL_FEATURE_NAMES):
        if index == volume_index:
            continue
        left, right = float(cheap[index]), float(expensive[index])
        scale = max(abs(left), abs(right), 1e-6)
        if abs(left - right) / scale > 1e-3:
            offenders.append(f"{name}: {left:.8g} vs {right:.8g}")

    assert not offenders, "features changed with price level: " + "; ".join(offenders)


def test_volatility_ratio_is_stable_on_a_flat_series():
    """A stock that does not move must not produce a magnitude-dependent feature.

    With zero true volatility the ratio is residue over residue, and the residue
    of log() grows with the value logged -- so without a floor a halted stock at
    5000 and one at 50 emit different values for identical behaviour. Regression
    test for exactly that.
    """
    index = TACTICAL_FEATURE_NAMES.index("volatility_ratio")
    flat_cheap = tactical_features(make_bars(60, start=50.0, drift=0.0))
    flat_expensive = tactical_features(make_bars(60, start=5000.0, drift=0.0))
    linear_cheap = tactical_features(make_bars(60, start=50.0, drift=0.0004))
    linear_expensive = tactical_features(make_bars(60, start=5000.0, drift=0.0004))

    for vector in (flat_cheap, flat_expensive, linear_cheap, linear_expensive):
        assert vector[index] == pytest.approx(1.0), "degenerate volatility must fall back to 1.0"


def test_volatility_ratio_still_responds_to_real_volatility():
    # The floor must not flatten genuine signal: a window whose second half is
    # far more volatile should report a ratio above 1.
    index = TACTICAL_FEATURE_NAMES.index("volatility_ratio")
    rng = np.random.default_rng(7)
    calm = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.0002, 40)))
    wild = calm[-1] * np.exp(np.cumsum(rng.normal(0, 0.01, 20)))
    close = np.concatenate([calm, wild])
    bars = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01 09:15", periods=60, freq="1min"),
        "open": close * 0.999, "high": close * 1.002,
        "low": close * 0.998, "close": close, "volume": np.full(60, 1000.0),
    })
    assert tactical_features(bars)[index] > 1.5


def test_breakout_requires_both_price_and_volume():
    bars = make_bars(40, drift=0.0)
    bars.loc[bars.index[-1], ["high", "close"]] = [200.0, 199.0]

    quiet = pattern_flag(bars.copy())
    assert quiet.flag != PATTERN_BULLISH_BREAKOUT, "price alone must not trigger a breakout"

    loud = bars.copy()
    loud.loc[loud.index[-1], "volume"] = 5000.0
    decision = pattern_flag(loud)
    assert decision.flag == PATTERN_BULLISH_BREAKOUT
    assert "prior" in decision.reason and decision.thresholds["volume_ratio"] > 1.5


def test_breakdown_is_detected():
    bars = make_bars(40, drift=0.0)
    bars.loc[bars.index[-1], ["low", "close"]] = [10.0, 11.0]
    bars.loc[bars.index[-1], "volume"] = 5000.0
    assert pattern_flag(bars).flag == PATTERN_BEARISH_BREAKDOWN


def test_pattern_decision_always_explains_itself():
    decision = pattern_flag(make_bars(60, drift=0.0))
    assert decision.reason and isinstance(decision.thresholds, dict)


def test_rsi_bounds_and_extremes():
    rising = rsi(np.linspace(100, 200, 60))
    falling = rsi(np.linspace(200, 100, 60))
    assert (rising >= 0).all() and (rising <= 100).all()
    assert rising[-1] > 70 and falling[-1] < 30


def test_atr_is_non_negative():
    bars = make_bars(60, drift=0.001)
    values = atr(bars["high"].to_numpy(), bars["low"].to_numpy(), bars["close"].to_numpy())
    assert (values >= 0).all() and np.isfinite(values).all()
