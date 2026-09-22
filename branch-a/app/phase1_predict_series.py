"""Branch A inference over a WHOLE series, not a single as-of point.

`phase1_predict.py` answers "what is the call right now" -- one window, the most
recent. Charting actual-versus-predicted needs the same answer at every bar, so
this module walks the window forward and batches the results.

It reuses the builder's own feature functions for exactly the reason
phase1_predict's docstring gives: a reimplementation drifts silently and the
model then receives inputs from a distribution it never saw, returning confident
nonsense with no error raised. The only thing changed here is WHICH window is
built -- `build_window_inputs` takes an explicit end position where
`build_inputs` hard-codes the last one.

WHAT THIS CANNOT DO. Branch A is a three-class classifier: DOWN / NO_TRADE / UP.
It does not forecast a price, so there is no "predicted price" line to draw
against the actual one. Asking it for a price would mean inventing a magnitude
the model never estimated. The honest chart marks the predicted DIRECTION on the
real price series, which is what `plot_series` produces.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .contextual_tfrecord_builder import load_company_context
from .phase1_predict import DEFAULT_WINDOW, NotEnoughData, load_bars, load_model
from .tactical_features import (
    CLASS_NAMES, horizon_for, multi_channel_gaf, pattern_flag,
    series_indicators, slice_indicators, tactical_features, window_sequence,
)


def build_window_inputs(bars: pd.DataFrame, end: int, context, timeframe: str,
                        window_size: int, indicators) -> dict:
    """Model inputs for the window ENDING at `end` (exclusive), as one sample.

    `indicators` is computed once over the whole series by the caller and sliced
    here. That matches the builder, where indicators are computed per timeframe
    and sliced per window -- recomputing them on each 60-bar slice would give
    different values for the same bars and break parity with training.
    """
    start = end - window_size
    window = bars.iloc[start:end]
    sliced = slice_indicators(indicators, start, end)
    window_end = pd.Timestamp(window["timestamp"].iloc[-1])
    pattern = pattern_flag(window, indicators=sliced)

    return {
        "image": np.transpose(multi_channel_gaf(window, indicators=sliced),
                              (1, 2, 0)).astype(np.float32),
        "sequence": window_sequence(window),
        "tactical": tactical_features(window, None, timeframe != "1d",
                                      indicators=sliced),
        "pattern": np.int32(pattern.flag),
        "symbol_id": np.int32(context.symbol_id),
        "exchange_id": np.int32(context.exchange_id),
        "sector_id": np.int32(context.sector_id),
        "industry_id": np.int32(context.industry_id),
        "subindustry_id": np.int32(context.subindustry_id),
        "asset_type_id": np.int32(context.asset_type_id),
        "market_cap_bucket": np.int32(context.market_cap_bucket),
        "index_ids": np.asarray(context.index_ids_on(window_end), dtype=np.int32),
    }


def predict_series(symbol: str, timeframe: str, experiment: str,
                   artifacts: Path | None = None,
                   window_size: int = DEFAULT_WINDOW,
                   batch_size: int = 256) -> pd.DataFrame:
    """One row per window: its end bar, the close there, and the model's call."""
    bars = load_bars(symbol, timeframe).reset_index(drop=True)
    if len(bars) < window_size:
        raise NotEnoughData(
            f"{symbol} {timeframe}: need {window_size} bars, have {len(bars)}")

    context = load_company_context(symbol)
    indicators = series_indicators(bars)
    model = load_model(experiment, timeframe, artifacts)

    ends = range(window_size, len(bars) + 1)
    samples = [build_window_inputs(bars, e, context, timeframe, window_size,
                                   indicators) for e in ends]
    stacked = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
    probabilities = model.predict(stacked, batch_size=batch_size, verbose=0)
    probabilities = np.asarray(probabilities, dtype="float64")

    horizon = horizon_for(timeframe)
    end_positions = np.fromiter(ends, dtype=int)
    out = pd.DataFrame({
        "timestamp": bars["timestamp"].to_numpy()[end_positions - 1],
        "close": bars["close"].to_numpy()[end_positions - 1],
        "predicted_class": probabilities.argmax(axis=1),
        "confidence": probabilities.max(axis=1),
    })
    for i, name in enumerate(CLASS_NAMES):
        out[f"p_{name}"] = probabilities[:, i]
    out["predicted"] = [CLASS_NAMES[i] for i in out["predicted_class"]]

    # The realised outcome, for scoring. NaN on the final `horizon` rows, where
    # the future has not happened yet -- those are genuine live predictions and
    # are kept rather than dropped, so the caller can see them as such.
    future = bars["close"].shift(-horizon).to_numpy()[end_positions - 1]
    out["future_close"] = future
    out["realised_return"] = future / out["close"] - 1.0
    out["horizon_bars"] = horizon
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--experiment", default="test_100k")
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    frame = predict_series(args.symbol, args.timeframe, args.experiment,
                           args.artifacts, args.window)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    counts = frame["predicted"].value_counts()
    print(f"{args.symbol} {args.timeframe}: {len(frame)} windows -> {args.out}")
    print(f"  horizon: {frame['horizon_bars'].iloc[0]} bars")
    print("  predicted:", ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
