"""Branch A inference — turn (symbol, timeframe) into a prediction.

Reuses the BUILDER'S OWN feature functions rather than reimplementing them.
That is the single most important property of this module. A reimplementation
drifts the first time either copy is edited, and the drift is invisible: the
model receives inputs from a distribution it never saw and returns a confident
wrong answer with no error raised.

Reads from MySQL, so it works today without the live feed. When the tick path
arrives it substitutes at `load_bars` only; everything after stays identical,
which is what makes the parity check in the live plan meaningful.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .contextual_tfrecord_builder import load_company_context
from .tactical_features import (
    CLASS_NAMES, PATTERN_NAMES, horizon_for, multi_channel_gaf, pattern_flag,
    series_indicators, slice_indicators, tactical_features, window_sequence,
)
from .tfrecord_builder import load_ohlcv, resample_ohlcv

DEFAULT_WINDOW = 60


class NotEnoughData(RuntimeError):
    """Raised rather than returning a guess. A refusal is a valid outcome."""


def load_bars(symbol: str, timeframe: str, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Resampled bars up to `as_of`, newest last.

    Filtering happens BEFORE resampling. Filtering afterwards would let bars
    partially built from post-`as_of` data survive, which is lookahead in the
    one place it is hardest to notice -- a backtest would quietly outperform.
    """
    frame = load_ohlcv(symbol)
    if as_of is not None:
        frame = frame[frame["timestamp"] <= as_of]
    if frame.empty:
        raise NotEnoughData(f"no rows for {symbol} at or before {as_of}")
    return resample_ohlcv(frame, timeframe)


def build_inputs(bars: pd.DataFrame, symbol: str, timeframe: str,
                 window_size: int = DEFAULT_WINDOW) -> tuple[dict, dict]:
    """Model inputs for the most recent complete window, plus metadata."""
    if len(bars) < window_size:
        raise NotEnoughData(f"{symbol} {timeframe}: need {window_size} bars, have {len(bars)}")

    window = bars.iloc[-window_size:]
    # Indicators over ALL available bars, then sliced -- matching the builder,
    # where they are computed per timeframe and sliced per window. Computing
    # them on the 60-bar slice alone would give different values for the same
    # bars and break parity with training.
    indicators = slice_indicators(series_indicators(bars),
                                  len(bars) - window_size, len(bars))

    context = cached_context(symbol)
    window_end = pd.Timestamp(window["timestamp"].iloc[-1])
    pattern = pattern_flag(window, indicators=indicators)

    inputs = {
        "image": np.transpose(multi_channel_gaf(window, indicators=indicators),
                              (1, 2, 0))[None, ...].astype(np.float32),
        "sequence": window_sequence(window)[None, ...],
        "tactical": tactical_features(window, None, timeframe != "1d",
                                      indicators=indicators)[None, ...],
        "pattern": np.array([[pattern.flag]], dtype=np.int32),
        "symbol_id": np.array([[context.symbol_id]], dtype=np.int32),
        "exchange_id": np.array([[context.exchange_id]], dtype=np.int32),
        "sector_id": np.array([[context.sector_id]], dtype=np.int32),
        "industry_id": np.array([[context.industry_id]], dtype=np.int32),
        "subindustry_id": np.array([[context.subindustry_id]], dtype=np.int32),
        "asset_type_id": np.array([[context.asset_type_id]], dtype=np.int32),
        "market_cap_bucket": np.array([[context.market_cap_bucket]], dtype=np.int32),
        "index_ids": np.array([context.index_ids_on(window_end)], dtype=np.int32),
    }
    meta = {
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "window_end": window_end.isoformat(),
        "bars_used": int(window_size),
        "bars_available": int(len(bars)),
        "last_close": float(window["close"].iloc[-1]),
        "pattern": pattern.name,
        "pattern_reason": pattern.reason,
        "horizon_bars": horizon_for(timeframe),
    }
    return inputs, meta


_MODEL_CACHE: dict[str, object] = {}
_TRUNK_CACHE: dict[str, object] = {}
_CONTEXT_CACHE: dict[str, object] = {}


def cached_context(symbol: str):
    """Company context, fetched once per symbol per process.

    It is static data -- sector, industry, index membership -- and a MySQL round
    trip on every prediction is pure latency. Index membership does change, but
    on a timescale of weeks; a service restart picks it up.
    """
    key = symbol.upper()
    if key not in _CONTEXT_CACHE:
        _CONTEXT_CACHE[key] = load_company_context(symbol)
    return _CONTEXT_CACHE[key]


def load_model(experiment: str, timeframe: str, artifacts: Path | None = None):
    """Load once and keep. A Keras load costs seconds; per-request is unusable."""
    key = f"{experiment}/{timeframe}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    import tensorflow as tf
    from . import phase1_training  # registers the custom layers for deserialisation

    root = artifacts or Path("artifacts")
    directory = root / experiment / "models"
    # Prefer the best-epoch checkpoint; the plain file is the last epoch, which
    # with early stopping disabled is typically the most overfit.
    for candidate in (directory / f"{timeframe}.best.keras", directory / f"{timeframe}.keras"):
        if candidate.exists():
            model = tf.keras.models.load_model(candidate)
            _MODEL_CACHE[key] = model
            return model
    raise FileNotFoundError(f"no trained model for {timeframe} under {directory}")


def predict(symbol: str, timeframe: str, experiment: str = "branch_a_axisbank_full",
            as_of: str | None = None, artifacts: Path | None = None,
            window_size: int = DEFAULT_WINDOW) -> dict:
    stamp = pd.Timestamp(as_of) if as_of else None
    bars = load_bars(symbol, timeframe, stamp)
    inputs, meta = build_inputs(bars, symbol, timeframe, window_size)

    model = load_model(experiment, timeframe, artifacts)

    # ONE forward pass for both outputs.
    #
    # The previous version called model.predict() and then built a NEW
    # tf.keras.Model to extract the embedding and predicted again -- so every
    # request paid for graph construction plus two passes. Graph construction
    # alone is tens of milliseconds and is entirely avoidable: the trunk is
    # built once and cached, and both heads come from a single call.
    key = f"{experiment}/{timeframe}"
    trunk = _TRUNK_CACHE.get(key)
    if trunk is None:
        try:
            import tensorflow as tf
            trunk = tf.keras.Model(model.inputs, [model.output, model.layers[-2].output])
            _TRUNK_CACHE[key] = trunk
        except Exception:
            # A model whose penultimate layer cannot be tapped still predicts;
            # it simply returns no embedding.
            _TRUNK_CACHE[key] = False
            trunk = False

    if trunk is not False:
        outputs = trunk.predict(inputs, verbose=0)
        probabilities = outputs[0][0]
        vector = outputs[1][0]
        norm = float(np.linalg.norm(vector)) or 1.0
        embedding = (vector / norm).astype(float).round(6).tolist()
    else:
        probabilities = model.predict(inputs, verbose=0)[0]
        embedding = []

    index = int(np.argmax(probabilities))

    return {
        **meta,
        "direction": CLASS_NAMES[index],
        "confidence": round(float(probabilities[index]), 4),
        "probabilities": {name: round(float(probabilities[i]), 4)
                          for i, name in enumerate(CLASS_NAMES)},
        # Stated explicitly: raw softmax is systematically overconfident and has
        # NOT been temperature-calibrated. Treat it as a ranking, not a
        # probability, until calibration is added.
        "confidence_calibrated": False,
        "experiment": experiment,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "embedding": embedding,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--experiment", default="branch_a_axisbank_full")
    parser.add_argument("--as-of", default=None, help="Predict as of this timestamp")
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    args = parser.parse_args()

    try:
        result = predict(args.symbol, args.timeframe, args.experiment,
                         args.as_of, args.artifacts)
    except (NotEnoughData, FileNotFoundError) as error:
        print(json.dumps({"error": str(error)}) if args.json else f"cannot predict: {error}")
        raise SystemExit(1)

    if args.json:
        print(json.dumps(result))
        return
    print(f"\n  {result['symbol']}  {result['timeframe']}  →  {result['direction']}  "
          f"({result['confidence']:.2f})")
    print(f"  probabilities  " + "  ".join(
        f"{name} {value:.3f}" for name, value in result["probabilities"].items()))
    print(f"  pattern        {result['pattern']}")
    print(f"  window end     {result['window_end']}   last close {result['last_close']}")
    print(f"  horizon        {result['horizon_bars']} bars ahead\n")


if __name__ == "__main__":
    main()
