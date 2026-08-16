"""Turn a trained TFT checkpoint into strategic features on disk.

This is Branch B's OUTPUT layer. Training produces a checkpoint that predicts
quantiles of the minute close price; nothing in the repo previously turned that
into anything a downstream consumer could read. This module does, emitting one
row per (company, forecast origin, horizon) with:

  * the forecast distribution        -- every quantile the checkpoint was trained on
  * a directional read               -- P(bull) / P(neutral) / P(bear)
  * an uncertainty measure           -- the 80% interval width, as a fraction of price
  * the market regime at the origin  -- the same label the model saw as an input

WHAT THIS IS NOT: it does not decide BUY/SELL/HOLD, and it does not feed any
assembler. It writes a Parquet file and stops. Wiring it into a fusion model is
a separate, deliberate step.

Direction probabilities are DERIVED from the quantile forecast, not separately
trained. The checkpoint's quantiles are points on the predicted CDF, so the
probability of finishing above a threshold is read off by interpolating that
CDF -- see ``probability_at_or_below``. Two honest consequences:

  * Resolution is limited by the number of quantiles. Five (the current
    ModelConfig default) is usable; the three this repo trained with before is
    too coarse to read a probability off meaningfully.
  * The model was fit with a pinball loss on price levels, not a classification
    objective, so these are calibrated only insofar as the quantiles are. The
    ``interval_80_coverage`` metric from ``branch_b.evaluate`` is the check on
    that, and should be looked at before trusting these numbers.

Horizons are reported at a few checkpoints along the forecast (default 15/30/45/
60 minutes) rather than for all 60 steps, which keeps the output narrow enough
to be read directly while still showing how the view evolves with distance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pytorch_forecasting import TemporalFusionTransformer

from .calendars import load_rbi_dates, set_active_rbi_dates
from .config import DataConfig, ModelConfig
from .data import ParquetMinuteReader, build_tft_dataset, prepare_minute_frame
from .evaluate import select_categorical_encoders
from .regime import forecast_regime

SESSION_OPEN_MINUTE = 9 * 60 + 15


def probability_at_or_below(quantile_values: np.ndarray, quantile_levels: np.ndarray,
                            threshold: np.ndarray) -> np.ndarray:
    """P(X <= threshold), read off the predicted CDF by interpolation.

    ``quantile_values`` is (..., n_quantiles) in price units and must be sorted
    ascending along the last axis; ``quantile_levels`` are the matching
    cumulative probabilities (0.1, 0.25, ...). Interpolation is linear between
    adjacent quantiles.

    Beyond the outermost quantiles the CDF is extrapolated along the slope of
    the nearest segment and then clipped into [0, 1]. Clamping to the outer
    levels instead (the obvious alternative) would assert P >= 0.1 for ANY
    threshold below the 10th percentile no matter how far below it sits, which
    reads as false confidence exactly where the model is least informative.
    """
    values = np.asarray(quantile_values, dtype="float64")
    levels = np.asarray(quantile_levels, dtype="float64")
    if values.shape[-1] != levels.shape[0]:
        raise ValueError(f"{values.shape[-1]} quantile values vs {levels.shape[0]} levels")
    if values.shape[-1] < 2:
        raise ValueError("need at least two quantiles to interpolate a CDF")

    flat = values.reshape(-1, values.shape[-1])
    point = np.asarray(threshold, dtype="float64").reshape(-1)
    result = np.empty(flat.shape[0], dtype="float64")
    for row in range(flat.shape[0]):
        result[row] = np.interp(point[row], flat[row], levels)
        # np.interp clamps outside the range; replace those with a linear
        # extension of the end segment so distance from the tail still matters.
        if point[row] < flat[row, 0]:
            span = flat[row, 1] - flat[row, 0]
            slope = (levels[1] - levels[0]) / span if span > 0 else 0.0
            result[row] = levels[0] + slope * (point[row] - flat[row, 0])
        elif point[row] > flat[row, -1]:
            span = flat[row, -1] - flat[row, -2]
            slope = (levels[-1] - levels[-2]) / span if span > 0 else 0.0
            result[row] = levels[-1] + slope * (point[row] - flat[row, -1])
    return np.clip(result, 0.0, 1.0).reshape(values.shape[:-1])


def direction_probabilities(quantile_values: np.ndarray, quantile_levels: np.ndarray,
                            reference: np.ndarray, neutral_band: float) -> dict[str, np.ndarray]:
    """Split the forecast distribution into bear / neutral / bull mass.

    ``neutral_band`` is a FRACTION of the reference price: a move smaller than
    +/- band counts as neutral. Without it "bullish" would mean "up by any
    amount at all", which at minute granularity is close to a coin flip and
    tells a downstream consumer nothing.
    """
    if not 0.0 <= neutral_band < 1.0:
        raise ValueError(f"neutral_band must be in [0, 1), got {neutral_band}")
    lower = reference * (1.0 - neutral_band)
    upper = reference * (1.0 + neutral_band)
    probability_bear = probability_at_or_below(quantile_values, quantile_levels, lower)
    probability_at_or_below_upper = probability_at_or_below(quantile_values, quantile_levels, upper)
    probability_bull = 1.0 - probability_at_or_below_upper
    # Clipped because the two interpolations are independent and can, in the
    # degenerate case of a flat forecast, cross by a rounding margin.
    probability_neutral = np.clip(1.0 - probability_bull - probability_bear, 0.0, 1.0)
    return {"bear": probability_bear, "neutral": probability_neutral, "bull": probability_bull}


class StrategicEmbedding:
    """Capture the TFT's final hidden representation as a dense vector.

    ``pre_output_gate_norm`` is the last layer before the quantile head, so its
    output is everything the model has concluded about the sequence, just before
    that conclusion is collapsed into five numbers. Mean-pooling over the
    forecast steps gives one fixed-width vector per forecast origin.

    This is the "strategic latent embedding" an assembler can consume alongside
    the explicit forecasts: it carries the structure the quantiles cannot
    express -- which variables mattered, what regime the encoder inferred --
    without committing to an interpretation of it here.

    Attached by hook rather than by editing the model so a checkpoint trained
    before this existed still works unchanged.
    """

    def __init__(self, model):
        self.captured: list = []
        target = getattr(model, "pre_output_gate_norm", None)
        if target is None:
            raise AttributeError(
                "checkpoint has no pre_output_gate_norm layer; the embedding hook "
                "targets pytorch-forecasting's TFT and this model is a different shape"
            )
        self._handle = target.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        tensor = output[0] if isinstance(output, tuple) else output
        # (batch, decoder_steps, hidden) -> (batch, hidden)
        self.captured.append(tensor.detach().float().mean(dim=1).cpu())

    def stack(self):
        import torch
        return torch.cat(self.captured, dim=0).numpy() if self.captured else None

    def close(self):
        self._handle.remove()


def _resolve_prediction(result):
    """Read (output, x, index) from predict() across pytorch-forecasting shapes.

    PF 1.x returns a namedtuple-like Prediction; older/other call shapes return
    a plain tuple. Accessing by attribute with a positional fallback keeps this
    working either way rather than depending on the exact version installed.
    """
    output = getattr(result, "output", None)
    index = getattr(result, "index", None)
    features = getattr(result, "x", None)
    if output is None or index is None or features is None:
        if not isinstance(result, (tuple, list)) or len(result) < 3:
            raise TypeError(f"cannot read output/x/index from predict() result: {type(result)}")
        output, features, index = result[0], result[1], result[2]
    return output, features, index


def _to_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def build_feature_rows(quantiles_array: np.ndarray, reference: np.ndarray, index: pd.DataFrame,
                       quantile_levels: list[float], horizons: list[int], neutral_band: float,
                       symbol_by_company: dict[str, str], regime_by_key: dict[tuple, str],
                       session_open_minute: int = SESSION_OPEN_MINUTE,
                       direction_tie_tolerance: float = 1e-6) -> pd.DataFrame:
    """Assemble the long-format feature table.

    ``quantiles_array`` is (samples, horizon_steps, n_quantiles) in price units.
    ``index`` is predict()'s index frame: one row per sample, carrying the group
    ids and the time_idx of the FIRST forecast step.
    """
    samples, steps, n_quantiles = quantiles_array.shape
    if len(index) != samples:
        raise ValueError(f"index has {len(index)} rows but {samples} predictions")
    if n_quantiles != len(quantile_levels):
        raise ValueError(f"{n_quantiles} quantiles predicted, {len(quantile_levels)} configured")

    # Quantile crossing is possible -- nothing in the pinball loss forbids the
    # 0.75 head from printing below the 0.5 head on a given sample. Sorting is
    # the standard remedy and is required for the CDF interpolation to mean
    # anything; without it probability_at_or_below could run backwards.
    crossings = int((np.diff(quantiles_array, axis=-1) < 0).sum())
    quantiles_array = np.sort(quantiles_array, axis=-1)

    levels = np.asarray(quantile_levels, dtype="float64")
    names = [f"q{int(round(level * 100)):02d}" for level in quantile_levels]
    company = index["company_id"].astype(str).to_numpy()
    series = index["series_id"].astype(str).to_numpy() if "series_id" in index.columns else None
    start_time_idx = index["time_idx"].to_numpy()

    frames = []
    for horizon in horizons:
        if not 1 <= horizon <= steps:
            raise ValueError(f"horizon {horizon} outside the checkpoint's {steps}-step forecast")
        step = horizon - 1
        values = quantiles_array[:, step, :]
        probabilities = direction_probabilities(values, levels, reference, neutral_band)
        median = values[:, int(np.argmin(np.abs(levels - 0.5)))]
        low = values[:, int(np.argmin(np.abs(levels - 0.1)))]
        high = values[:, int(np.argmin(np.abs(levels - 0.9)))]

        block = pd.DataFrame({
            "company_id": company,
            "symbol": [symbol_by_company.get(name, name) for name in company],
            "horizon_minutes": horizon,
            "reference_close": reference,
            "forecast_close_median": median,
            # Expected move, which is what a consumer actually compares across
            # companies -- an absolute rupee delta is not comparable between a
            # Rs.20 stock and a Rs.20000 one.
            "expected_return": median / reference - 1.0,
            "interval_80_width": (high - low) / reference,
            # Explicit VOLATILITY FORECAST, not just an interval width. The
            # 10th-90th span of a normal covers 2 * 1.2816 sigma, so dividing by
            # that recovers an implied per-horizon sigma of RETURNS. Stated as a
            # normal approximation on purpose: the model's predictive
            # distribution is only known at five points, so this is a summary of
            # its own uncertainty, not a realised-volatility measurement.
            "forecast_volatility": (high - low) / (2 * 1.2816) / reference,
            "probability_bear": probabilities["bear"],
            "probability_neutral": probabilities["neutral"],
            "probability_bull": probabilities["bull"],
        })
        for position, name in enumerate(names):
            block[name] = values[:, position]
        stacked = np.vstack([probabilities["bear"], probabilities["neutral"], probabilities["bull"]])
        label = np.array(["bear", "neutral", "bull"])[stacked.argmax(axis=0)]
        # A symmetric forecast puts equal mass either side, and argmax then
        # picks a side on floating-point noise -- which shows up downstream as
        # a direction that flips between adjacent horizons while the forecast
        # itself is unchanged. That is manufactured signal. When the two sides
        # are indistinguishable there is genuinely no directional edge, so the
        # honest label is neutral even if neutral is not the largest bucket.
        undecided = np.abs(probabilities["bull"] - probabilities["bear"]) <= direction_tie_tolerance
        block["direction"] = np.where(undecided, "neutral", label)
        block["direction_confidence"] = np.where(undecided, probabilities["neutral"],
                                                 stacked.max(axis=0))

        # The regime the model EXPECTS over this horizon, derived from its own
        # forecast distribution -- not the regime observed at the origin. Both
        # are emitted so a consumer can compare them; see below.
        block["forecast_regime"] = forecast_regime(
            block["expected_return"].to_numpy(), block["interval_80_width"].to_numpy())

        if series is not None:
            session_date = pd.to_datetime(pd.Series(series).str.split("::").str[-1], errors="coerce")
            # time_idx IS minutes since the session open (see prepare_minute_frame),
            # so the wall-clock timestamp is reconstructable without re-reading
            # the source parquet.
            origin_minute = session_open_minute + start_time_idx - 1
            block["forecast_origin"] = session_date + pd.to_timedelta(origin_minute, unit="m")
            block["target_time"] = block["forecast_origin"] + pd.to_timedelta(horizon, unit="m")
            block["regime_at_origin"] = [
                regime_by_key.get((str(sid), int(idx) - 1), "unknown")
                for sid, idx in zip(series, start_time_idx)
            ]
            # A predicted TRANSITION is precisely a disagreement between what
            # the market is doing now and what the model expects next. It cannot
            # be read off a single forecast (a transition is defined relative to
            # a past, and a forecast has none), so it is derived here where both
            # sides are in hand. "unknown" origins are excluded rather than
            # counted as a change.
            known_origin = block["regime_at_origin"] != "unknown"
            block["regime_change_expected"] = (
                known_origin & (block["regime_at_origin"] != block["forecast_regime"]))
        frames.append(block)

    result = pd.concat(frames, ignore_index=True)
    result.attrs["quantile_crossings_repaired"] = crossings
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Per-stock Parquet directory")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", default="artifacts/features/branch_b_features.parquet")
    parser.add_argument("--encoder-minutes", type=int, default=240)
    parser.add_argument("--horizon-minutes", type=int, default=60)
    parser.add_argument("--horizons", default="15,30,45,60",
                        help="Forecast steps (minutes ahead) to report")
    parser.add_argument("--neutral-band", type=float, default=0.001,
                        help="Move smaller than +/- this fraction counts as neutral (default 10 bps)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-rows", type=int, default=2_000_000)
    parser.add_argument("--symbols", default=None,
                        help="Comma-separated tickers. NOTE: market_proxy_return/sector_return are "
                             "cross-sectional, so restricting the universe here changes those "
                             "features relative to training -- prefer the full universe.")
    parser.add_argument("--macro-vix-csv", default=None)
    parser.add_argument("--events-dir", default=None)
    parser.add_argument("--rbi-calendar-csv", default=None)
    args = parser.parse_args()

    horizons = [int(value) for value in args.horizons.split(",") if value.strip()]
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = DataConfig(
        Path(args.data), args.encoder_minutes, args.horizon_minutes,
        max_rows_per_materialization=args.max_rows,
        macro_vix_csv=Path(args.macro_vix_csv) if args.macro_vix_csv else None,
        events_dir=Path(args.events_dir) if args.events_dir else None,
        rbi_calendar_csv=Path(args.rbi_calendar_csv) if args.rbi_calendar_csv else None,
    )
    if config.rbi_calendar_csv is not None:
        set_active_rbi_dates(load_rbi_dates(config.rbi_calendar_csv))

    reader = ParquetMinuteReader(config.parquet_path)
    reader.validate(args.as_of, symbols=symbols)
    model = TemporalFusionTransformer.load_from_checkpoint(args.checkpoint)
    encoders = select_categorical_encoders(model, reader, symbols=symbols)

    frame = reader.read_period(args.start, args.end, config.max_rows_per_materialization, symbols=symbols)
    dataset = build_tft_dataset(frame, config, encoders)
    loader = dataset.to_dataloader(train=False, batch_size=args.batch_size, num_workers=args.num_workers)

    # mode="quantiles" is explicit on purpose: mode="prediction" collapses the
    # quantile dimension to a single point forecast, which would leave nothing
    # to derive a probability from.
    result = model.predict(loader, mode="quantiles", return_x=True, return_index=True)
    output, features, index = _resolve_prediction(result)
    quantiles_array = _to_numpy(output)
    if quantiles_array.ndim != 3:
        raise ValueError(
            f"expected (samples, horizon, quantiles) from mode='quantiles', got shape "
            f"{quantiles_array.shape} -- this checkpoint may not use a quantile loss"
        )
    quantile_levels = list(getattr(model.loss, "quantiles", None) or ModelConfig().quantiles)
    # The last observed close is the anchor every probability is measured against.
    reference = _to_numpy(features["encoder_target"])[:, -1]

    prepared = prepare_minute_frame(frame, config)
    symbol_by_company = (prepared.drop_duplicates("company_id")
                         .set_index("company_id")["symbol"].astype(str).to_dict())
    # market_regime, NOT price_regime: regime_at_origin is compared directly
    # against forecast_regime to derive regime_change_expected, and comparing
    # the 3-state vocabulary against the 8-state one would mark every single
    # row as a change.
    regime_by_key = {(str(sid), int(idx)): str(regime) for sid, idx, regime
                     in zip(prepared["series_id"], prepared["time_idx"], prepared["market_regime"])}

    rows = build_feature_rows(
        quantiles_array, reference, pd.DataFrame(index), quantile_levels, horizons,
        args.neutral_band, symbol_by_company, regime_by_key,
        session_open_minute=config.session_open_minute,
    )
    rows.to_parquet(output_path, index=False)

    summary = {
        "output": str(output_path),
        "checkpoint": str(args.checkpoint),
        "rows": int(len(rows)),
        "companies": int(rows["company_id"].nunique()),
        "forecast_origins": int(len(index)),
        "horizons_minutes": horizons,
        "quantiles": quantile_levels,
        "neutral_band": args.neutral_band,
        "quantile_crossings_repaired": int(rows.attrs.get("quantile_crossings_repaired", 0)),
        "direction_mix": {key: int(value) for key, value in rows["direction"].value_counts().items()},
        "forecast_regime_mix": {key: int(value)
                                for key, value in rows["forecast_regime"].value_counts().items()},
        "regime_change_expected": int(rows["regime_change_expected"].sum())
                                  if "regime_change_expected" in rows.columns else 0,
        "mean_interval_80_width": float(rows["interval_80_width"].mean()),
    }
    Path(str(output_path) + ".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
