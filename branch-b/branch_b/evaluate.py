"""Median accuracy, interval calibration, naive baseline, and TFT interpretation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pytorch_forecasting import TemporalFusionTransformer

from .calendars import load_rbi_dates, set_active_rbi_dates
from .config import DataConfig, ModelConfig
from .data import ParquetMinuteReader, build_tft_dataset, make_categorical_encoders


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def select_categorical_encoders(model: TemporalFusionTransformer, reader: "ParquetMinuteReader", symbols: list[str] | None = None) -> dict:
    """Return the categorical encoders the model was trained with.

    Prefers ``model.dataset_parameters["categorical_encoders"]`` so that
    label→index mappings are identical to training.  Falls back to a fresh
    ``make_categorical_encoders(reader.categorical_manifest())`` scan only when
    the checkpoint stores no encoders, and emits a ``UserWarning`` in that case.
    """
    import warnings
    encoders = (model.dataset_parameters or {}).get("categorical_encoders", None)
    if encoders is not None:
        return encoders
    warnings.warn(
        "Checkpoint has no stored categorical_encoders; falling back to a fresh "
        "categorical_manifest() scan.  Label\u2192index mappings may differ from training.",
        UserWarning,
        stacklevel=2,
    )
    return make_categorical_encoders(reader.categorical_manifest(symbols=symbols))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True); parser.add_argument("--as-of", required=True)
    parser.add_argument("--start", required=True); parser.add_argument("--end", required=True)
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--output-dir", default="artifacts/evaluation")
    parser.add_argument("--encoder-minutes", type=int, default=240); parser.add_argument("--horizon-minutes", type=int, default=60)
    parser.add_argument("--max-rows", type=int, default=2_000_000); parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--symbols", default=None,
                         help="Comma-separated tickers to restrict evaluation to. Should match whatever "
                              "subset the checkpoint was trained on -- evaluating on symbols the model "
                              "never saw isn't a meaningful accuracy check.")
    parser.add_argument("--macro-vix-csv", default=None,
                         help="Path to the same VIX csv used to train this checkpoint. Omitting it when "
                              "the model was trained with one silently swaps real VIX values for neutral "
                              "defaults, and the metrics below won't reflect real performance.")
    parser.add_argument("--events-dir", default=None,
                         help="Directory of {SYMBOL}_gdelt_events_daily.csv files -- same rationale as "
                              "--macro-vix-csv: keep it consistent with the training run being evaluated.")
    parser.add_argument("--rbi-calendar-csv", default=None,
                         help="Admin-maintained CSV of RBI MPC decision dates. Pass the same file used for "
                              "the training run being evaluated -- a different policy calendar changes the "
                              "days_to_next_rbi_policy feature and makes these metrics incomparable.")
    args = parser.parse_args()
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    config = DataConfig(Path(args.data), args.encoder_minutes, args.horizon_minutes, max_rows_per_materialization=args.max_rows,
                         macro_vix_csv=Path(args.macro_vix_csv) if args.macro_vix_csv else None,
                         events_dir=Path(args.events_dir) if args.events_dir else None,
                         rbi_calendar_csv=Path(args.rbi_calendar_csv) if args.rbi_calendar_csv else None)
    if config.rbi_calendar_csv is not None:
        set_active_rbi_dates(load_rbi_dates(config.rbi_calendar_csv))
    reader = ParquetMinuteReader(config.parquet_path); reader.validate(args.as_of, symbols=symbols)
    # Load the checkpoint first so we can reuse the encoders the model was actually
    # trained with.  If the canonical parquet has grown since training, freshly-fit
    # encoders would silently shift label→index mappings and corrupt predictions.
    model = TemporalFusionTransformer.load_from_checkpoint(args.checkpoint)
    checkpoint_encoders = select_categorical_encoders(model, reader, symbols=symbols)
    dataset = build_tft_dataset(
        reader.read_period(args.start, args.end, config.max_rows_per_materialization, symbols=symbols),
        config, checkpoint_encoders,
    )
    loader = dataset.to_dataloader(train=False, batch_size=args.batch_size, num_workers=4)
    # mode="quantiles", not "prediction". With a QuantileLoss, pytorch-forecasting's
    # to_prediction() collapses the quantile axis (it averages the quantile heads),
    # returning (samples, horizon) -- so the [..., i] indexing below would have been
    # selecting a HORIZON STEP while calling it a quantile. mode="quantiles" keeps
    # the axis these metrics are actually about.
    prediction, x = model.predict(loader, mode="quantiles", return_x=True)
    pred, actual = _array(prediction), _array(x["decoder_target"])
    # Quantile positions are read from the CHECKPOINT's own loss, not assumed.
    # These used to be hardcoded as [0]/[1]/[2], which silently pointed at the
    # wrong quantiles the moment ModelConfig.quantiles changed length -- the
    # metrics would still compute, just against the 0.25 quantile labelled as
    # the median. Reading them back makes an old checkpoint evaluate correctly
    # under a new config, and vice versa.
    quantiles = list(getattr(model.loss, "quantiles", None) or ModelConfig().quantiles)
    if pred.shape[-1] != len(quantiles):
        raise ValueError(
            f"checkpoint predicts {pred.shape[-1]} quantiles but its loss declares "
            f"{len(quantiles)} ({quantiles}); cannot locate the median safely"
        )
    locate = lambda q: min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - q))
    median_index, lower_index, upper_index = locate(0.5), locate(0.1), locate(0.9)
    median = pred[..., median_index]
    lower, upper = pred[..., lower_index], pred[..., upper_index]
    naive = np.repeat(_array(x["encoder_target"])[:, -1, None], actual.shape[1], axis=1)
    coverage = float(np.mean((actual >= lower) & (actual <= upper)))
    metrics = {"tft_mae_median": float(np.mean(np.abs(median - actual))),
               "tft_rmse_median": float(np.sqrt(np.mean((median - actual) ** 2))),
               "interval_80_coverage": coverage, "interval_80_calibration_error": abs(coverage - 0.80),
               "naive_mae": float(np.mean(np.abs(naive - actual))),
               "naive_rmse": float(np.sqrt(np.mean((naive - actual) ** 2))), "samples": int(actual.size)}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Interpretability is saved as an artifact, not merely displayed in a notebook.
    raw, _ = model.predict(loader, mode="raw", return_x=True)
    interpretation = model.interpret_output(raw, reduction="sum")
    for name, figure in model.plot_interpretation(interpretation).items():
        figure.savefig(output / f"interpretation_{name}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    np.savez_compressed(output / "interpretation_arrays.npz", **{key: _array(value) for key, value in interpretation.items() if hasattr(value, "shape")})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
