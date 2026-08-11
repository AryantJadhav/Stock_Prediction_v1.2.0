"""Gather every trained model's report into one table.

WHY THIS EXISTS

The whole reason to run a grid is the comparison ACROSS symbols and timeframes:
does directional lift improve with liquidity, does it improve at slower frames,
is any cell good enough to scale. None of those questions can be answered by
looking at one report, and a grid produces thousands of them.

Until now there was no way to ask. Worse, there was nothing TO ask -- every
company wrote its report to the same filename, so all but the last were
overwritten as they were produced. That is fixed in phase1_training; this module
is the other half, and reads the per-company reports back.

It also counts the two failure modes that a headline number hides:

  * SKIPPED     -- refused before training, too little data to constrain a model
  * DEGENERATE  -- trained, but lost to the trivial baseline or never used a class

Both look like ordinary completed work in a log. Neither is a result.

Usage:
    python -m app.collect_results --experiment full
    python -m app.collect_results --experiment full --output results.csv
    python -m app.collect_results --experiment full --timeframe 15m
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from .artifacts import artifacts_root, describe_obstruction, readable_directory, writable_output
from .env_config import apply_env_file

FIELDS = [
    "symbol", "timeframe", "status", "degenerate", "train_windows", "test_samples",
    "macro_f1", "trivial_macro_f1", "lift_over_trivial",
    "balanced_accuracy", "test_accuracy",
    "bearish_precision", "bearish_recall", "bearish_predicted",
    "bullish_precision", "bullish_recall", "bullish_predicted",
    "neutral_recall", "reasons",
]


def read_reports(models_dir: Path) -> list[dict]:
    """One row per model, from `<SYMBOL>_<frame>-report.json`.

    Skipped models have no report -- the trainer returns before evaluating -- so
    the progress files are read as well. Leaving them out would make a run look
    smaller than it was and quietly hide exactly the symbols this exercise is
    trying to identify.
    """
    rows: list[dict] = []
    seen: set[str] = set()

    for path in sorted(models_dir.glob("*-report.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        model = report.get("model") or path.name.removesuffix("-report.json")
        seen.add(model)
        rows.append(flatten(report, model))

    for path in sorted(models_dir.glob("*.progress.json")):
        model = path.name.removesuffix(".progress.json")
        if model in seen:
            continue
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        symbol, _, timeframe = model.rpartition("_")
        rows.append({
            "symbol": symbol or model,
            "timeframe": timeframe,
            "status": state.get("status", "unknown"),
            "degenerate": "",
            "train_windows": state.get("train_windows", ""),
            "reasons": state.get("reason", ""),
        })

    return rows


def flatten(report: dict, model: str) -> dict:
    """Report JSON -> one flat CSV row.

    Directional precision is pulled out to top-level columns because it is the
    number that decides whether a model is tradeable. Macro F1 is the training
    objective, not the trading one: a model can improve its macro F1 by getting
    better at NEUTRAL, which is worth nothing. "When it says BULLISH, how often
    is it right" is worth everything, and it should not be buried three levels
    into a nested object.
    """
    per_class = report.get("per_class", {})
    symbol, _, timeframe = model.rpartition("_")
    macro = float(report.get("macro_f1", 0.0))
    trivial = float(report.get("trivial_macro_f1", 0.0))

    def field(name: str, key: str):
        return per_class.get(name, {}).get(key, "")

    return {
        "symbol": report.get("symbol") or symbol or model,
        "timeframe": report.get("timeframe") or timeframe,
        "status": "degenerate" if report.get("degenerate") else "trained",
        "degenerate": "yes" if report.get("degenerate") else "no",
        "train_windows": report.get("train_windows", ""),
        "test_samples": report.get("test_samples", ""),
        "macro_f1": macro,
        "trivial_macro_f1": trivial,
        # The ratio, not the difference. Macro F1 has no fixed scale and the
        # trivial baseline moves with the class balance, so an absolute gap of
        # 0.08 means something quite different at a 77% neutral share than at
        # 60%. The ratio is comparable across cells; the raw number is not.
        "lift_over_trivial": round(macro / trivial, 3) if trivial else "",
        "balanced_accuracy": report.get("balanced_accuracy", ""),
        "test_accuracy": round(float(report.get("test_accuracy", 0.0)), 4),
        "bearish_precision": field("BEARISH", "precision"),
        "bearish_recall": field("BEARISH", "recall"),
        "bearish_predicted": field("BEARISH", "predicted"),
        "bullish_precision": field("BULLISH", "precision"),
        "bullish_recall": field("BULLISH", "recall"),
        "bullish_predicted": field("BULLISH", "predicted"),
        "neutral_recall": field("NEUTRAL", "recall"),
        "reasons": "; ".join(report.get("degenerate_reasons", [])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="full")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="Defaults to artifacts/<experiment>/models")
    parser.add_argument("--output", type=Path, default=None,
                        help="Defaults to artifacts/<experiment>/results.csv")
    parser.add_argument("--timeframe", default="", help="Report on one timeframe only")
    args = parser.parse_args()

    # Before artifacts_root(), which consults ARTIFACTS_DIR. Without it a native
    # run looks in ./artifacts while the models sit under the folder .env names.
    apply_env_file()

    root = artifacts_root() / args.experiment
    models_dir = args.models_dir or (root / "models")

    # `exists()` is the wrong test on Windows. A WSL symlink in the path exists,
    # reports itself as a zero-length file, and then yields nothing when globbed
    # -- so the old check passed and the run reported "no reports found", which
    # points at the training run rather than at the path.
    if not readable_directory(models_dir):
        print(f"cannot read models:\n\n{describe_obstruction(models_dir)}",
              file=sys.stderr)
        return 1

    rows = read_reports(models_dir)
    if args.timeframe:
        rows = [row for row in rows if row.get("timeframe") == args.timeframe]
    if not rows:
        print(f"no reports found under {models_dir}")
        return 1

    rows.sort(key=lambda row: (row.get("timeframe", ""), str(row.get("symbol", ""))))
    # Resolved only once there is something to write. Reading the reports is the
    # useful half of this module and works even when the destination does not --
    # so a bad output path should not stop the summary from being printed.
    try:
        output = writable_output("results.csv", args.output,
                                 subdirectory=args.experiment)
    except NotADirectoryError as error:
        print(f"\nread {len(rows)} models, but cannot write the CSV:\n\n{error}",
              file=sys.stderr)
        summarise(rows)
        return 2
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {output}  ({len(rows)} models)")
    summarise(rows)
    return 0


def summarise(rows: list[dict]) -> None:
    """Per-timeframe roll-up, counting what failed as well as what scored.

    Averaging macro F1 over all models would flatter the run badly: the
    degenerate ones score near zero and the skipped ones do not score at all, so
    a mean taken over whatever happens to be present says more about how many
    hopeless symbols were attempted than about how well the model works. Usable
    models are averaged; the rest are counted separately and in plain sight.
    """
    frames = sorted({row.get("timeframe", "") for row in rows})
    print(f"\n  {'frame':<8}{'usable':>8}{'degen':>7}{'skipped':>9}"
          f"{'med macro F1':>14}{'med lift':>10}{'med bull prec':>15}")
    for frame in frames:
        subset = [row for row in rows if row.get("timeframe") == frame]
        usable = [row for row in subset if row.get("status") == "trained"]
        degenerate = sum(1 for row in subset if row.get("status") == "degenerate")
        skipped = sum(1 for row in subset
                      if str(row.get("status", "")).startswith("skipped"))

        def median_of(key: str) -> str:
            values = [float(row[key]) for row in usable
                      if str(row.get(key, "")) not in ("", "None")]
            return f"{statistics.median(values):.3f}" if values else "-"

        print(f"  {frame:<8}{len(usable):>8}{degenerate:>7}{skipped:>9}"
              f"{median_of('macro_f1'):>14}{median_of('lift_over_trivial'):>10}"
              f"{median_of('bullish_precision'):>15}")

    print("\n  med lift = macro F1 divided by the always-majority baseline. "
          "1.0 means no learning.")
    print("  med bull prec = precision on BULLISH calls. Compare it against that "
          "class's share\n  of the data: equal means the model adds nothing.")


if __name__ == "__main__":
    raise SystemExit(main())
