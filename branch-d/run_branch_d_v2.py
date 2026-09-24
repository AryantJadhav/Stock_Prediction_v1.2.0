"""Run Branch D v2's pre-registered experiment, then train deployable models.

    python run_branch_d_v2.py                          # every timeframe in configs/v2.yaml
    python run_branch_d_v2.py --timeframes 1d 1h       # a subset; finished folds are reused
    python run_branch_d_v2.py --skip-final
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d import pipeline_v2  # noqa: E402
from branch_d.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "v2.yaml"))
    ap.add_argument("--timeframes", nargs="*")
    ap.add_argument("--skip-final", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    s = pipeline_v2.settings_from_yaml(args.config)
    ctx = pipeline_v2.prepare(cfg, s)
    artifacts = ROOT / "artifacts" / "v2" / cfg.experiment_name
    models = ROOT / "models" / "v2" / cfg.experiment_name
    for tf in args.timeframes or s.timeframes:
        summary = pipeline_v2.run_timeframe(ctx, tf, cfg, s, artifacts, models)
        if not args.skip_final:
            pipeline_v2.train_final(ctx, tf, cfg, s, ROOT / "models" / "v2" / "current" / tf,
                                    summary["gate"]["verdict"])
            pipeline_v2.log(f"{tf}: deployable model saved")


if __name__ == "__main__":
    main()
