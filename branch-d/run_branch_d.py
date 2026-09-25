"""Run Branch D's pre-registered experiment, then train the deployable model.

    python run_branch_d.py                      # gate run + final model
    python run_branch_d.py --skip-final
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from branch_d.config import load_config  # noqa: E402
from branch_d import pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--skip-final", action="store_true")
    ap.add_argument("--no-explain", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results = pipeline.run(cfg, ROOT / "artifacts" / cfg.experiment_name,
                           ROOT / "models" / cfg.experiment_name, explain=not args.no_explain)
    if not args.skip_final:
        pipeline.train_final(cfg, ROOT / "models" / "current", results["gate"]["verdict"])


if __name__ == "__main__":
    main()
