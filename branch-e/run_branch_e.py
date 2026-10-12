"""Run Branch E's pre-registered experiment: python run_branch_e.py"""
from __future__ import annotations

import json
import sys

from branch_e.pipeline import run

if __name__ == "__main__":
    results = run()
    print(json.dumps({k: {m: round(v, 4) if isinstance(v, float) else v for m, v in d.items()}
                      for k, d in results["test"].items()}, indent=1))
    print(json.dumps(results["gate"], indent=1, default=float))
    sys.exit(0)
