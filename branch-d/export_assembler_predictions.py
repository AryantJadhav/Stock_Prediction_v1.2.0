"""Branch D's daily score in the shape the assembler reads (see assembler/schemas.py).

Only out-of-sample scores are written: each date is scored by the fold model that never
trained on it (export_test_scores.py), so the file covers Branch D's six test periods,
2023-01-02 -> 2026-01-28. `d_percentile` is the within-date percentile of the `full`
model's probability, as in the helper gate (BRANCH_D_HELPER_PREREGISTERED_GATE.md).

    python export_assembler_predictions.py
Writes production/predictions/branch_d_predictions.parquet (gitignored).
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from branch_d.config import BRANCH_ROOT

EXPERIMENT = "branch_d_v2_relational"
SCORES = BRANCH_ROOT / "artifacts" / "v2" / EXPERIMENT / "1d" / "test_scores.parquet"
FOLD_MODELS = BRANCH_ROOT / "models" / "v2" / EXPERIMENT / "1d"
OUT = BRANCH_ROOT / "production" / "predictions" / "branch_d_predictions.parquet"


def fold_checksum(fold_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(fold_dir.glob("full_seed*.pt")):
        h.update(p.read_bytes())
    return h.hexdigest()


def build(scores: Path = SCORES, fold_models: Path = FOLD_MODELS) -> pd.DataFrame:
    s = pd.read_parquet(scores, columns=["day", "company_id", "fold", "full"])
    sums = {f: fold_checksum(fold_models / f) for f in s["fold"].unique()}
    out = pd.DataFrame({
        "company_id": s["company_id"].astype(str),
        "prediction_timestamp": pd.to_datetime(s["day"]).dt.normalize(),
        "model_version": f"{EXPERIMENT}-1d",
        "d_score": s["full"].astype(float),
        "d_percentile": s.groupby("day")["full"].rank(pct=True).astype(float),
        "source": "walk_forward_oos",
        "fold": s["fold"],
        "model_checksum": s["fold"].map(sums),
        "inference_timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return out.sort_values(["prediction_timestamp", "company_id"], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    df = build()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df):,} rows, {df.prediction_timestamp.nunique()} dates, "
          f"{df.company_id.nunique()} companies -> {a.out}")
