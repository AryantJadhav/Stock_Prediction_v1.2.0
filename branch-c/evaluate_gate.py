"""Score the trained model against the FROZEN pre-registered gate.

The test set is touched exactly once, here, after the checkpoint was chosen on
validation IC. Nothing in this script fits anything.

All t-statistics are overlap-adjusted by sqrt(horizon): predictions are daily
and the horizon is 5 trading days, so consecutive dates share 4/5 of their
return window and the naive t is inflated by ~sqrt(5). The gate fixed this
divisor before any numbers existed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from branch_c.config import load_config
from branch_c.cli import prepare_lazy_multi_timeframe_datasets
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.training.dataset import collate_multi_timeframe
from branch_c.evaluation.cross_sectional_metrics import (
    cross_sectional_ic, cross_sectional_long_short,
    directional_classification_metrics, return_metrics)

HORIZON = 5


def predict(model, ds, device, batch_size, workers):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers, collate_fn=collate_multi_timeframe)
    preds, dirs, tgts, dtgts, stamps, ids = [], [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            xs = {k: v.to(device) for k, v in batch.items()
                  if k.startswith("x_") or k == "assessment_features"}
            out = model(xs)
            preds.append(out["return_pred"].float().cpu().numpy().reshape(-1))
            dirs.append(out["direction_logits"].float().cpu().numpy().argmax(1))
            tgts.append(batch["target"].numpy().reshape(-1))
            dtgts.append(batch["direction_target"].numpy().reshape(-1))
            stamps.extend(batch["timestamp"])
            ids.extend(batch["stock_id"])
    return pd.DataFrame({
        "company_id": ids,
        "timestamp": pd.to_datetime(stamps),
        "pred": np.concatenate(preds),
        "actual": np.concatenate(tgts),
        "dir_pred": np.concatenate(dirs),
        "dir_true": np.concatenate(dtgts),
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--checkpoint", default="artifacts/gate_run/tlstm_prod_v1/model.ckpt")
    ap.add_argument("--feature-cache", default="cache/features")
    ap.add_argument("--out", type=Path, default=Path("artifacts/gate_run/gate_evaluation"))
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    _, _, test_ds = prepare_lazy_multi_timeframe_datasets(
        cfg, feature_cache=args.feature_cache)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTimeframeTLSTM(cfg.model).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    model.load_state_dict(state)
    print("checkpoint epoch : {}".format(ckpt.get("epoch", "unknown")), flush=True)

    df = predict(model, test_ds, device, cfg.training.batch_size, args.num_workers)
    before = len(df)
    df = df[np.isfinite(df["pred"]) & np.isfinite(df["actual"])].copy()
    df.to_parquet(args.out / "test_predictions.parquet", index=False)
    print("test rows        : {:,} ({} dropped non-finite), dates {}".format(
        len(df), before - len(df), df.timestamp.nunique()), flush=True)

    ic = cross_sectional_ic(df.pred, df.actual, df.timestamp, df.company_id)
    ls5 = cross_sectional_long_short(df.pred, df.actual, df.timestamp,
                                     df.company_id, quantile=5)
    ls10 = cross_sectional_long_short(df.pred, df.actual, df.timestamp,
                                      df.company_id, quantile=10)
    dirm = directional_classification_metrics(df.dir_true, df.dir_pred)
    ret = return_metrics(df.pred, df.actual)

    adj = math.sqrt(HORIZON)
    t_raw = ic.get("ic_t_stat")
    t_adj = (t_raw / adj) if t_raw is not None else None

    # P4: sign consistency across the two halves of the test period.
    per_date = pd.DataFrame(ic.get("per_date", []))
    half1 = half2 = None
    if len(per_date) >= 6:
        per_date["date"] = pd.to_datetime(per_date["date"])
        per_date = per_date.sort_values("date")
        mid = len(per_date) // 2
        half1 = float(per_date.ic.iloc[:mid].mean())
        half2 = float(per_date.ic.iloc[mid:].mean())

    mean_ic = ic.get("mean_ic")
    pct_pos = ic.get("pct_positive_ic_dates")

    P1 = mean_ic is not None and mean_ic >= 0.010
    P2 = t_adj is not None and t_adj >= 2.00
    P3 = pct_pos is not None and pct_pos >= 53.0
    P4 = half1 is not None and half1 > 0 and half2 > 0

    verdict = ("PASS" if (P1 and P2 and P3 and P4)
               else "PARTIAL" if (P1 and P4) else "FAIL")

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt.get("epoch"),
        "test_rows": int(len(df)),
        "horizon_days": HORIZON,
        "overlap_divisor": adj,
        "primary": {
            "P1_mean_ic": {"value": mean_ic, "threshold": 0.010, "pass": bool(P1)},
            "P2_ic_t_adj": {"value": t_adj, "raw": t_raw, "threshold": 2.00, "pass": bool(P2)},
            "P3_pct_positive_dates": {"value": pct_pos, "threshold": 53.0, "pass": bool(P3)},
            "P4_sign_consistency": {"first_half": half1, "second_half": half2, "pass": bool(P4)},
        },
        "secondary": {
            "S1_balanced_accuracy": dirm.get("balanced_accuracy"),
            "S2_direction_per_class": dirm.get("per_class"),
            "S3_quintile": ls5,
            "S3_decile": ls10,
            "S5_mean_pred_vs_actual": {
                "mean_pred": ret.get("mean_predicted"),
                "mean_actual": ret.get("mean_actual"),
            },
        },
        "ic_full": {k: v for k, v in ic.items() if k != "per_date"},
        "direction_full": dirm,
        "return_full": ret,
        "verdict": verdict,
    }
    (args.out / "gate_metrics.json").write_text(json.dumps(report, indent=2, default=str))
    if len(per_date):
        per_date.to_csv(args.out / "per_date_ic.csv", index=False)

    bar = "=" * 64
    print("\n" + bar)
    if mean_ic is not None:
        print("  P1 mean IC           {:+.6f}    >= +0.010   {}".format(
            mean_ic, "PASS" if P1 else "FAIL"))
    if t_adj is not None:
        print("  P2 IC t (adjusted)   {:+.4f}      >= +2.00    {}".format(
            t_adj, "PASS" if P2 else "FAIL"))
        print("     raw t {:+.4f} / sqrt({}) = {:+.4f}".format(t_raw, HORIZON, t_adj))
    if pct_pos is not None:
        print("  P3 % positive dates  {:.2f}%       >= 53%      {}".format(
            pct_pos, "PASS" if P3 else "FAIL"))
    if half1 is not None:
        print("  P4 sign consistency  h1={:+.5f} h2={:+.5f}   {}".format(
            half1, half2, "PASS" if P4 else "FAIL"))
    print(bar)
    print("  VERDICT: {}".format(verdict))
    print(bar)
    print("\n  dates used          : {}".format(ic.get("n_dates")))
    print("  mean stocks/date    : {}".format(ic.get("mean_stocks_per_date")))
    print("  S1 balanced accuracy: {}".format(dirm.get("balanced_accuracy")))
    print("  S5 mean pred/actual : {} / {}".format(
        ret.get("mean_predicted"), ret.get("mean_actual")))
    print("\n  written -> {}".format(args.out))


if __name__ == "__main__":
    main()
