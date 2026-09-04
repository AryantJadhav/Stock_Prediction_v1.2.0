"""Is the multi-horizon model's IC real, or an artifact of pooling?

The training run reported rank_ic 0.3288, t 28.6, and 95.6% positive days --
roughly 20x Branch B and beyond anything credible in equity forecasting. That is
a reason to audit the measurement, not to celebrate.

The suspicion is specific. `rank_ic` in the legacy evaluator is POOLED: one
Spearman correlation over every (stock, timestamp) at once. Pooling mixes two
different things -- whether the model ranks stocks correctly WITHIN a moment,
and whether it tracks the market's level ACROSS time. A model that only follows
market drift scores well pooled while having no stock-selection ability.

There is a second, sharper concern created by intraday anchoring. For the 1d
horizon, the target is (next_day_close - anchor_price) / anchor_price. All four
anchors in a session share the same next_day_close but differ in anchor_price,
which the model can SEE. So a large part of the target varies mechanically with
an input feature, independent of any forecasting skill.

This script computes, per horizon:
  * pooled IC          -- what the training log reported
  * per-date cross-sectional IC, mean and t -- the honest measure
  * per-date IC computed within a single anchor time, which removes the
    intraday-anchor effect entirely

If the pooled number is an artifact, it collapses when measured per date.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from branch_c.config import load_config
from branch_c.cli import prepare_lazy_multi_timeframe_datasets
from branch_c.models.tlstm import MultiTimeframeTLSTM
from branch_c.training.dataset import collate_multi_timeframe

MIN_STOCKS = 20


def per_date_ic(frame: pd.DataFrame, group_cols) -> pd.Series:
    out = {}
    for key, g in frame.groupby(group_cols):
        if len(g) < MIN_STOCKS:
            continue
        if g["pred"].std() <= 1e-12 or g["actual"].std() <= 1e-12:
            continue
        ic, _ = stats.spearmanr(g["pred"], g["actual"])
        if not np.isnan(ic):
            out[key] = float(ic)
    return pd.Series(out, dtype="float64")


def summarise(series: pd.Series) -> str:
    if len(series) < 3:
        return f"not computed ({len(series)} groups)"
    mean, std, n = series.mean(), series.std(ddof=1), len(series)
    t = mean / (std / math.sqrt(n)) if std > 1e-12 else float("nan")
    return (f"mean {mean:+.5f}   t {t:+7.2f}   "
            f"pos {100*(series>0).mean():5.1f}%   n={n}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="artifacts/multihorizon/tlstm_prod_v1/model.ckpt")
    ap.add_argument("--config", default="configs/tlstm.yaml")
    ap.add_argument("--feature-cache", default="cache/features")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("artifacts/multihorizon/verification"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    horizons = [h[0] for h in cfg.training.horizons]
    _, _, test_ds = prepare_lazy_multi_timeframe_datasets(
        cfg, feature_cache=args.feature_cache)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    cfg.model.output_dim = int(state["head.return_head.weight"].shape[0])
    model = MultiTimeframeTLSTM(cfg.model).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"checkpoint epoch {ckpt.get('epoch')}, {cfg.model.output_dim} horizons", flush=True)

    loader = DataLoader(test_ds, batch_size=cfg.training.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_multi_timeframe)
    P, A, M, stamps, ids = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            xs = {k: v.to(device) for k, v in batch.items()
                  if k.startswith("x_") or k == "assessment_features"}
            out = model(xs)
            P.append(out["return_pred"].float().cpu().numpy())
            A.append(batch["target"].numpy())
            M.append(batch["target_mask"].numpy())
            stamps.extend(batch["timestamp"])
            ids.extend(batch["stock_id"])
    P, A, M = np.concatenate(P), np.concatenate(A), np.concatenate(M)
    ts = pd.to_datetime(pd.Series(stamps))
    print(f"test rows: {len(P):,}   dates: {ts.dt.normalize().nunique()}\n", flush=True)

    bar = "=" * 78
    print(bar)
    print("  POOLED IC is what the training log reported. PER-DATE is the honest measure.")
    print(bar)
    rows = []
    for h, label in enumerate(horizons):
        keep = M[:, h] > 0
        if keep.sum() < 100:
            print(f"\n  {label:<4} too few usable samples ({int(keep.sum())})")
            continue
        df = pd.DataFrame({
            "company_id": np.asarray(ids)[keep],
            "ts": ts[keep].values,
            "pred": P[keep, h],
            "actual": A[keep, h],
        })
        df["date"] = pd.to_datetime(df["ts"]).dt.normalize()
        df["anchor"] = pd.to_datetime(df["ts"]).dt.strftime("%H:%M")

        pooled, _ = stats.spearmanr(df["pred"], df["actual"])
        by_ts = per_date_ic(df, "ts")            # one moment = one cross-section
        by_date = per_date_ic(df, "date")        # all anchors in a day pooled

        print(f"\n  {label}")
        print(f"    pooled (all rows at once) : {pooled:+.5f}   <- inflated if artifact")
        print(f"    per TIMESTAMP cross-sec   : {summarise(by_ts)}")
        print(f"    per DATE cross-sec        : {summarise(by_date)}")
        rows.append({"horizon": label, "pooled_ic": float(pooled),
                     "per_timestamp_mean_ic": float(by_ts.mean()) if len(by_ts) else None,
                     "per_timestamp_n": int(len(by_ts)),
                     "per_date_mean_ic": float(by_date.mean()) if len(by_date) else None,
                     "per_date_n": int(len(by_date))})

    pd.DataFrame(rows).to_csv(args.out / "ic_comparison.csv", index=False)
    print("\n" + bar)
    print(f"  written -> {args.out / 'ic_comparison.csv'}")
    print(bar)


if __name__ == "__main__":
    main()
