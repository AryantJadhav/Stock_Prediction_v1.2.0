"""Score recent NSE announcements with Branch E's deployed Combo Loss heads (no labels needed).

    python score_live.py --since 2026-07-01
Writes artifacts/live/scores.parquet: news_id, symbol, published, category, headline, risk
(mean of the 3 Combo Loss seeds = probability the news precedes a 5 %+ move vs the market).
Nothing is refitted: FinBERT is the public model, the scaler and heads are models/current/.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from branch_e.announcements import drop_routine, load_announcements, session_bucket
from branch_e.finbert import features_for
from branch_e.heads import Head, predict
from branch_e.pipeline import SESSIONS
from branch_e.settings import ARTIFACTS, MODELS, SETTINGS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--since", default="2026-07-01")
    a = ap.parse_args()
    s = SETTINGS
    ann = drop_routine(load_announcements(), s)
    ann = ann[ann["published"] >= pd.Timestamp(a.since)].reset_index(drop=True)
    ann["session"] = session_bucket(ann["published"], s)
    ann["text"] = (ann["category"] + ". " + ann["headline"]).str.slice(0, 1000)
    probs, cls = features_for(ann["text"], s)
    sc = np.load(MODELS / "current" / "scaler.npz")
    sess = np.stack([(ann["session"] == k).to_numpy() for k in SESSIONS], 1).astype(np.float32)
    x = np.hstack([(cls.astype(np.float32) - sc["mean"]) / sc["std"], probs.astype(np.float32), sess]).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = []
    for seed in s.seeds:
        head = Head(x.shape[1], s.hidden, s.dropout).to(device)
        head.load_state_dict(torch.load(MODELS / "current" / f"combo_seed{seed}.pt", map_location=device))
        scores.append(predict(head, x, device))
    ann["risk"] = np.mean(scores, axis=0)
    out = ARTIFACTS / "live"
    out.mkdir(parents=True, exist_ok=True)
    ann[["news_id", "symbol", "company", "published", "category", "headline", "risk"]].to_parquet(out / "scores.parquet", index=False)
    thr = json.loads((MODELS / "current" / "model_meta.json").read_text())["thresholds"]["combo"]
    print(f"scored {len(ann):,} announcements {ann['published'].min()} -> {ann['published'].max()}; "
          f"{(ann['risk'] > thr).sum():,} above the deployed alert threshold ({thr:.3f})")


if __name__ == "__main__":
    main()
