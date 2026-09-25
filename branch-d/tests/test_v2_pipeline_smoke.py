"""Branch D v2 end to end on synthetic daily + hourly bars, before any real data is trained on."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from branch_d import pipeline_v2
from branch_d.config import BranchDConfig, DataConfig, GraphConfig, ModelConfig, SplitConfig, TrainConfig
from branch_d.data.relations import RELATIONS


def _write_bars(corpus: pd.DataFrame, root, rng):
    for tf in ("1d", "1h"):
        (root / tf).mkdir(parents=True)
    for cid, g in corpus.groupby("company_id"):
        g = g.sort_values("date")
        pd.DataFrame({"timestamp": g["date"], "open": g["close"], "high": g["close"], "low": g["close"],
                      "close": g["close"], "volume": rng.integers(1_000, 5_000, len(g)),
                      "company_id": cid}).to_parquet(root / "1d" / f"{cid}.parquet")
        rows = []
        for d, c in zip(g["date"], g["close"]):
            path = c * np.exp(np.cumsum(rng.normal(0, 0.003, 4)))
            for k in range(4):
                rows.append((d + pd.Timedelta(hours=9 + k), path[k]))
        h = pd.DataFrame(rows, columns=["timestamp", "close"])
        h["open"] = h["high"] = h["low"] = h["close"]
        h["volume"] = rng.integers(100, 500, len(h))
        h["company_id"] = cid
        h.to_parquet(root / "1h" / f"{cid}.parquet")


def test_v2_pipeline_runs_end_to_end_and_resumes(synthetic_files, tmp_path):
    corpus_path, macro_dir, dates = synthetic_files
    corpus = pd.read_parquet(corpus_path)
    rng = np.random.default_rng(0)
    bars_dir = tmp_path / "bars"
    _write_bars(corpus, bars_dir, rng)
    ids = sorted(corpus.company_id.unique())
    pd.DataFrame({"company_id": ids, "fiscal_period_end": "2020-03-31", "available_from": "2020-04-01",
                  "shares": [1e9 if c == "co00" else 1e7 for c in ids]}).to_csv(tmp_path / "shares.csv", index=False)
    pd.DataFrame({"symbol": ["SYM02", "SYM05", "SYM08", "SYM00", "SYM01"],
                  "index_id": [22, 22, 22, 1, 1],
                  "index_name": ["NIFTY IT", "NIFTY IT", "NIFTY IT", "NIFTY 50", "NIFTY 50"]}
                 ).to_csv(tmp_path / "membership.csv", index=False)

    cfg = BranchDConfig(
        experiment_name="smoke_v2",
        data=DataConfig(stock_corpus=corpus_path, macro_dir=macro_dir,
                        macro_files={"macro:CRUDEOIL": "CRUDE.csv", "macro:GOLD": "GOLD.csv"},
                        start=str(dates[0].date()), end=str(dates[-1].date())),
        graph=GraphConfig(min_overlap=60, correlation_threshold=0.3),
        splits=SplitConfig(test_blocks=[(str(dates[450].date()), str(dates[549].date())),
                                        (str(dates[550].date()), str(dates[-1].date()))],
                           val_months=3, embargo_days=5),
        model=ModelConfig(lag=5),
        training=TrainConfig(seeds=(1, 2), max_epochs=2, patience=1, batch_dates=16, device="cpu"),
    )
    s = pipeline_v2.V2Settings(timeframes=("1d", "1h"), max_bars_per_epoch=200, min_stocks=5,
                               bars_dir=bars_dir, shares_csv=tmp_path / "shares.csv",
                               membership_csv=tmp_path / "membership.csv")
    ctx = pipeline_v2.prepare(cfg, s)
    art, mdl = tmp_path / "art", tmp_path / "mdl"

    for tf in ("1d", "1h"):
        summary = pipeline_v2.run_timeframe(ctx, tf, cfg, s, art, mdl)
        assert summary["gate"]["verdict"] in ("PASS", "FAIL")
        assert set(summary["pooled_xs_auc"]) == {"full", "no_graph", "reversal"}
        for fold in summary["folds"]:
            assert set(fold["occlusion_xs_auc_drop"]) == set(RELATIONS) | {"macro_inputs"}
            assert fold["relations_edges"]["heavyweight"] > 0, "co00 should be a heavyweight"
            assert fold["variants"]["full"]["xs_auc"] is not None
            assert set(fold["variants"]["full"]["seeds"][0]["gates"]) == set(RELATIONS)
        assert (mdl / tf / "fold1" / "full_seed1.pt").exists()

    before = json.loads((art / "1d" / "fold1.json").read_text())
    again = pipeline_v2.run_timeframe(ctx, "1d", cfg, s, art, mdl)
    assert again["folds"][0] == before, "a finished fold was recomputed instead of reused"

    meta = pipeline_v2.train_final(ctx, "1h", cfg, s, tmp_path / "current" / "1h", "FAIL")
    assert meta["gate_verdict"] == "FAIL" and meta["features"] == 2 * 5 + 1
    raw = (tmp_path / "current" / "1h" / "CHECKSUMS.sha256").read_bytes()
    assert b"scales.npz" in raw and b"relation_heavyweight.npz" in raw and b"\r" not in raw
