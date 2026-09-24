"""End to end on synthetic data, so the plumbing is proven before the real gate run."""
from __future__ import annotations

import json

from branch_d import pipeline
from branch_d.config import BranchDConfig, DataConfig, GraphConfig, ModelConfig, SplitConfig, TrainConfig


def test_pipeline_runs_end_to_end(synthetic_files, tmp_path):
    corpus_path, macro_dir, dates = synthetic_files
    cfg = BranchDConfig(
        experiment_name="smoke",
        data=DataConfig(stock_corpus=corpus_path, macro_dir=macro_dir,
                        macro_files={"macro:CRUDEOIL": "CRUDE.csv", "macro:GOLD": "GOLD.csv"},
                        start=str(dates[0].date()), end=str(dates[-1].date())),
        graph=GraphConfig(min_overlap=60),
        splits=SplitConfig(test_blocks=[(str(dates[400].date()), str(dates[499].date())),
                                        (str(dates[500].date()), str(dates[-1].date()))],
                           val_months=3, embargo_days=5),
        model=ModelConfig(lag=5),
        training=TrainConfig(seeds=(1, 2), max_epochs=2, patience=1, device="cpu"),
    )
    art, mdl = tmp_path / "artifacts", tmp_path / "models"
    res = pipeline.run(cfg, art, mdl)

    assert res["gate"]["verdict"] in ("PASS", "FAIL")
    assert len(res["folds"]) == 2
    for fold in res["folds"]:
        ns = {v: fold["variants"][v]["test"]["n"] for v in cfg.variants}
        assert len(set(ns.values())) == 1 and next(iter(ns.values())) > 0
        full = fold["variants"]["full"]["graph"]
        assert full["nodes"] == fold["stocks"] + 2
    # late listers (last 3 companies) are not nodes in a fold whose training ended before they listed
    assert res["folds"][0]["stocks"] == 27
    assert set(res["explain"]["macro"]) == {"macro:CRUDEOIL", "macro:GOLD"}
    assert (art / "test_predictions.parquet").exists()
    json.loads((art / "results.json").read_text())
    assert (mdl / "fold1" / "full_seed1.pt").exists()

    meta = pipeline.train_final(cfg, tmp_path / "current", res["gate"]["verdict"])
    assert meta["gate_verdict"] == res["gate"]["verdict"]
    raw = (tmp_path / "current" / "CHECKSUMS.sha256").read_bytes()
    assert b"full_seed1.pt" in raw and b"model_meta.json" in raw
    assert b"\r" not in raw, "CRLF line endings break `sha256sum -c`"
