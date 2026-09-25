"""Automated Test Suite for Main Assembler Package."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from assembler.config import AssemblerConfig, GeneticAlgorithmConfig
import tempfile
from pathlib import Path

from assembler.schemas import validate_branch_b_schema, validate_branch_d_schema
from assembler.loaders import load_branch_a_predictions
from assembler.aligner import align_branches, attach_branch_d
from assembler.pipeline import AssemblerPipeline
from assembler.ga_selection import GeneticFeatureSelector


class TestAssembler(unittest.TestCase):

    def setUp(self):
        # Create synthetic Branch B dataframe
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        symbols = ["RELIANCE", "TCS"]
        rows = []
        for d in dates:
            for s in symbols:
                rows.append({
                    "company_id": s,
                    "prediction_timestamp": d,
                    "model_version": "518-relative-v1",
                    "horizon": "h10",
                    "relative_return_q10": -0.02,
                    "relative_return_q25": -0.01,
                    "relative_return_q50": 0.01,
                    "relative_return_q75": 0.02,
                    "relative_return_q90": 0.03,
                    "uncertainty_iqr": 0.05,
                    "cross_sectional_rank": 1,
                    "cross_sectional_percentile": 0.95,
                    "sector": "IT",
                    "liquidity_tercile": "high",
                    "market_regime": "weak_bull",
                    "model_checksum": "checksum123",
                    "dataset_checksum": "datachecksum123",
                    "inference_timestamp": "2026-08-19T00:00:00",
                    "feature_version": "v1.2.0"
                })
        self.df_b = pd.DataFrame(rows)

    def test_schema_validation(self):
        res = validate_branch_b_schema(self.df_b)
        self.assertTrue(res["is_valid"])

    def test_branch_a_loading_and_alignment(self):
        df_a = load_branch_a_predictions(self.df_b)
        self.assertIn("a_prob_up", df_a.columns)
        aligned = align_branches(self.df_b, df_a)
        self.assertEqual(len(aligned), len(self.df_b))

    def test_ga_selector(self):
        config = GeneticAlgorithmConfig(population_size=10, generations=5)
        selector = GeneticFeatureSelector(config)
        X = pd.DataFrame({"f1": np.random.randn(50), "f2": np.random.randn(50)})
        y = np.random.randint(0, 2, size=50)
        selected = selector.fit(X, y, ["f1", "f2"])
        self.assertTrue(len(selected) > 0)

    def _branch_d(self, percentile):
        # D covers RELIANCE only, on every date
        dates = sorted(self.df_b["prediction_timestamp"].unique())
        return pd.DataFrame({"company_id": "RELIANCE", "prediction_timestamp": dates,
                             "model_version": "branch_d_v2_relational-1d", "d_score": 0.6,
                             "d_percentile": percentile, "model_checksum": "c",
                             "inference_timestamp": "2026-09-25T00:00:00"})

    def test_branch_d_schema_validation(self):
        self.assertTrue(validate_branch_d_schema(self._branch_d(0.1))["is_valid"])
        bad = self._branch_d(1.5)
        self.assertFalse(validate_branch_d_schema(bad)["is_valid"])
        dup = pd.concat([self._branch_d(0.1)] * 2)
        self.assertFalse(validate_branch_d_schema(dup)["is_valid"])

    def test_branch_d_left_join_keeps_every_row(self):
        aligned = align_branches(self.df_b, load_branch_a_predictions(self.df_b))
        out = attach_branch_d(aligned, self._branch_d(0.1))
        self.assertEqual(len(out), len(aligned))
        rel = out[out["company_id"] == "RELIANCE"]
        tcs = out[out["company_id"] == "TCS"]
        self.assertTrue((rel["d_available"] == 1).all() and (rel["d_percentile"] == 0.1).all())
        self.assertTrue((tcs["d_available"] == 0).all() and (tcs["d_percentile"] == 0.5).all())

    def test_pipeline_blends_branch_d_only_where_it_exists(self):
        config = AssemblerConfig(train_end_date="2024-01-05", test_start_date="2024-01-06",
                                 ga=GeneticAlgorithmConfig(population_size=6, generations=2))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.df_b.to_parquet(tmp / "b.parquet", index=False)
            self._branch_d(0.1).to_parquet(tmp / "d.parquet", index=False)
            without = AssemblerPipeline(config).run_pipeline(tmp / "b.parquet", tmp / "out0")
            with_d = AssemblerPipeline(config).run_pipeline(tmp / "b.parquet", tmp / "out1", tmp / "d.parquet")
        self.assertTrue((without["assembler_decision"] == "BUY").all())       # B percentile 0.95
        rel = with_d[with_d["company_id"] == "RELIANCE"]
        tcs = with_d[with_d["company_id"] == "TCS"]
        self.assertTrue(np.allclose(rel["composite_percentile"], (0.95 + 0.1) / 2))
        self.assertTrue((rel["assembler_decision"] == "HOLD").all())
        self.assertTrue((tcs["assembler_decision"] == "BUY").all(), "a stock without D changed")


if __name__ == "__main__":
    unittest.main()
