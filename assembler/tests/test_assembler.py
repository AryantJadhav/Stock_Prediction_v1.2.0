"""Automated Test Suite for Main Assembler Package."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from assembler.config import AssemblerConfig, GeneticAlgorithmConfig
from assembler.schemas import validate_branch_b_schema
from assembler.loaders import load_branch_a_predictions
from assembler.aligner import align_branches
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


if __name__ == "__main__":
    unittest.main()
