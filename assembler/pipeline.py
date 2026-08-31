"""Main Assembler End-to-End Pipeline Runner."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import AssemblerConfig
from .loaders import load_branch_b_predictions, load_branch_a_predictions
from .aligner import align_branches
from .ga_selection import GeneticFeatureSelector


class AssemblerPipeline:
    """Master Main Assembler Pipeline executing multi-branch signal alignment and selection."""

    def __init__(self, config: AssemblerConfig):
        self.config = config
        self.ga_selector = GeneticFeatureSelector(config.ga)

    def run_pipeline(self, branch_b_parquet: Path, output_dir: Path) -> pd.DataFrame:
        """Execute signal alignment, feature selection, and output generation."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load Branch Outputs
        df_b = load_branch_b_predictions(branch_b_parquet)
        df_a = load_branch_a_predictions(df_b)

        # 2. Align Branches
        aligned = align_branches(df_b, df_a)
        aligned["target"] = (aligned["relative_return_q50"] > 0.0).astype(int)

        # 3. Temporal Split
        dates = aligned["prediction_timestamp"]
        train_mask = dates <= pd.Timestamp(self.config.train_end_date)
        test_mask = dates >= pd.Timestamp(self.config.test_start_date)

        df_train = aligned[train_mask].copy()
        df_test = aligned[test_mask].copy()

        feature_candidates = [
            "cross_sectional_percentile", "relative_return_q50", "relative_return_q10",
            "relative_return_q90", "uncertainty_iqr", "a_prob_up", "a_prob_down", "a_prob_no_trade"
        ]

        # 4. GA Feature Selection (STRICTLY ON TRAIN SPLIT)
        selected_features = self.ga_selector.fit(
            df_train[feature_candidates],
            df_train["target"].values,
            feature_candidates
        )
        self.ga_selector.save_selection(selected_features, output_dir / "selected_features.json")

        # 5. Simple Direct Decision Assignment
        df_test["assembler_decision"] = np.where(df_test["cross_sectional_percentile"] > 0.80, "BUY", np.where(df_test["cross_sectional_percentile"] < 0.20, "SELL", "HOLD"))
        df_test["assembler_version"] = "v1.0.0"
        df_test["model_version_b"] = df_test["model_version"]
        df_test["model_checksum_b"] = df_test["model_checksum"]

        # Output final Parquet predictions
        output_parquet = output_dir / "assembler_predictions.parquet"
        df_test.to_parquet(output_parquet, index=False)

        # Output Summary Metrics JSON
        metrics = {
            "test_rows": len(df_test),
            "selected_features": selected_features,
            "buy_signals": int((df_test["assembler_decision"] == "BUY").sum()),
            "sell_signals": int((df_test["assembler_decision"] == "SELL").sum()),
            "hold_signals": int((df_test["assembler_decision"] == "HOLD").sum()),
        }
        with open(output_dir / "assembler_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        return df_test
