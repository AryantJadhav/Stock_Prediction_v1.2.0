"""Main Assembler End-to-End Pipeline Runner."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import AssemblerConfig
from .loaders import load_branch_b_predictions, load_branch_a_predictions, load_branch_d_predictions
from .aligner import align_branches, attach_branch_d
from .ga_selection import GeneticFeatureSelector


class AssemblerPipeline:
    """Master Main Assembler Pipeline executing multi-branch signal alignment and selection."""

    def __init__(self, config: AssemblerConfig):
        self.config = config
        self.ga_selector = GeneticFeatureSelector(config.ga)

    def run_pipeline(self, branch_b_parquet: Path, output_dir: Path,
                     branch_d_parquet: Path | None = None) -> pd.DataFrame:
        """Execute signal alignment, feature selection, and output generation.

        `branch_d_parquet` is optional. Without it every decision is exactly as before.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load Branch Outputs
        df_b = load_branch_b_predictions(branch_b_parquet)
        # Branch B lists stocks it cannot serve with status != "OK" and empty forecasts
        # (see validate_branch_b_schema); they cannot be assembled.
        if "status" in df_b.columns:
            df_b = df_b[df_b["status"] == "OK"].reset_index(drop=True)
        df_a = load_branch_a_predictions(df_b)

        # 2. Align Branches
        aligned = align_branches(df_b, df_a)
        use_d = branch_d_parquet is not None
        if use_d:
            aligned = attach_branch_d(aligned, load_branch_d_predictions(branch_d_parquet))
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
        if use_d:
            feature_candidates += ["d_percentile"]

        # 4. GA Feature Selection (STRICTLY ON TRAIN SPLIT)
        selected_features = self.ga_selector.fit(
            df_train[feature_candidates],
            df_train["target"].values,
            feature_candidates
        )
        self.ga_selector.save_selection(selected_features, output_dir / "selected_features.json")

        # 5. Simple Direct Decision Assignment
        # With Branch D: the 50/50 blend of B's and D's within-date percentiles that passed
        # Branch D's helper gate (branch-d/BRANCH_D_HELPER_RESULT.md). Rows D does not
        # cover keep Branch B's percentile.
        if use_d:
            df_test["composite_percentile"] = np.where(
                df_test["d_available"] == 1,
                (df_test["cross_sectional_percentile"] + df_test["d_percentile"]) / 2.0,
                df_test["cross_sectional_percentile"])
        else:
            df_test["composite_percentile"] = df_test["cross_sectional_percentile"]
        pct = df_test["composite_percentile"]
        df_test["assembler_decision"] = np.where(pct > 0.80, "BUY", np.where(pct < 0.20, "SELL", "HOLD"))
        df_test["assembler_version"] = "v1.0.0"
        df_test["model_version_b"] = df_test["model_version"]
        df_test["model_checksum_b"] = df_test["model_checksum"]

        # Output final Parquet predictions
        output_parquet = output_dir / "assembler_predictions.parquet"
        df_test.to_parquet(output_parquet, index=False)

        # Output Summary Metrics JSON
        metrics = {
            "test_rows": len(df_test),
            "branch_d_used": use_d,
            "branch_d_rows_covered": int(df_test["d_available"].sum()) if use_d else 0,
            "selected_features": selected_features,
            "buy_signals": int((df_test["assembler_decision"] == "BUY").sum()),
            "sell_signals": int((df_test["assembler_decision"] == "SELL").sum()),
            "hold_signals": int((df_test["assembler_decision"] == "HOLD").sum()),
        }
        with open(output_dir / "assembler_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        return df_test
