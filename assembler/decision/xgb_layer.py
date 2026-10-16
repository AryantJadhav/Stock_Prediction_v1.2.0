"""XGBoost decision layer: branch outputs + chosen indicators -> composite confidence S.

S is the probability that the stock beats the market over the horizon. Three seeds are
averaged. Runs on the GPU when there is one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from assembler.decision.settings import SHORT, ShortTerm


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


DEVICE = _device()


class XGBoostDecisionLayer:
    def __init__(self, features: list[str], s: ShortTerm = SHORT, n_estimators: int | None = None,
                 max_depth: int | None = None, seeds: tuple[int, ...] | None = None):
        self.features = list(features)
        self.s = s
        self.n_estimators = n_estimators or s.n_estimators
        self.max_depth = max_depth or s.max_depth
        self.seeds = seeds or s.seeds
        self.models: list[xgb.XGBClassifier] = []

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "XGBoostDecisionLayer":
        x = df[self.features].to_numpy(np.float32)
        self.models = []
        for seed in self.seeds:
            m = xgb.XGBClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                  learning_rate=self.s.learning_rate, subsample=self.s.subsample,
                                  colsample_bytree=self.s.colsample_bytree,
                                  min_child_weight=self.s.min_child_weight, tree_method="hist",
                                  device=DEVICE, random_state=seed, eval_metric="logloss")
            m.fit(x, y)
            self.models.append(m)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.features].to_numpy(np.float32)
        return np.mean([m.predict_proba(x)[:, 1] for m in self.models], axis=0)

    def importance(self) -> dict[str, float]:
        """Share of total gain per feature, averaged over seeds."""
        out = {f: 0.0 for f in self.features}
        for m in self.models:
            score = m.get_booster().get_score(importance_type="gain")
            for i, f in enumerate(self.features):
                out[f] += score.get(f"f{i}", 0.0) / len(self.models)
        total = sum(out.values()) or 1.0
        return {f: v / total for f, v in sorted(out.items(), key=lambda kv: -kv[1])}
