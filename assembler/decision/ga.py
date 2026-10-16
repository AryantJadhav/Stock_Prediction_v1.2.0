"""Overnight Genetic Algorithm: which technical indicators to use for the next session.

Each chromosome switches technical indicators on or off; branch outputs are always in.
Fitness = how well a small XGBoost trained on the older part of the recent window ranks
stocks on the newest part (mean per-date rank correlation with the forward return), minus
a small cost per indicator. Tournament selection, uniform crossover, bit-flip mutation, and
the best chromosome is always carried over (elitism).

Only data whose outcome was already known at decision time is used: the caller passes
rows whose forward window ended before the session being decided.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from assembler.decision.metrics import daily_ic
from assembler.decision.settings import SHORT, ShortTerm
from assembler.decision.xgb_layer import XGBoostDecisionLayer


class OvernightGA:
    def __init__(self, base: list[str], indicators: list[str], s: ShortTerm = SHORT, seed: int = 0):
        self.base, self.indicators, self.s = list(base), list(indicators), s
        self.rng = np.random.default_rng(seed)
        self.cache: dict[tuple, float] = {}

    def _fitness(self, mask: np.ndarray, fit_df, fit_y, val_df, target: str) -> float:
        key = tuple(mask.tolist())
        if key in self.cache:
            return self.cache[key]
        feats = self.base + [f for f, on in zip(self.indicators, mask) if on]
        model = XGBoostDecisionLayer(feats, self.s, n_estimators=120, max_depth=3, seeds=(0,)).fit(fit_df, fit_y)
        ic = daily_ic(model.predict(val_df), val_df[target].to_numpy(), val_df["date"].to_numpy())
        score = float(np.nanmean(ic)) - self.s.ga_penalty * int(mask.sum())
        self.cache[key] = score
        return score

    def run(self, hist: pd.DataFrame, target: str, label: str = "y") -> dict:
        dates = np.sort(hist["date"].unique())[-self.s.ga_window:]
        val_dates = dates[-self.s.ga_val:]
        # the fit part must also end before the validation labels start (embargo)
        fit_dates = dates[:max(0, len(dates) - self.s.ga_val - self.s.embargo)]
        fit_df = hist[hist["date"].isin(fit_dates)]
        val_df = hist[hist["date"].isin(val_dates)]
        n = len(self.indicators)
        pop = (self.rng.random((self.s.ga_population, n)) < 0.5).astype(np.int8)
        pop[0] = 1                                         # one chromosome starts with everything
        best_mask, best_fit, history = pop[0].copy(), -np.inf, []
        for _ in range(self.s.ga_generations):
            fits = np.array([self._fitness(m, fit_df, fit_df[label].to_numpy(), val_df, target) for m in pop])
            i = int(np.argmax(fits))
            if fits[i] > best_fit:
                best_fit, best_mask = float(fits[i]), pop[i].copy()
            history.append(float(fits.max()))
            children = [best_mask.copy()]                   # elitism
            while len(children) < len(pop):
                a, b = (pop[self._tournament(fits)] for _ in range(2))
                child = np.where(self.rng.random(n) < 0.5, a, b) if self.rng.random() < self.s.ga_crossover else a.copy()
                flip = self.rng.random(n) < self.s.ga_mutation
                children.append(np.where(flip, 1 - child, child).astype(np.int8))
            pop = np.array(children)
        chosen = [f for f, on in zip(self.indicators, best_mask) if on]
        return {"indicators": chosen, "fitness": best_fit, "history": history,
                "fit_dates": [str(pd.Timestamp(fit_dates[0]).date()), str(pd.Timestamp(fit_dates[-1]).date())] if len(fit_dates) else None,
                "val_dates": [str(pd.Timestamp(val_dates[0]).date()), str(pd.Timestamp(val_dates[-1]).date())]}

    def _tournament(self, fits: np.ndarray) -> int:
        pick = self.rng.choice(len(fits), size=self.s.ga_tournament, replace=False)
        return int(pick[np.argmax(fits[pick])])
