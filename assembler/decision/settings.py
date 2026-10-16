"""Every number that decides the decision layer's result. Frozen with its gate."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "assembler" / "artifacts"
MODELS = REPO / "assembler" / "models"

B_SCORED = REPO / "branch-b" / "artifacts_walkforward"
C_PRED = REPO / "branch-c" / "artifacts" / "gate_run" / "gate_evaluation" / "test_predictions.parquet"
D_SCORES = REPO / "branch-d" / "artifacts" / "v2" / "branch_d_v2_relational" / "1d" / "test_scores.parquet"
E_SCORES = REPO / "branch-e" / "artifacts" / "gate_run" / "scores.parquet"
CORPUS = REPO / "branch-b" / "data" / "full_daily_corpus.parquet"


@dataclass(frozen=True)
class ShortTerm:
    """Short-term horizon: 1-2 weeks."""
    horizon: int = 10                     # trading days; 5-day reported alongside
    horizons_reported: tuple[int, ...] = (5, 10)
    embargo: int = 10                     # trading days between a training label's end and test
    # walk-forward folds over Branch B's out-of-sample windows: (train_end, test_start, test_end)
    folds: tuple[tuple[str, str, str], ...] = (
        ("2024-12-31", "2025-05-01", "2025-12-31"),
        ("2025-12-31", "2026-01-01", "2026-05-31"),
    )
    # XGBoost
    n_estimators: int = 400
    max_depth: int = 4
    learning_rate: float = 0.03
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 50.0
    seeds: tuple[int, ...] = (42, 43, 44)
    # overnight Genetic Algorithm (in the backtest it re-runs every `ga_every` sessions)
    ga_every: int = 20
    ga_window: int = 250                  # sessions of history the GA may look at
    ga_val: int = 40                      # the most recent of those, held out for fitness
    ga_population: int = 20
    ga_generations: int = 10
    ga_crossover: float = 0.8
    ga_mutation: float = 0.05
    ga_tournament: int = 3
    ga_penalty: float = 0.002             # fitness cost per selected indicator
    # trading (backtest)
    cost_round_trip: float = 0.0030       # 0.30 % per buy+sell (delivery: STT both sides + charges)
    max_positions: int = 20
    min_confidence: float = 0.55


@dataclass(frozen=True)
class Fuzzy:
    """Fuzzy Logic position sizing. Inputs: confidence, risk-reward, news risk; per period."""
    risk_per_trade: float = 0.01          # never lose more than 1 % of the fund on one trade
    max_fraction: float = 0.10            # never put more than 10 % of the fund in one stock
    stop_atr: dict = field(default_factory=lambda: {"intraday": 1.0, "short": 2.0, "long": 3.0})
    target_atr: dict = field(default_factory=lambda: {"intraday": 1.5, "short": 3.0, "long": 6.0})


SHORT = ShortTerm()
FUZZY = Fuzzy()
