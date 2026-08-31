"""Main Assembler Configuration Dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GeneticAlgorithmConfig:
    """Genetic Algorithm feature selection hyperparameters."""

    population_size: int = 50
    generations: int = 25
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament_size: int = 3
    random_seed: int = 42


@dataclass(frozen=True)
class AssemblerConfig:
    """Master Main Assembler Pipeline Configuration."""

    data_dir: Path = field(default_factory=lambda: Path("data"))
    branch_b_dir: Path = field(default_factory=lambda: Path("branch-b/production/predictions"))
    output_dir: Path = field(default_factory=lambda: Path("production/assembler"))
    target_horizon: str = "h10"
    train_end_date: str = "2024-06-30"
    val_end_date: str = "2025-05-18"
    test_start_date: str = "2025-05-19"
    test_end_date: str = "2026-08-04"
    ga: GeneticAlgorithmConfig = field(default_factory=GeneticAlgorithmConfig)
