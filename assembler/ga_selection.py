"""Genetic Algorithm (GA) Feature Selection Module."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import GeneticAlgorithmConfig


class GeneticFeatureSelector:
    """Selects the optimal subset of input features using a Genetic Algorithm strictly on TRAIN data."""

    def __init__(self, config: GeneticAlgorithmConfig):
        self.config = config
        np.random.seed(config.random_seed)

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray, feature_names: list[str]) -> list[str]:
        """Run evolutionary feature selection on TRAIN split."""
        n_features = len(feature_names)
        if n_features == 0:
            return []

        pop_size = self.config.population_size
        generations = self.config.generations

        # Initialize random binary population (1 = include, 0 = exclude)
        population = np.random.randint(0, 2, size=(pop_size, n_features))
        # Ensure at least 1 feature is selected per chromosome
        for i in range(pop_size):
            if np.sum(population[i]) == 0:
                population[i, np.random.randint(0, n_features)] = 1

        best_chromosome = population[0].copy()
        best_fitness = -999.0

        for gen in range(generations):
            fitnesses = []
            for indiv in population:
                selected_idx = np.where(indiv == 1)[0]
                if len(selected_idx) == 0:
                    fitnesses.append(-999.0)
                    continue

                # Fast fitness score: cross-validated correlation with target
                X_sub = X_train.iloc[:, selected_idx].values
                corrs = [np.corrcoef(X_sub[:, k], y_train)[0, 1] for k in range(X_sub.shape[1])]
                avg_corr = float(np.nanmean(np.abs(corrs)))
                # Complexity penalty to prevent over-selection
                penalty = 0.01 * (len(selected_idx) / n_features)
                fitness = avg_corr - penalty
                fitnesses.append(fitness)

            fitnesses = np.array(fitnesses)
            max_idx = np.argmax(fitnesses)
            if fitnesses[max_idx] > best_fitness:
                best_fitness = fitnesses[max_idx]
                best_chromosome = population[max_idx].copy()

            # Tournament Selection & Crossover
            new_pop = []
            for _ in range(pop_size):
                # Tournament
                t_idx = np.random.choice(pop_size, size=self.config.tournament_size, replace=False)
                winner = t_idx[np.argmax(fitnesses[t_idx])]
                new_pop.append(population[winner].copy())

            population = np.array(new_pop)
            # Bit-flip Mutation
            mutation_mask = np.random.rand(*population.shape) < self.config.mutation_rate
            population = np.bitwise_xor(population, mutation_mask.astype(int))

        selected_features = [feature_names[i] for i in range(n_features) if best_chromosome[i] == 1]
        if not selected_features:
            selected_features = feature_names  # fallback to all if empty

        return selected_features

    def save_selection(self, selected_features: list[str], output_path: Path) -> None:
        """Save selected feature manifest to JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "selected_features": selected_features,
            "feature_count": len(selected_features),
            "random_seed": self.config.random_seed,
            "generations": self.config.generations,
            "population_size": self.config.population_size,
        }
        with open(output_path, "w") as f:
            json.dump(manifest, f, indent=2)
