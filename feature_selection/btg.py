"""
Binary Tree Growth (BTG) feature selection (Section 2.3).

A nature-inspired metaheuristic: each "tree" is a binary mask over the
feature set (1 = selected, 0 = discarded). The population of trees is
grown, evaluated, pruned and regenerated iteratively until a stopping
criterion is met, converging on a feature subset that balances
classification performance against feature reduction.

This is a complete implementation of the growth -> evaluation -> pruning
-> replacement/regeneration -> termination cycle described in the
manuscript, with a fitness function that balances classification
accuracy against a feature-reduction ratio.

IMPORTANT (Section 2.7.1 nested cross-validation): to avoid feature-
selection information leakage, `BinaryTreeGrowth.fit` must be called
using only the current outer-CV training fold's data -- never on the
full dataset before cross-validation, and never including the
independent test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier


@dataclass
class BTGResult:
    mask: np.ndarray          # (n_features,) boolean array of selected features
    fitness: float
    n_selected: int
    history: list             # best fitness per generation, for diagnostics


class BinaryTreeGrowth:
    def __init__(
        self,
        n_select: int,
        population_size: int = 30,
        max_generations: int = 100,
        mutation_rate: float = 0.05,
        fitness_alpha: float = 0.9,
        patience: int = 15,
        surrogate_cv_folds: int = 3,
        random_state: int = 42,
    ):
        """
        n_select: target number of features for this descriptor block
                  (e.g. 21 for FastText, 112 for ESM-2, 33 for TAC per
                  Section 2.3's reported optimal counts).
        fitness_alpha: weight on classification accuracy vs. feature
                  reduction ratio in the fitness function:
                      fitness = alpha * cv_accuracy + (1 - alpha) * reduction_ratio
                  AUTHORS TO CONFIRM the exact alpha used to obtain the
                  manuscript's reported feature counts.
        """
        self.n_select = n_select
        self.population_size = population_size
        self.max_generations = max_generations
        self.mutation_rate = mutation_rate
        self.fitness_alpha = fitness_alpha
        self.patience = patience
        self.surrogate_cv_folds = surrogate_cv_folds
        self.rng = np.random.RandomState(random_state)

    # ---------------- initialization ----------------
    def _initialize_population(self, n_features: int) -> np.ndarray:
        """Random population of binary trees, each with roughly
        `n_select` bits set to 1."""
        population = np.zeros((self.population_size, n_features), dtype=bool)
        for i in range(self.population_size):
            idx = self.rng.choice(n_features, size=min(self.n_select, n_features), replace=False)
            population[i, idx] = True
        return population

    # ---------------- fitness / evaluation ----------------
    def _fitness(self, mask: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        n_selected = mask.sum()
        if n_selected == 0:
            return 0.0
        X_sub = X[:, mask]
        skf = StratifiedKFold(n_splits=self.surrogate_cv_folds, shuffle=True,
                               random_state=self.rng.randint(0, 1_000_000))
        accuracies = []
        for train_idx, val_idx in skf.split(X_sub, y):
            clf = KNeighborsClassifier(n_neighbors=5)
            clf.fit(X_sub[train_idx], y[train_idx])
            accuracies.append(clf.score(X_sub[val_idx], y[val_idx]))
        cv_accuracy = float(np.mean(accuracies))
        reduction_ratio = 1.0 - (n_selected / X.shape[1])
        return self.fitness_alpha * cv_accuracy + (1 - self.fitness_alpha) * reduction_ratio

    # ---------------- growth ----------------
    def _grow(self, mask: np.ndarray, n_features: int) -> np.ndarray:
        """Growth phase: expand a tree by flipping a small number of bits
        (adding/removing branches), exploring nearby regions of the
        search space."""
        child = mask.copy()
        n_flips = max(1, int(self.mutation_rate * n_features))
        flip_idx = self.rng.choice(n_features, size=n_flips, replace=False)
        child[flip_idx] = ~child[flip_idx]
        return child

    # ---------------- pruning ----------------
    def _prune(self, population: np.ndarray, fitnesses: np.ndarray, keep_fraction: float = 0.5):
        """Pruning phase: discard the lowest-fitness branches/individuals."""
        n_keep = max(2, int(len(population) * keep_fraction))
        order = np.argsort(fitnesses)[::-1]
        keep_idx = order[:n_keep]
        return population[keep_idx], fitnesses[keep_idx]

    # ---------------- replacement / regeneration ----------------
    def _regenerate(self, survivors: np.ndarray, n_features: int) -> np.ndarray:
        """Replacement/regeneration phase: the best surviving trees
        generate new offshoots (growth), and a small number of fresh
        random trees are injected to maintain population diversity and
        avoid premature convergence."""
        n_offspring = self.population_size - len(survivors)
        n_random = max(1, n_offspring // 5)
        n_grown = n_offspring - n_random

        offspring = []
        for _ in range(n_grown):
            parent = survivors[self.rng.randint(0, len(survivors))]
            offspring.append(self._grow(parent, n_features))
        for _ in range(n_random):
            idx = self.rng.choice(n_features, size=min(self.n_select, n_features), replace=False)
            fresh = np.zeros(n_features, dtype=bool)
            fresh[idx] = True
            offspring.append(fresh)

        return np.concatenate([survivors, np.array(offspring)], axis=0)

    # ---------------- main loop ----------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> BTGResult:
        n_features = X.shape[1]
        population = self._initialize_population(n_features)
        history = []
        best_mask: Optional[np.ndarray] = None
        best_fitness = -np.inf
        stale_generations = 0

        for generation in range(self.max_generations):
            fitnesses = np.array([self._fitness(ind, X, y) for ind in population])

            gen_best_idx = int(np.argmax(fitnesses))
            if fitnesses[gen_best_idx] > best_fitness:
                best_fitness = float(fitnesses[gen_best_idx])
                best_mask = population[gen_best_idx].copy()
                stale_generations = 0
            else:
                stale_generations += 1
            history.append(best_fitness)

            if stale_generations >= self.patience:
                break  # termination: fitness plateau

            survivors, survivor_fitness = self._prune(population, fitnesses)
            population = self._regenerate(survivors, n_features)

        assert best_mask is not None
        return BTGResult(
            mask=best_mask,
            fitness=best_fitness,
            n_selected=int(best_mask.sum()),
            history=history,
        )
