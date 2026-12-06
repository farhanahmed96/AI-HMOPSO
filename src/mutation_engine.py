"""
Hybrid Mutation Engine
Three complementary mutation strategies selected by RL Controller.
Strategy 0: Gaussian perturbation   — fine local search
Strategy 1: Archive-guided crossover — exploit known good solutions
Strategy 2: Dimensional perturbation — restore diversity
"""

import numpy as np


class MutationEngine:
    """
    Applies one of three mutation strategies to swarm particles.
    The RL controller selects which strategy to use each iteration.
    """

    def __init__(self,
                 n_var: int,
                 lb: np.ndarray,
                 ub: np.ndarray,
                 sigma_init: float = 0.1,
                 crossover_prob: float = 0.7,
                 dim_prob: float = 0.3):

        self.n_var         = n_var
        self.lb            = lb
        self.ub            = ub
        self.sigma_init    = sigma_init
        self.crossover_prob= crossover_prob
        self.dim_prob      = dim_prob

        self._usage_counts = [0, 0, 0]

    # ── Strategy Selection ────────────────────────────────────────────────────

    def mutate(self,
               positions: np.ndarray,
               strategy: int,
               archive_X: np.ndarray,
               iteration: int,
               max_iter: int,
               intensity: float = 1.0) -> np.ndarray:
        """
        Apply selected mutation strategy to all particles.

        Parameters
        ----------
        positions  : (pop_size, n_var) current particle positions
        strategy   : 0=Gaussian, 1=Archive-guided, 2=Dimensional
        archive_X  : archive decision variables for crossover
        iteration  : current iteration number
        max_iter   : max iterations
        intensity  : mutation strength multiplier from RL controller

        Returns
        -------
        mutated positions : (pop_size, n_var)
        """
        self._usage_counts[strategy % 3] += 1

        if strategy == 0:
            return self._gaussian(positions, iteration, max_iter, intensity)
        elif strategy == 1:
            return self._archive_crossover(positions, archive_X, intensity)
        else:
            return self._dimensional(positions, intensity)

    # ── Strategy 0: Gaussian Perturbation ────────────────────────────────────

    def _gaussian(self,
                  positions: np.ndarray,
                  iteration: int,
                  max_iter: int,
                  intensity: float) -> np.ndarray:
        """
        Add Gaussian noise scaled by remaining iterations.
        Noise reduces as algorithm progresses (annealing).
        """
        progress = iteration / max(max_iter, 1)
        sigma    = self.sigma_init * (1.0 - 0.8 * progress) * intensity

        noise     = np.random.normal(0, sigma, positions.shape)
        scale     = (self.ub - self.lb)
        mutated   = positions + noise * scale

        return np.clip(mutated, self.lb, self.ub)

    # ── Strategy 1: Archive-Guided Crossover ─────────────────────────────────

    def _archive_crossover(self,
                           positions: np.ndarray,
                           archive_X: np.ndarray,
                           intensity: float) -> np.ndarray:
        """
        Blend each particle with a random archive solution.
        alpha controls how strongly the particle moves toward archive.
        """
        if archive_X is None or len(archive_X) == 0:
            return self._gaussian(positions, 50, 100, intensity)

        mutated   = positions.copy()
        pop_size  = len(positions)
        alpha     = np.random.uniform(0.1, 0.5 * intensity, (pop_size, 1))

        # Random archive solution for each particle
        arch_idx  = np.random.randint(0, len(archive_X), pop_size)
        arch_sols = archive_X[arch_idx]

        # Only apply to particles selected by crossover probability
        mask      = np.random.random(pop_size) < self.crossover_prob
        mutated[mask] = (
            (1 - alpha[mask]) * positions[mask] + alpha[mask] * arch_sols[mask]
        )

        return np.clip(mutated, self.lb, self.ub)

    # ── Strategy 2: Dimensional Perturbation ─────────────────────────────────

    def _dimensional(self,
                     positions: np.ndarray,
                     intensity: float) -> np.ndarray:
        """
        Randomly perturb a subset of dimensions per particle.
        Restores diversity when swarm begins clustering.
        """
        mutated   = positions.copy()
        pop_size  = len(positions)

        # Each particle mutates dim_prob fraction of its dimensions
        n_dims_to_mutate = max(1, int(self.n_var * self.dim_prob * intensity))

        for i in range(pop_size):
            dims = np.random.choice(self.n_var, n_dims_to_mutate, replace=False)
            mutated[i, dims] = np.random.uniform(
                self.lb[dims], self.ub[dims]
            )

        return mutated

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def strategy_stats(self) -> dict:
        total = sum(self._usage_counts) + 1e-8
        return {
            'gaussian'    : self._usage_counts[0] / total,
            'crossover'   : self._usage_counts[1] / total,
            'dimensional' : self._usage_counts[2] / total
        }

    # ── RL Strategy Selector (called by AI-HMOPSO) ───────────────────────────

    @staticmethod
    def decide_strategy(diversity: float,
                        stagnating: bool,
                        progress: float) -> int:
        """
        Rule-based fallback strategy selection when RL not yet trained.
        RL controller overrides this once trained.
        """
        if stagnating:
            return 1           # archive crossover to escape
        if diversity < 0.2:
            return 2           # dimensional perturbation for diversity
        if progress > 0.7:
            return 0           # gaussian fine-tuning near end
        return np.random.choice([0, 1, 2])
