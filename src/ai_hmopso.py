"""
AI-HMOPSO — AI-Based Hybrid Multi-Objective Particle Swarm Optimization
Main algorithm integrating all four components:
  1. RL Controller        — dynamic parameter tuning
  2. Archive Manager      — intelligent non-dominated storage
  3. Mutation Engine      — hybrid adaptive perturbation
  4. Many-Objective Handler — reference vector guided selection
"""

import numpy as np
import time
from typing import Optional

from .rl_controller    import RLController
from .archive_manager  import ArchiveManager
from .mutation_engine  import MutationEngine
from .many_obj_handler import ManyObjectiveHandler


class AIHMOPSO:
    """
    AI-Based Hybrid Multi-Objective Particle Swarm Optimization.

    Parameters
    ----------
    n_var      : number of decision variables
    n_obj      : number of objectives
    lb         : lower bounds (array of length n_var)
    ub         : upper bounds (array of length n_var)
    pop_size   : swarm population size
    max_iter   : maximum number of iterations
    archive_size: maximum archive size
    """

    def __init__(self,
                 n_var: int,
                 n_obj: int,
                 lb: np.ndarray,
                 ub: np.ndarray,
                 pop_size: int = 100,
                 max_iter: int = 500,
                 archive_size: int = 100):

        self.n_var       = n_var
        self.n_obj       = n_obj
        self.lb          = np.array(lb, dtype=float)
        self.ub          = np.array(ub, dtype=float)
        self.pop_size    = pop_size
        self.max_iter    = max_iter
        self.archive_size= archive_size

        # ── Components ────────────────────────────────────────────────────
        self.rl       = RLController()
        self.archive  = ArchiveManager(n_obj=n_obj, max_size=archive_size)
        self.mutation = MutationEngine(n_var, lb, ub)
        self.mo_handler = ManyObjectiveHandler(n_obj=n_obj, pop_size=pop_size)

        # ── Logging ───────────────────────────────────────────────────────
        self.history = {
            'igd': [], 'hv': [], 'spacing': [],
            'diversity': [], 'archive_size': [],
            'w': [], 'c1': [], 'c2': [],
            'mutation_strategy': []
        }
        self.runtime = 0.0

    # ── Initialise Swarm ──────────────────────────────────────────────────────

    def _init_swarm(self):
        """Latin Hypercube-style random initialisation."""
        X = np.random.uniform(0, 1, (self.pop_size, self.n_var))
        X = self.lb + X * (self.ub - self.lb)
        V = np.zeros_like(X)

        # Initial velocities: small random fractions
        V = (np.random.uniform(-1, 1, X.shape) *
             (self.ub - self.lb) * 0.1)

        pbest_X = X.copy()
        pbest_F = None  # will be set after first evaluation

        return X, V, pbest_X, pbest_F

    # ── Hypervolume Estimate ──────────────────────────────────────────────────

    def _estimate_hv(self, F: np.ndarray) -> float:
        """Fast approximate hypervolume using random Monte Carlo sampling."""
        if len(F) == 0:
            return 0.0
        ref  = F.max(axis=0) * 1.1 + 1e-8
        n    = 1000
        pts  = np.random.uniform(0, ref, (n, self.n_obj))
        dom  = np.any(np.all(F[None, :, :] <= pts[:, None, :], axis=2), axis=1)
        return float(dom.mean() * np.prod(ref))

    # ── Diversity Measure ─────────────────────────────────────────────────────

    def _diversity(self, X: np.ndarray) -> float:
        """Mean normalised pairwise distance in decision space."""
        if len(X) < 2:
            return 1.0
        scale = (self.ub - self.lb) + 1e-8
        Xn    = (X - self.lb) / scale
        diffs = Xn[:, None, :] - Xn[None, :, :]
        dists = np.sqrt((diffs ** 2).sum(axis=-1))
        np.fill_diagonal(dists, 0)
        return float(dists.mean())

    # ── Velocity / Position Update ────────────────────────────────────────────

    def _update_velocity(self,
                         X: np.ndarray,
                         V: np.ndarray,
                         pbest_X: np.ndarray,
                         w: float,
                         c1: float,
                         c2: float) -> np.ndarray:

        leader  = self.archive.select_leader()
        if leader is None:
            leader = pbest_X[np.random.randint(self.pop_size)]

        r1 = np.random.rand(self.pop_size, self.n_var)
        r2 = np.random.rand(self.pop_size, self.n_var)

        V_new = (w  * V
                 + c1 * r1 * (pbest_X - X)
                 + c2 * r2 * (leader   - X))

        # Clamp velocity to avoid explosion
        v_max = (self.ub - self.lb) * 0.2
        V_new = np.clip(V_new, -v_max, v_max)
        return V_new

    # ── Main Optimisation Loop ────────────────────────────────────────────────

    def optimise(self, objective_fn, verbose: bool = True) -> dict:
        """
        Run AI-HMOPSO on objective_fn.

        Parameters
        ----------
        objective_fn : callable(X) → F  where X is (n,n_var), F is (n,n_obj)
        verbose      : print progress every 50 iterations

        Returns
        -------
        dict with keys: 'X' (archive solutions), 'F' (objective values),
                        'history', 'runtime'
        """
        start_time = time.time()

        # ── Initialise ────────────────────────────────────────────────────
        X, V, pbest_X, _ = self._init_swarm()
        F                 = objective_fn(X)
        pbest_F           = F.copy()

        # Seed archive
        self.archive.update(X, F)

        prev_hv    = self._estimate_hv(self.archive.F)
        prev_state = None
        prev_action_idx = 0

        # ── Main Loop ─────────────────────────────────────────────────────
        for t in range(self.max_iter):
            diversity  = self._diversity(X)
            curr_hv    = self._estimate_hv(self.archive.F)

            # ── RL Controller: build state + select action ─────────────
            state = self.rl.build_state(
                swarm_positions=X,
                archive_objs=self.archive.F,
                iteration=t,
                max_iter=self.max_iter,
                prev_hv=prev_hv,
                curr_hv=curr_hv
            )
            (w, c1, c2), action_idx = self.rl.select_action(state)

            # ── RL: store transition and learn ────────────────────────
            if prev_state is not None:
                stagnating = self.archive.is_stagnating()
                reward     = self.rl.compute_reward(
                    prev_hv, curr_hv, diversity, stagnating
                )
                self.rl.store(prev_state, prev_action_idx, reward, state, False)
                self.rl.learn()

            prev_state      = state.copy()
            prev_action_idx = action_idx
            prev_hv         = curr_hv

            # ── Velocity & Position Update ────────────────────────────
            V  = self._update_velocity(X, V, pbest_X, w, c1, c2)
            X  = np.clip(X + V, self.lb, self.ub)

            # ── Evaluate ──────────────────────────────────────────────
            F  = objective_fn(X)

            # ── Update Personal Bests ─────────────────────────────────
            for i in range(self.pop_size):
                if self.archive._non_dominated(
                    [F[i], pbest_F[i]]
                ) == [0]:
                    # F[i] dominates pbest_F[i]
                    pbest_X[i] = X[i].copy()
                    pbest_F[i] = F[i].copy()

            # ── Archive Update ────────────────────────────────────────
            self.archive.update(X, F)

            # ── Many-Objective Handler ────────────────────────────────
            if self.mo_handler.active and len(self.archive) > self.archive_size:
                keep = self.mo_handler.select(
                    self.archive.X, self.archive.F, self.archive_size
                )
                self.archive.archive_X = [self.archive.archive_X[i] for i in keep]
                self.archive.archive_F = [self.archive.archive_F[i] for i in keep]

            # ── Guided Reinjection ────────────────────────────────────
            if self.archive.is_stagnating():
                reinject = self.archive.get_reinjection_solutions(n=5)
                if reinject is not None:
                    idxs = np.random.choice(self.pop_size,
                                            len(reinject), replace=False)
                    X[idxs] = reinject
                    V[idxs] = np.zeros_like(reinject)

            # ── Mutation (RL decides strategy) ────────────────────────
            # RL action index encodes mutation intensity in last digit
            strategy  = action_idx % 3
            intensity = 0.5 + (action_idx // 9) * 0.25  # 0.5, 0.75, or 1.0

            X = self.mutation.mutate(
                X, strategy, self.archive.X,
                t, self.max_iter, intensity
            )
            X = np.clip(X, self.lb, self.ub)

            # ── Log ───────────────────────────────────────────────────
            self.history['hv'].append(curr_hv)
            self.history['diversity'].append(diversity)
            self.history['archive_size'].append(len(self.archive))
            self.history['w'].append(w)
            self.history['c1'].append(c1)
            self.history['c2'].append(c2)
            self.history['mutation_strategy'].append(strategy)

            if verbose and (t + 1) % 50 == 0:
                print(f"  Iter {t+1:4d}/{self.max_iter} | "
                      f"Archive: {len(self.archive):3d} | "
                      f"HV: {curr_hv:.4f} | "
                      f"Diversity: {diversity:.4f} | "
                      f"w={w:.2f} c1={c1:.1f} c2={c2:.1f}")

        self.runtime = time.time() - start_time

        return {
            'X'       : self.archive.X,
            'F'       : self.archive.F,
            'history' : self.history,
            'runtime' : self.runtime
        }
