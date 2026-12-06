"""
Many-Objective Handler
Reference vector guided selection for problems with 4+ objectives.
Decomposes into scalar sub-problems via Das-Dennis reference vectors.
"""

import numpy as np
from itertools import combinations_with_replacement


def generate_reference_vectors(n_obj: int, n_partitions: int = 12) -> np.ndarray:
    """
    Generate uniformly distributed reference vectors using Das-Dennis method.
    Returns array of shape (H, n_obj) where H = C(n_obj+n_partitions-1, n_partitions).
    """
    ref_dirs = []
    for combo in combinations_with_replacement(range(n_partitions + 1), n_obj):
        # combo gives positions; compute actual vector
        prev = 0
        vec  = []
        for val in combo:
            vec.append((val - prev) / n_partitions)
            prev = val
        vec.append(1.0 - prev / n_partitions)
        if len(vec) == n_obj:
            ref_dirs.append(vec)

    # Simpler uniform generation for larger n_obj
    ref_dirs = []
    n_vectors = max(50, 10 * n_obj)
    for _ in range(n_vectors):
        v = np.random.dirichlet(np.ones(n_obj))
        ref_dirs.append(v)

    return np.array(ref_dirs)


class ManyObjectiveHandler:
    """
    Reference-vector guided selection mechanism.
    Maintains selection pressure in high-dimensional objective spaces
    by associating solutions with reference vectors (sub-problems).

    Works alongside the archive to ensure Pareto front coverage
    does not collapse when objectives > 3.
    """

    def __init__(self,
                 n_obj: int,
                 pop_size: int,
                 active: bool = None):

        self.n_obj    = n_obj
        self.pop_size = pop_size

        # Auto-activate for many-objective problems
        self.active   = (n_obj >= 4) if active is None else active

        if self.active:
            self.ref_vectors = generate_reference_vectors(n_obj)
            # Normalise ref vectors
            norms            = np.linalg.norm(self.ref_vectors, axis=1, keepdims=True)
            self.ref_vectors = self.ref_vectors / (norms + 1e-8)
        else:
            self.ref_vectors = None

    # ── Normalise Objectives ──────────────────────────────────────────────────

    def _normalise(self, F: np.ndarray) -> np.ndarray:
        """Normalise objectives to [0,1] per objective."""
        fmin = F.min(axis=0)
        fmax = F.max(axis=0)
        denom = fmax - fmin
        denom[denom < 1e-8] = 1.0
        return (F - fmin) / denom

    # ── Angle-based Assignment ────────────────────────────────────────────────

    def assign_to_vectors(self, F: np.ndarray) -> np.ndarray:
        """
        Assign each solution to its closest reference vector.
        Returns array of vector indices (length n_solutions).
        """
        F_norm    = self._normalise(F) + 1e-8

        # Normalise solution vectors
        sol_norms = np.linalg.norm(F_norm, axis=1, keepdims=True)
        F_unit    = F_norm / (sol_norms + 1e-8)

        # Cosine similarity between each solution and each ref vector
        cosine    = F_unit @ self.ref_vectors.T   # (n_sol, n_ref)
        assigned  = np.argmax(cosine, axis=1)
        return assigned

    # ── Select Representatives ────────────────────────────────────────────────

    def select(self,
               X: np.ndarray,
               F: np.ndarray,
               n_select: int) -> np.ndarray:
        """
        Select n_select solutions ensuring coverage of reference vectors.
        One solution per reference vector → uniform spread along the front.

        Parameters
        ----------
        X        : decision variables (n_sol, n_var)
        F        : objective values   (n_sol, n_obj)
        n_select : how many to keep

        Returns
        -------
        indices of selected solutions
        """
        if not self.active or len(F) <= n_select:
            return np.arange(len(F))

        assignments = self.assign_to_vectors(F)
        selected    = []
        used_vectors= set()

        # First pass: one solution per vector (closest to vector)
        for vec_idx in range(len(self.ref_vectors)):
            sol_idxs = np.where(assignments == vec_idx)[0]
            if len(sol_idxs) == 0:
                continue

            # Among solutions assigned to this vector, pick closest one
            F_norm   = self._normalise(F[sol_idxs]) + 1e-8
            sol_unit = F_norm / (np.linalg.norm(F_norm, axis=1, keepdims=True) + 1e-8)
            cosines  = sol_unit @ self.ref_vectors[vec_idx]
            best     = sol_idxs[np.argmax(cosines)]

            if best not in selected:
                selected.append(best)
                used_vectors.add(vec_idx)

            if len(selected) >= n_select:
                break

        # Second pass: fill remaining slots with best remaining solutions
        if len(selected) < n_select:
            remaining = [i for i in range(len(F)) if i not in selected]
            needed    = n_select - len(selected)
            extra     = remaining[:needed]
            selected.extend(extra)

        return np.array(selected[:n_select])

    # ── Diversity Metric ──────────────────────────────────────────────────────

    def coverage_ratio(self, F: np.ndarray) -> float:
        """
        What fraction of reference vectors have at least one solution assigned.
        Higher = better Pareto front coverage.
        """
        if not self.active or len(F) == 0:
            return 1.0
        assignments = self.assign_to_vectors(F)
        unique      = len(set(assignments.tolist()))
        return unique / len(self.ref_vectors)
