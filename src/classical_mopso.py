"""
Classical MOPSO — Baseline Comparison Algorithm
Standard Multi-Objective PSO with external archive and crowding distance.
Fixed parameters throughout the run (no AI adaptation).
"""

import numpy as np
import time


class ClassicalMOPSO:
    """
    Standard MOPSO with:
    - Fixed inertia weight w=0.4
    - Fixed c1=c2=2.0
    - Crowding distance archive management
    - No mutation, no adaptive mechanisms
    """

    def __init__(self,
                 n_var: int,
                 n_obj: int,
                 lb, ub,
                 pop_size: int = 100,
                 max_iter: int = 500,
                 archive_size: int = 100,
                 w: float = 0.4,
                 c1: float = 2.0,
                 c2: float = 2.0):

        self.n_var        = n_var
        self.n_obj        = n_obj
        self.lb           = np.array(lb, dtype=float)
        self.ub           = np.array(ub, dtype=float)
        self.pop_size     = pop_size
        self.max_iter     = max_iter
        self.archive_size = archive_size
        self.w            = w
        self.c1           = c1
        self.c2           = c2

        self.history = {'hv': []}
        self.runtime = 0.0

    @staticmethod
    def _dominates(a, b):
        return bool(np.all(a <= b) and np.any(a < b))

    def _update_archive(self, archive_X, archive_F, new_X, new_F):
        for x, f in zip(new_X, new_F):
            dominated = any(self._dominates(af, f) for af in archive_F)
            if dominated:
                continue
            keep = [(ax, af) for ax, af in zip(archive_X, archive_F)
                    if not self._dominates(f, af)]
            archive_X = [k[0] for k in keep]
            archive_F = [k[1] for k in keep]
            archive_X.append(x.copy())
            archive_F.append(f.copy())

        # Trim using crowding distance
        if len(archive_F) > self.archive_size:
            archive_X, archive_F = self._trim_archive(archive_X, archive_F)

        return archive_X, archive_F

    def _trim_archive(self, archive_X, archive_F):
        F   = np.array(archive_F)
        n   = len(F)
        cd  = np.zeros(n)
        for m in range(self.n_obj):
            order = np.argsort(F[:, m])
            cd[order[0]] = cd[order[-1]] = np.inf
            frange = F[order[-1], m] - F[order[0], m] + 1e-8
            for k in range(1, n - 1):
                cd[order[k]] += (F[order[k+1], m] - F[order[k-1], m]) / frange
        keep = np.argsort(cd)[-self.archive_size:]
        return [archive_X[i] for i in keep], [archive_F[i] for i in keep]

    def _select_leader(self, archive_X, archive_F):
        if len(archive_X) == 0:
            return None
        if len(archive_X) == 1:
            return archive_X[0].copy()
        i1, i2 = np.random.choice(len(archive_X), 2, replace=False)
        return archive_X[i1].copy()

    def _estimate_hv(self, F_list):
        if len(F_list) == 0:
            return 0.0
        F   = np.array(F_list)
        ref = F.max(axis=0) * 1.1 + 1e-8
        pts = np.random.uniform(0, ref, (1000, self.n_obj))
        dom = np.any(np.all(F[None, :, :] <= pts[:, None, :], axis=2), axis=1)
        return float(dom.mean() * np.prod(ref))

    def optimise(self, objective_fn, verbose=False):
        start = time.time()

        X = self.lb + np.random.rand(self.pop_size, self.n_var) * (self.ub - self.lb)
        V = (np.random.rand(self.pop_size, self.n_var) - 0.5) * (self.ub - self.lb) * 0.1
        F = objective_fn(X)

        pbest_X = X.copy()
        pbest_F = F.copy()

        archive_X, archive_F = [], []
        archive_X, archive_F = self._update_archive(archive_X, archive_F, X, F)

        for t in range(self.max_iter):
            leader = self._select_leader(archive_X, archive_F)
            if leader is None:
                leader = pbest_X[0]

            r1 = np.random.rand(self.pop_size, self.n_var)
            r2 = np.random.rand(self.pop_size, self.n_var)
            V  = (self.w * V
                  + self.c1 * r1 * (pbest_X - X)
                  + self.c2 * r2 * (leader   - X))

            v_max = (self.ub - self.lb) * 0.2
            V     = np.clip(V, -v_max, v_max)
            X     = np.clip(X + V, self.lb, self.ub)
            F     = objective_fn(X)

            for i in range(self.pop_size):
                if self._dominates(F[i], pbest_F[i]):
                    pbest_X[i] = X[i].copy()
                    pbest_F[i] = F[i].copy()

            archive_X, archive_F = self._update_archive(archive_X, archive_F, X, F)
            self.history['hv'].append(self._estimate_hv(archive_F))

        self.runtime = time.time() - start
        return {
            'X': np.array(archive_X) if archive_X else np.empty((0, self.n_var)),
            'F': np.array(archive_F) if archive_F else np.empty((0, self.n_obj)),
            'history': self.history,
            'runtime': self.runtime
        }
