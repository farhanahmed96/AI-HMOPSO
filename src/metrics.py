"""
Performance Metrics
IGD, GD, Hypervolume, Spacing — computed using pymoo + custom implementations.
"""

import numpy as np
from pymoo.indicators.igd  import IGD
from pymoo.indicators.gd   import GD
from pymoo.indicators.hv   import HV
from pymoo.problems        import get_problem


def get_true_pareto(problem_name: str, n_obj: int = 2, n_points: int = 500) -> np.ndarray:
    """Get reference Pareto front from pymoo."""
    try:
        prob = get_problem(problem_name)
        pf   = prob.pareto_front(n_points=n_points)
        if pf is not None:
            return pf
    except Exception:
        pass
    # Fallback: approximate uniform front
    return np.random.dirichlet(np.ones(n_obj), n_points)


def compute_igd(F_obtained: np.ndarray, F_true: np.ndarray) -> float:
    """Inverted Generational Distance (lower = better)."""
    if len(F_obtained) == 0:
        return 999.0
    try:
        ind = IGD(F_true)
        return float(ind(F_obtained))
    except Exception:
        return _igd_manual(F_obtained, F_true)


def compute_gd(F_obtained: np.ndarray, F_true: np.ndarray) -> float:
    """Generational Distance (lower = better)."""
    if len(F_obtained) == 0:
        return 999.0
    try:
        ind = GD(F_true)
        return float(ind(F_obtained))
    except Exception:
        return _gd_manual(F_obtained, F_true)


def compute_hv(F_obtained: np.ndarray, n_obj: int) -> float:
    """Hypervolume indicator (higher = better)."""
    if len(F_obtained) == 0:
        return 0.0
    try:
        ref_point = F_obtained.max(axis=0) * 1.1 + 0.1
        ind       = HV(ref_point=ref_point)
        return float(ind(F_obtained))
    except Exception:
        return _hv_monte_carlo(F_obtained, n_obj)


def compute_spacing(F_obtained: np.ndarray) -> float:
    """
    Spacing metric (lower = more uniform distribution).
    Measures standard deviation of distances to nearest neighbours.
    """
    if len(F_obtained) < 2:
        return 0.0
    n     = len(F_obtained)
    dists = np.full(n, np.inf)
    for i in range(n):
        for j in range(n):
            if i != j:
                d = np.linalg.norm(F_obtained[i] - F_obtained[j])
                dists[i] = min(dists[i], d)
    d_bar = dists.mean()
    sp    = np.sqrt(np.sum((dists - d_bar) ** 2) / (n - 1 + 1e-8))
    return float(sp)


def compute_all_metrics(F_obtained: np.ndarray,
                        F_true: np.ndarray,
                        n_obj: int,
                        runtime: float) -> dict:
    """Compute all 5 metrics in one call."""
    return {
        'IGD'    : compute_igd(F_obtained, F_true),
        'GD'     : compute_gd(F_obtained, F_true),
        'HV'     : compute_hv(F_obtained, n_obj),
        'Spacing': compute_spacing(F_obtained),
        'CT'     : runtime
    }


# ── Manual fallbacks ──────────────────────────────────────────────────────────

def _igd_manual(F_obtained, F_true):
    total = 0.0
    for p in F_true:
        dists = np.linalg.norm(F_obtained - p, axis=1)
        total += dists.min()
    return total / len(F_true)


def _gd_manual(F_obtained, F_true):
    total = 0.0
    for p in F_obtained:
        dists = np.linalg.norm(F_true - p, axis=1)
        total += dists.min()
    return total / max(len(F_obtained), 1)


def _hv_monte_carlo(F, n_obj, n_samples=5000):
    ref  = F.max(axis=0) * 1.1 + 1e-8
    pts  = np.random.uniform(0, ref, (n_samples, n_obj))
    dom  = np.any(np.all(F[None, :, :] <= pts[:, None, :], axis=2), axis=1)
    return float(dom.mean() * np.prod(ref))
