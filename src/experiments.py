"""
Experiment Runner
Runs all algorithms on all benchmark problems, collects metrics,
saves results to Excel and CSV automatically.
"""

import numpy as np
import pandas as pd
import os
import time
from tqdm import tqdm
from scipy.stats import wilcoxon

from pymoo.algorithms.moo.nsga2  import NSGA2
from pymoo.algorithms.moo.spea2  import SPEA2
from pymoo.algorithms.moo.moead  import MOEAD
from pymoo.problems              import get_problem
from pymoo.optimize              import minimize
from pymoo.termination           import get_termination

from .ai_hmopso      import AIHMOPSO
from .classical_mopso import ClassicalMOPSO
from .metrics        import compute_all_metrics, get_true_pareto


# ── Problem Definitions ───────────────────────────────────────────────────────

ZDT_PROBLEMS = {
    'ZDT1': {'name': 'zdt1', 'n_obj': 2, 'n_var': 30},
    'ZDT2': {'name': 'zdt2', 'n_obj': 2, 'n_var': 30},
    'ZDT3': {'name': 'zdt3', 'n_obj': 2, 'n_var': 30},
    'ZDT4': {'name': 'zdt4', 'n_obj': 2, 'n_var': 10},
    'ZDT6': {'name': 'zdt6', 'n_obj': 2, 'n_var': 10},
}

DTLZ_PROBLEMS = {
    'DTLZ1_3obj': {'name': 'dtlz1', 'n_obj': 3, 'n_var': 10},
    'DTLZ2_3obj': {'name': 'dtlz2', 'n_obj': 3, 'n_var': 10},
    'DTLZ2_5obj': {'name': 'dtlz2', 'n_obj': 5, 'n_var': 12},
    'DTLZ3_3obj': {'name': 'dtlz3', 'n_obj': 3, 'n_var': 10},
    'DTLZ4_3obj': {'name': 'dtlz4', 'n_obj': 3, 'n_var': 10},
    'DTLZ7_3obj': {'name': 'dtlz7', 'n_obj': 3, 'n_var': 20},
}

ALL_PROBLEMS = {**ZDT_PROBLEMS, **DTLZ_PROBLEMS}


# ── Run One Experiment ────────────────────────────────────────────────────────

def run_ai_hmopso(prob_info: dict, pop_size=100, max_iter=300, seed=42) -> dict:
    """Run AI-HMOPSO on a single problem."""
    np.random.seed(seed)

    # ZDT problems have fixed n_obj=2, DTLZ problems need n_obj specified
    if prob_info['name'].startswith('zdt'):
        problem  = get_problem(prob_info['name'], n_var=prob_info['n_var'])
    else:
        problem  = get_problem(prob_info['name'], n_var=prob_info['n_var'], n_obj=prob_info['n_obj'])
    lb       = problem.xl if problem.xl is not None else np.zeros(prob_info['n_var'])
    ub       = problem.xu if problem.xu is not None else np.ones(prob_info['n_var'])

    algo = AIHMOPSO(
        n_var=prob_info['n_var'],
        n_obj=prob_info['n_obj'],
        lb=lb, ub=ub,
        pop_size=pop_size,
        max_iter=max_iter,
        archive_size=100
    )

    def obj_fn(X):
        out = {}
        problem._evaluate(X, out)
        return out['F']

    result = algo.optimise(obj_fn, verbose=False)
    return result


def run_pymoo_algorithm(algo_class, algo_kwargs: dict,
                        prob_info: dict,
                        pop_size=100, n_evals=30000, seed=42) -> dict:
    """Run a pymoo algorithm (NSGA2, SPEA2, MOEAD)."""
    np.random.seed(seed)
    start = time.time()

    # ZDT problems have fixed n_obj=2, DTLZ problems need n_obj specified
    if prob_info['name'].startswith('zdt'):
        problem    = get_problem(prob_info['name'], n_var=prob_info['n_var'])
    else:
        problem    = get_problem(prob_info['name'], n_var=prob_info['n_var'], n_obj=prob_info['n_obj'])
    algorithm  = algo_class(pop_size=pop_size, **algo_kwargs)
    termination= get_termination("n_eval", n_evals)

    result = minimize(problem, algorithm, termination,
                      seed=seed, verbose=False)

    runtime = time.time() - start
    F       = result.F if result.F is not None else np.empty((0, prob_info['n_obj']))
    X       = result.X if result.X is not None else np.empty((0, prob_info['n_var']))

    return {'X': X, 'F': F, 'runtime': runtime}


def run_classical_mopso(prob_info: dict, pop_size=100, max_iter=300, seed=42) -> dict:
    """Run classical MOPSO baseline."""
    np.random.seed(seed)
    # ZDT problems have fixed n_obj=2, DTLZ problems need n_obj specified
    if prob_info['name'].startswith('zdt'):
        problem = get_problem(prob_info['name'], n_var=prob_info['n_var'])
    else:
        problem = get_problem(prob_info['name'], n_var=prob_info['n_var'], n_obj=prob_info['n_obj'])
    lb      = problem.xl if problem.xl is not None else np.zeros(prob_info['n_var'])
    ub      = problem.xu if problem.xu is not None else np.ones(prob_info['n_var'])

    algo = ClassicalMOPSO(
        n_var=prob_info['n_var'], n_obj=prob_info['n_obj'],
        lb=lb, ub=ub, pop_size=pop_size, max_iter=max_iter
    )

    def obj_fn(X):
        out = {}
        problem._evaluate(X, out)
        return out['F']

    return algo.optimise(obj_fn)


# ── Full Experiment Suite ─────────────────────────────────────────────────────

ALGORITHMS = {
    'AI-HMOPSO'      : 'proposed',
    'Classical MOPSO': 'classical',
    'NSGA-II'        : 'nsga2',
    'SPEA2'          : 'spea2',
}


def run_all_experiments(n_runs: int = 5,
                        pop_size: int = 100,
                        max_iter: int = 200,
                        output_dir: str = 'results',
                        problems: dict = None) -> pd.DataFrame:
    """
    Run all algorithms × all problems × n_runs times.
    Saves results to Excel.

    Parameters
    ----------
    n_runs    : number of independent runs per algorithm-problem pair
    pop_size  : swarm/population size
    max_iter  : maximum iterations (n_evals = pop_size × max_iter for pymoo)
    output_dir: folder to save results
    problems  : problem dict (defaults to ALL_PROBLEMS)
    """
    os.makedirs(output_dir, exist_ok=True)
    if problems is None:
        problems = ALL_PROBLEMS

    records = []

    for prob_key, prob_info in problems.items():
        print(f"\n{'='*60}")
        print(f"Problem: {prob_key}  ({prob_info['n_obj']} objectives, "
              f"{prob_info['n_var']} variables)")
        print('='*60)

        # Get true Pareto front once
        try:
            pf = get_true_pareto(prob_info['name'],
                                 prob_info['n_obj'], n_points=500)
        except Exception:
            pf = None

        for algo_name in ALGORITHMS:
            print(f"  Running {algo_name} ({n_runs} runs)...")
            run_metrics = {m: [] for m in ['IGD','GD','HV','Spacing','CT']}

            for run in tqdm(range(n_runs), desc=f"    {algo_name}", leave=False):
                seed = run * 100 + 42

                try:
                    # ── Run algorithm ───────────────────────────────
                    if algo_name == 'AI-HMOPSO':
                        res = run_ai_hmopso(prob_info, pop_size, max_iter, seed)

                    elif algo_name == 'Classical MOPSO':
                        res = run_classical_mopso(prob_info, pop_size, max_iter, seed)

                    elif algo_name == 'NSGA-II':
                        res = run_pymoo_algorithm(
                            NSGA2, {},
                            prob_info, pop_size,
                            n_evals=pop_size * max_iter, seed=seed
                        )

                    elif algo_name == 'SPEA2':
                        res = run_pymoo_algorithm(
                            SPEA2, {},
                            prob_info, pop_size,
                            n_evals=pop_size * max_iter, seed=seed
                        )

                    # ── Compute metrics ─────────────────────────────
                    F = res['F']
                    if pf is not None and len(F) > 0:
                        m = compute_all_metrics(F, pf,
                                                prob_info['n_obj'],
                                                res['runtime'])
                    else:
                        m = {'IGD': 999.0, 'GD': 999.0,
                             'HV': 0.0, 'Spacing': 999.0,
                             'CT': res.get('runtime', 0.0)}

                    for k in run_metrics:
                        run_metrics[k].append(m[k])

                except Exception as e:
                    print(f"    ERROR in {algo_name} on {prob_key} run {run}: {e}")
                    for k in run_metrics:
                        run_metrics[k].append(999.0 if k != 'HV' else 0.0)

            # ── Aggregate results ───────────────────────────────────
            row = {
                'Problem'  : prob_key,
                'Algorithm': algo_name,
                'n_obj'    : prob_info['n_obj'],
                'n_var'    : prob_info['n_var'],
                'n_runs'   : n_runs,
            }
            for metric_name, values in run_metrics.items():
                arr = np.array(values)
                row[f'{metric_name}_mean'] = round(float(np.mean(arr)), 6)
                row[f'{metric_name}_std']  = round(float(np.std(arr)),  6)
                row[f'{metric_name}_min']  = round(float(np.min(arr)),  6)
                row[f'{metric_name}_max']  = round(float(np.max(arr)),  6)
                row[f'{metric_name}_all']  = arr.tolist()

            records.append(row)
            print(f"    IGD: {row['IGD_mean']:.6f} ± {row['IGD_std']:.6f}  |  "
                  f"HV: {row['HV_mean']:.4f}  |  "
                  f"Time: {row['CT_mean']:.2f}s")

    df = pd.DataFrame(records)
    _save_results(df, output_dir)
    return df


# ── Save Results ──────────────────────────────────────────────────────────────

def _save_results(df: pd.DataFrame, output_dir: str):
    """Save results to Excel with multiple sheets + CSV backup."""

    # Drop list columns for Excel
    export_cols = [c for c in df.columns if not c.endswith('_all')]
    df_clean    = df[export_cols]

    # ── Excel with multiple sheets ───────────────────────────────────
    excel_path = os.path.join(output_dir, 'results_full.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:

        # Sheet 1: Full results
        df_clean.to_excel(writer, sheet_name='Full Results', index=False)

        # Sheet 2: IGD comparison table
        igd_table = df_clean.pivot_table(
            values='IGD_mean',
            index='Algorithm',
            columns='Problem',
            aggfunc='first'
        ).round(6)
        igd_table.to_excel(writer, sheet_name='IGD Comparison')

        # Sheet 3: HV comparison table
        hv_table = df_clean.pivot_table(
            values='HV_mean',
            index='Algorithm',
            columns='Problem',
            aggfunc='first'
        ).round(4)
        hv_table.to_excel(writer, sheet_name='HV Comparison')

        # Sheet 4: Spacing comparison
        sp_table = df_clean.pivot_table(
            values='Spacing_mean',
            index='Algorithm',
            columns='Problem',
            aggfunc='first'
        ).round(6)
        sp_table.to_excel(writer, sheet_name='Spacing Comparison')

        # Sheet 5: Computational time
        ct_table = df_clean.pivot_table(
            values='CT_mean',
            index='Algorithm',
            columns='Problem',
            aggfunc='first'
        ).round(3)
        ct_table.to_excel(writer, sheet_name='Computation Time')

        # Sheet 6: Statistical significance (Wilcoxon vs AI-HMOPSO)
        sig_rows = _wilcoxon_table(df)
        if sig_rows:
            sig_df = pd.DataFrame(sig_rows)
            sig_df.to_excel(writer, sheet_name='Statistical Significance',
                            index=False)

    print(f"\n✓ Excel saved → {excel_path}")

    # ── CSV backup ────────────────────────────────────────────────────
    csv_path = os.path.join(output_dir, 'results_full.csv')
    df_clean.to_csv(csv_path, index=False)
    print(f"✓ CSV saved  → {csv_path}")


def _wilcoxon_table(df: pd.DataFrame) -> list:
    """Wilcoxon rank-sum test: each algorithm vs AI-HMOPSO per problem."""
    rows     = []
    problems = df['Problem'].unique()

    ai_rows = df[df['Algorithm'] == 'AI-HMOPSO']

    for prob in problems:
        ai_data = ai_rows[ai_rows['Problem'] == prob]
        if len(ai_data) == 0:
            continue
        ai_igd = ai_data['IGD_all'].values
        if len(ai_igd) == 0:
            continue
        ai_vals = np.array(ai_igd[0])

        for algo in df['Algorithm'].unique():
            if algo == 'AI-HMOPSO':
                continue
            comp_rows = df[(df['Algorithm'] == algo) & (df['Problem'] == prob)]
            if len(comp_rows) == 0:
                continue
            comp_igd  = comp_rows['IGD_all'].values
            if len(comp_igd) == 0:
                continue
            comp_vals = np.array(comp_igd[0])

            if len(ai_vals) < 3 or len(comp_vals) < 3:
                result = 'N/A'
            else:
                try:
                    _, p = wilcoxon(ai_vals, comp_vals[:len(ai_vals)])
                    if p < 0.05:
                        result = 'W' if np.mean(ai_vals) < np.mean(comp_vals) else 'L'
                    else:
                        result = 'T'
                except Exception:
                    result = 'N/A'

            rows.append({
                'Problem'    : prob,
                'Comparison' : f'AI-HMOPSO vs {algo}',
                'AI-HMOPSO IGD': round(float(np.mean(ai_vals)), 6),
                f'{algo} IGD': round(float(np.mean(comp_vals)), 6),
                'Result (p<0.05)': result,
                'W=Better T=Tie L=Worse': ''
            })

    return rows
