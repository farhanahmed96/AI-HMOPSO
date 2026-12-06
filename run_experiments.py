"""
AI-HMOPSO — Main Entry Point
==============================================================
Run this file to execute the full experiment suite.

Usage:
    python run_experiments.py                    # full run (all problems)
    python run_experiments.py --quick            # quick test (2 problems, 3 runs)
    python run_experiments.py --problem ZDT1     # single problem
    python run_experiments.py --runs 30          # set number of runs
    python run_experiments.py --demo             # demo: one algorithm, one problem
==============================================================
"""

import argparse
import os
import sys
import numpy as np
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from src.experiments  import (run_all_experiments, ALL_PROBLEMS,
                               ZDT_PROBLEMS, DTLZ_PROBLEMS,
                               run_ai_hmopso, run_classical_mopso,
                               run_pymoo_algorithm)
from src.visualization import generate_all_plots
from src.metrics       import get_true_pareto, compute_all_metrics

# ── CLI Arguments ─────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description='AI-HMOPSO Experiment Runner')
parser.add_argument('--quick',   action='store_true',
                    help='Quick test: 2 problems, 3 runs, 100 iterations')
parser.add_argument('--demo',    action='store_true',
                    help='Demo: run AI-HMOPSO on ZDT1, show results')
parser.add_argument('--problem', type=str, default=None,
                    help='Run on a single problem (e.g. ZDT1, DTLZ2_3obj)')
parser.add_argument('--runs',    type=int, default=5,
                    help='Number of independent runs (default: 5)')
parser.add_argument('--iters',   type=int, default=200,
                    help='Max iterations per run (default: 200)')
parser.add_argument('--pop',     type=int, default=100,
                    help='Population size (default: 100)')
parser.add_argument('--output',  type=str, default='results',
                    help='Output directory (default: results/)')
args = parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# DEMO MODE
# ─────────────────────────────────────────────────────────────────────────────

def run_demo():
    print("\n" + "="*60)
    print("  AI-HMOPSO DEMO — ZDT1 Benchmark")
    print("="*60)

    from pymoo.algorithms.moo.nsga2 import NSGA2
    from src.ai_hmopso    import AIHMOPSO
    from src.classical_mopso import ClassicalMOPSO

    prob_info  = {'name': 'zdt1', 'n_obj': 2, 'n_var': 30}
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    single_run_results = {}
    results_by_algo    = {}

    algos_to_run = {
        'AI-HMOPSO'      : lambda seed: run_ai_hmopso(prob_info, args.pop, args.iters, seed),
        'Classical MOPSO': lambda seed: run_classical_mopso(prob_info, args.pop, args.iters, seed),
        'NSGA-II'        : lambda seed: run_pymoo_algorithm(
                                NSGA2, {}, prob_info, args.pop,
                                n_evals=args.pop * args.iters, seed=seed),
    }

    pf = get_true_pareto('zdt1', 2, 500)

    for algo_name, run_fn in algos_to_run.items():
        print(f"\nRunning {algo_name}...")
        t0  = time.time()
        res = run_fn(seed=42)
        t1  = time.time()

        F   = res['F']
        m   = compute_all_metrics(F, pf, 2, t1 - t0)
        results_by_algo[algo_name] = res

        print(f"  Archive size : {len(F)}")
        print(f"  IGD          : {m['IGD']:.6f}")
        print(f"  HV           : {m['HV']:.4f}")
        print(f"  Spacing      : {m['Spacing']:.6f}")
        print(f"  Runtime      : {m['CT']:.2f}s")

    single_run_results['ZDT1'] = results_by_algo

    # Generate plots
    print("\nGenerating plots...")
    from src.visualization import (plot_pareto_fronts, plot_convergence,
                                    plot_rl_parameters, plot_mutation_usage)

    F_map = {a: r['F'] for a, r in results_by_algo.items()}
    plot_pareto_fronts(F_map, 'ZDT1', true_pf=pf, save_dir=output_dir)

    hv_histories = {}
    for a, r in results_by_algo.items():
        h = r.get('history', {})
        if h.get('hv'):
            hv_histories[a] = h['hv']
    if hv_histories:
        plot_convergence(hv_histories, 'ZDT1', save_dir=output_dir)

    if results_by_algo.get('AI-HMOPSO'):
        hist = results_by_algo['AI-HMOPSO'].get('history', {})
        if hist.get('w'):
            plot_rl_parameters(hist, 'ZDT1', save_dir=output_dir)
            plot_mutation_usage(hist, 'ZDT1', save_dir=output_dir)

    print(f"\n✓ Demo complete! Results saved to: {output_dir}/")
    print("  Files generated:")
    for f in os.listdir(output_dir):
        print(f"    → {f}")


# ─────────────────────────────────────────────────────────────────────────────
# FULL EXPERIMENT MODE
# ─────────────────────────────────────────────────────────────────────────────

def run_full():
    print("\n" + "="*60)
    if args.quick:
        print("  AI-HMOPSO — QUICK TEST MODE")
        problems = {'ZDT1': ALL_PROBLEMS['ZDT1'],
                    'DTLZ2_3obj': ALL_PROBLEMS['DTLZ2_3obj']}
        n_runs   = 3
        max_iter = 100
    elif args.problem:
        if args.problem not in ALL_PROBLEMS:
            print(f"ERROR: Unknown problem '{args.problem}'")
            print(f"Available: {', '.join(ALL_PROBLEMS.keys())}")
            sys.exit(1)
        problems = {args.problem: ALL_PROBLEMS[args.problem]}
        n_runs   = args.runs
        max_iter = args.iters
    else:
        problems = ALL_PROBLEMS
        n_runs   = args.runs
        max_iter = args.iters

    print(f"  Problems  : {', '.join(problems.keys())}")
    print(f"  Runs/algo : {n_runs}")
    print(f"  Max iters : {max_iter}")
    print(f"  Pop size  : {args.pop}")
    print(f"  Output    : {args.output}/")
    print("="*60)

    # ── Run experiments ────────────────────────────────────────────
    df = run_all_experiments(
        n_runs=n_runs,
        pop_size=args.pop,
        max_iter=max_iter,
        output_dir=args.output,
        problems=problems
    )

    # ── Single run for visualizations ─────────────────────────────
    print("\nRunning single-run visualizations...")
    single_run_results = {}

    for prob_key, prob_info in list(problems.items())[:3]:  # first 3 problems
        results_by_algo = {}
        for algo_name in ['AI-HMOPSO', 'Classical MOPSO', 'NSGA-II']:
            try:
                if algo_name == 'AI-HMOPSO':
                    res = run_ai_hmopso(prob_info, args.pop, max_iter, seed=42)
                elif algo_name == 'Classical MOPSO':
                    res = run_classical_mopso(prob_info, args.pop, max_iter, seed=42)
                else:
                    from pymoo.algorithms.moo.nsga2 import NSGA2
                    res = run_pymoo_algorithm(
                        NSGA2, {}, prob_info, args.pop,
                        n_evals=args.pop * max_iter, seed=42)
                results_by_algo[algo_name] = res
            except Exception as e:
                print(f"  Warning: {algo_name} on {prob_key} failed: {e}")
        single_run_results[prob_key] = results_by_algo

    generate_all_plots(df, single_run_results, save_dir=args.output)

    # ── Print summary table ────────────────────────────────────────
    print("\n" + "="*60)
    print("  RESULTS SUMMARY — IGD (mean ± std)")
    print("="*60)
    pivot = df.pivot_table(
        values=['IGD_mean', 'IGD_std'],
        index='Algorithm',
        columns='Problem',
        aggfunc='first'
    )
    print(pivot.to_string())
    print("\n" + "="*60)
    print(f"✓ All done! Results saved to: {args.output}/")
    print("  Key files:")
    print(f"    → {args.output}/results_full.xlsx   (all metrics, all tables)")
    print(f"    → {args.output}/results_full.csv    (CSV backup)")
    for f in sorted(os.listdir(args.output)):
        if f.endswith('.png'):
            print(f"    → {args.output}/{f}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*60)
    print("  AI-HMOPSO — AI-Based Hybrid MOPSO Framework")
    print("  Master's Thesis Research Project")
    print("="*60)

    if args.demo:
        run_demo()
    else:
        run_full()
