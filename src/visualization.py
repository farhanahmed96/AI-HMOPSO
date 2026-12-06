"""
Visualization Module
Generates all thesis-quality figures:
- Pareto front comparison plots
- Convergence curves
- Box plots (consistency analysis)
- Scalability plots
- Parameter adaptation history (RL controller)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import os

# ── Plot Style ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family'     : 'Arial',
    'font.size'       : 11,
    'axes.linewidth'  : 0.8,
    'axes.grid'       : True,
    'grid.alpha'      : 0.3,
    'grid.linestyle'  : '--',
    'figure.dpi'      : 150,
    'savefig.dpi'     : 300,
    'savefig.format'  : 'png'
})

COLORS = {
    'AI-HMOPSO'      : '#E74C3C',
    'Classical MOPSO': '#3498DB',
    'NSGA-II'        : '#2ECC71',
    'SPEA2'          : '#F39C12',
    'MOEA/D'         : '#9B59B6',
}
MARKERS = {
    'AI-HMOPSO'      : 'o',
    'Classical MOPSO': 's',
    'NSGA-II'        : '^',
    'SPEA2'          : 'D',
    'MOEA/D'         : 'v',
}
LINE_STYLES = {
    'AI-HMOPSO'      : '-',
    'Classical MOPSO': '--',
    'NSGA-II'        : '-.',
    'SPEA2'          : ':',
    'MOEA/D'         : (0, (5, 1)),
}


# ── 1. Pareto Front Comparison ────────────────────────────────────────────────

def plot_pareto_fronts(results: dict,
                       problem_name: str,
                       true_pf: np.ndarray = None,
                       save_dir: str = 'results') -> str:
    """
    Plot Pareto fronts of all algorithms on one problem.
    results = {algo_name: F_array, ...}
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    # True Pareto front
    if true_pf is not None:
        ax.plot(true_pf[:, 0], true_pf[:, 1],
                'k-', linewidth=1.5, label='True Pareto Front',
                zorder=5, alpha=0.6)

    for algo, F in results.items():
        if F is None or len(F) == 0:
            continue
        ax.scatter(F[:, 0], F[:, 1],
                   color=COLORS.get(algo, '#333333'),
                   marker=MARKERS.get(algo, 'o'),
                   s=20, alpha=0.8,
                   label=algo,
                   linewidths=0.3,
                   edgecolors='none')

    ax.set_xlabel('Objective 1 (f₁)', fontsize=12)
    ax.set_ylabel('Objective 2 (f₂)', fontsize=12)
    ax.set_title(f'Pareto Front Comparison — {problem_name}', fontsize=13, pad=10)
    ax.legend(fontsize=9, framealpha=0.9, loc='upper right')

    path = os.path.join(save_dir, f'pareto_{problem_name.lower()}.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")
    return path


# ── 2. Convergence Curves ────────────────────────────────────────────────────

def plot_convergence(histories: dict,
                     problem_name: str,
                     metric: str = 'hv',
                     save_dir: str = 'results') -> str:
    """
    Plot convergence curves (metric vs iterations).
    histories = {algo_name: list_of_values, ...}
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for algo, values in histories.items():
        if values is None or len(values) == 0:
            continue
        iters = np.arange(1, len(values) + 1)
        ax.plot(iters, values,
                color=COLORS.get(algo, '#333333'),
                linestyle=LINE_STYLES.get(algo, '-'),
                linewidth=1.5,
                label=algo)

    ylabel = 'Hypervolume' if metric == 'hv' else metric.upper()
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f'Convergence Curve — {problem_name}', fontsize=13, pad=10)
    ax.legend(fontsize=9, framealpha=0.9)

    path = os.path.join(save_dir, f'convergence_{problem_name.lower()}_{metric}.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")
    return path


# ── 3. Box Plots ─────────────────────────────────────────────────────────────

def plot_boxplots(df: pd.DataFrame,
                  metric: str = 'IGD',
                  problems: list = None,
                  save_dir: str = 'results') -> str:
    """Box plots showing consistency of each algorithm across runs."""

    if problems is None:
        problems = df['Problem'].unique()[:6]  # max 6 problems

    algos = df['Algorithm'].unique()
    n_p   = len(problems)
    fig, axes = plt.subplots(1, n_p, figsize=(3.5 * n_p, 5), sharey=False)
    if n_p == 1:
        axes = [axes]

    for ax, prob in zip(axes, problems):
        data    = []
        labels  = []
        for algo in algos:
            subset = df[(df['Algorithm'] == algo) & (df['Problem'] == prob)]
            if len(subset) == 0:
                continue
            vals_col = f'{metric}_all'
            if vals_col in subset.columns:
                vals = np.array(subset[vals_col].values[0])
            else:
                vals = np.array([subset[f'{metric}_mean'].values[0]])
            data.append(vals)
            labels.append(algo.replace(' ', '\n'))

        bp = ax.boxplot(data,
                        labels=labels,
                        patch_artist=True,
                        medianprops=dict(color='black', linewidth=1.5),
                        whiskerprops=dict(linewidth=0.8),
                        capprops=dict(linewidth=0.8),
                        flierprops=dict(marker='+', markersize=4))

        colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)

        ax.set_title(prob, fontsize=11)
        ax.set_ylabel(metric if ax == axes[0] else '', fontsize=11)
        ax.tick_params(axis='x', labelsize=8)

    fig.suptitle(f'{metric} Distribution Across {len(df["Algorithm"].unique())} Algorithms',
                 fontsize=13, y=1.02)

    path = os.path.join(save_dir, f'boxplot_{metric.lower()}.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")
    return path


# ── 4. Scalability Plot ───────────────────────────────────────────────────────

def plot_scalability(scalability_data: dict,
                     save_dir: str = 'results') -> str:
    """
    scalability_data = {
        algo_name: {n_obj: igd_value, ...}, ...
    }
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for algo, data in scalability_data.items():
        objectives = sorted(data.keys())
        igd_vals   = [data[n] for n in objectives]
        ax.plot(objectives, igd_vals,
                color=COLORS.get(algo, '#333333'),
                linestyle=LINE_STYLES.get(algo, '-'),
                marker=MARKERS.get(algo, 'o'),
                markersize=6,
                linewidth=1.5,
                label=algo)

    ax.set_xlabel('Number of Objectives', fontsize=12)
    ax.set_ylabel('IGD (lower is better)', fontsize=12)
    ax.set_title('Scalability Analysis — IGD vs Number of Objectives', fontsize=13)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.set_xticks(sorted(list(scalability_data.values())[0].keys()))

    path = os.path.join(save_dir, 'scalability_analysis.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")
    return path


# ── 5. RL Parameter Adaptation History ───────────────────────────────────────

def plot_rl_parameters(history: dict,
                       problem_name: str,
                       save_dir: str = 'results') -> str:
    """
    Show how RL controller adapted w, c1, c2 during optimization.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)

    params = [('w',  'Inertia Weight (w)',    axes[0], '#E74C3C'),
              ('c1', 'Cognitive Coeff (c₁)',  axes[1], '#3498DB'),
              ('c2', 'Social Coeff (c₂)',     axes[2], '#2ECC71')]

    for key, label, ax, color in params:
        if key in history and len(history[key]) > 0:
            iters = np.arange(1, len(history[key]) + 1)
            vals  = np.array(history[key])
            ax.plot(iters, vals, color=color, linewidth=1, alpha=0.35,
                    label='Per-iteration')
            # Rolling average
            window = max(1, len(vals) // 20)
            rolled = np.convolve(vals, np.ones(window)/window, mode='valid')
            ax.plot(np.arange(window, len(vals)+1), rolled,
                    color=color, linewidth=2.2, label='Rolling avg')
            ax.legend(fontsize=8, loc='upper right', framealpha=0.9)
        ax.set_ylabel(label, fontsize=10, color=color)
        ax.tick_params(axis='y', labelcolor=color)
        ax.set_ylim(bottom=0)

    axes[-1].set_xlabel('Iteration', fontsize=11)
    fig.suptitle(f'RL Controller — Parameter Adaptation on {problem_name}',
                 fontsize=12, y=1.01)

    path = os.path.join(save_dir, f'rl_params_{problem_name.lower()}.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")
    return path


# ── 6. Mutation Strategy Usage ────────────────────────────────────────────────

def plot_mutation_usage(history: dict,
                        problem_name: str,
                        save_dir: str = 'results') -> str:
    """Pie chart showing how much each mutation strategy was used."""

    if 'mutation_strategy' not in history or not history['mutation_strategy']:
        return ''

    strategies = np.array(history['mutation_strategy'])
    labels     = ['Gaussian\nPerturbation',
                  'Archive-Guided\nCrossover',
                  'Dimensional\nPerturbation']
    counts     = [(strategies == i).sum() for i in range(3)]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.pie(counts,
           labels=labels,
           colors=['#FF6B6B', '#4ECDC4', '#45B7D1'],
           autopct='%1.1f%%',
           startangle=90,
           wedgeprops=dict(linewidth=1, edgecolor='white'))

    ax.set_title(f'Mutation Strategy Usage — {problem_name}', fontsize=12)

    path = os.path.join(save_dir, f'mutation_usage_{problem_name.lower()}.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")
    return path


# ── 7. Summary Bar Chart ──────────────────────────────────────────────────────

def plot_summary_bars(df: pd.DataFrame,
                      metric: str = 'IGD_mean',
                      save_dir: str = 'results') -> str:
    """Bar chart comparing algorithms across all problems."""

    algos    = df['Algorithm'].unique()
    problems = df['Problem'].unique()
    n_algos  = len(algos)
    n_probs  = len(problems)

    x      = np.arange(n_probs)
    width  = 0.8 / n_algos
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']

    fig, ax = plt.subplots(figsize=(max(10, n_probs * 1.5), 5))

    for i, algo in enumerate(algos):
        vals = []
        for prob in problems:
            subset = df[(df['Algorithm'] == algo) & (df['Problem'] == prob)]
            vals.append(float(subset[metric].values[0]) if len(subset) > 0 else 0)

        ax.bar(x + i * width, vals,
               width=width * 0.9,
               label=algo,
               color=colors[i % len(colors)],
               edgecolor='black',
               linewidth=0.5)

    ax.set_xticks(x + width * (n_algos - 1) / 2)
    ax.set_xticklabels(problems, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel(metric.replace('_', ' '), fontsize=11)
    ax.set_title(f'Algorithm Comparison — {metric}', fontsize=13)
    ax.legend(fontsize=9, framealpha=0.9)

    path = os.path.join(save_dir, f'bar_comparison_{metric.lower().replace("_","")}.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ Saved: {path}")
    return path


# ── Generate All Plots ────────────────────────────────────────────────────────

def generate_all_plots(df: pd.DataFrame,
                       single_run_results: dict,
                       save_dir: str = 'results'):
    """
    Master function — generates all plots from experiment results.

    Parameters
    ----------
    df                 : full results DataFrame from run_all_experiments()
    single_run_results : {problem_name: {algo_name: result_dict}}
                         one run results for plotting Pareto fronts etc.
    save_dir           : output directory
    """
    os.makedirs(save_dir, exist_ok=True)
    print("\nGenerating plots...")

    # 1. Box plots
    for metric in ['IGD', 'HV', 'Spacing']:
        try:
            plot_boxplots(df, metric=metric, save_dir=save_dir)
        except Exception as e:
            print(f"  Warning: box plot {metric} failed: {e}")

    # 2. Summary bars
    for metric in ['IGD_mean', 'HV_mean']:
        try:
            plot_summary_bars(df, metric=metric, save_dir=save_dir)
        except Exception as e:
            print(f"  Warning: bar chart {metric} failed: {e}")

    # 3. Per-problem detailed plots
    for prob_name, algo_results in single_run_results.items():

        # Pareto fronts (2-obj only)
        F_map  = {a: r['F'] for a, r in algo_results.items()}
        n_obj  = list(algo_results.values())[0]['F'].shape[1] if algo_results else 2
        if n_obj == 2:
            try:
                from .metrics import get_true_pareto
                true_pf = get_true_pareto(prob_name.lower().split('_')[0], 2)
                plot_pareto_fronts(F_map, prob_name,
                                   true_pf=true_pf, save_dir=save_dir)
            except Exception as e:
                print(f"  Warning: Pareto front {prob_name} failed: {e}")

        # Convergence curve for AI-HMOPSO
        if 'AI-HMOPSO' in algo_results:
            hist = algo_results['AI-HMOPSO'].get('history', {})
            if hist.get('hv'):
                try:
                    hv_histories = {'AI-HMOPSO': hist['hv']}
                    if 'Classical MOPSO' in algo_results:
                        cmhist = algo_results['Classical MOPSO'].get('history', {})
                        if cmhist.get('hv'):
                            hv_histories['Classical MOPSO'] = cmhist['hv']
                    plot_convergence(hv_histories, prob_name,
                                     metric='hv', save_dir=save_dir)
                except Exception as e:
                    print(f"  Warning: convergence plot {prob_name} failed: {e}")

            # RL parameter adaptation
            if hist.get('w'):
                try:
                    plot_rl_parameters(hist, prob_name, save_dir=save_dir)
                    plot_mutation_usage(hist, prob_name, save_dir=save_dir)
                except Exception as e:
                    print(f"  Warning: RL param plot {prob_name} failed: {e}")

    print(f"\n✓ All plots saved to: {save_dir}/")
