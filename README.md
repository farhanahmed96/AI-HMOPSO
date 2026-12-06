# AI-HMOPSO — AI-Based Hybrid Multi-Objective PSO
## Master's Thesis Research Project

---

## Project Purpose

**AI-HMOPSO** is an *AI-Based Hybrid Multi-Objective Particle Swarm Optimizer* developed
as a master's thesis project. Its goal is to solve multi-objective optimization problems
— where several conflicting objectives must be optimized at once — more effectively than
classical methods by embedding machine-learning components inside the PSO search loop.

Standard MOPSO relies on fixed, hand-tuned parameters and a single search behavior, which
limits convergence and diversity on hard problems. AI-HMOPSO addresses this with three
AI-driven enhancements:

- **Reinforcement-learning parameter control** — a controller adapts the inertia weight
  `w` and the cognitive/social coefficients `c1`, `c2` on the fly based on swarm state
  (diversity, stagnation, hypervolume gain) instead of using fixed values.
- **Neural-network archive management** — a learned model helps maintain a high-quality,
  well-spread archive of non-dominated solutions.
- **Hybrid mutation engine** — the search switches between Gaussian perturbation,
  archive-guided crossover, and dimensional perturbation depending on the current state,
  balancing exploration and exploitation.

The project then **benchmarks AI-HMOPSO against established baselines** (Classical MOPSO,
NSGA-II, SPEA2) across the ZDT and DTLZ test suites, measuring convergence and diversity
with standard metrics (IGD, GD, Hypervolume, Spacing, runtime) and producing
thesis-quality figures and Excel/CSV result tables.

---

## Project Structure

```
ai_hmopso_project/
├── requirements.txt          ← Install dependencies from here
├── run_experiments.py        ← MAIN FILE — full framework (needs torch + pymoo)
├── run_standalone.py         ← Lightweight runner (numpy/scipy/matplotlib only)
├── results/                  ← Auto-created, all output goes here
└── src/
    ├── ai_hmopso.py          ← Main AI-HMOPSO algorithm
    ├── rl_controller.py      ← Reinforcement Learning parameter tuner
    ├── archive_manager.py    ← Neural network archive management
    ├── mutation_engine.py    ← Hybrid mutation strategies
    ├── many_obj_handler.py   ← Many-objective (4+) handler
    ├── classical_mopso.py    ← Classical MOPSO baseline
    ├── metrics.py            ← IGD, GD, HV, Spacing, CT
    ├── experiments.py        ← Full experiment runner
    └── visualization.py      ← All plots and charts
```

---

## Step 1 — Install Dependencies

```bash
pip install -r requirements.txt
```

If pip gives errors try:
```bash
pip install numpy scipy pymoo torch matplotlib pandas openpyxl seaborn tqdm
```

---

## Step 2 — Run the Project

There are two entry points:

- **`run_experiments.py`** — the full framework with the RL controller, neural-network
  archive, and the NSGA-II / SPEA2 baselines (requires `torch` and `pymoo`).
- **`run_standalone.py`** — a self-contained runner that needs only
  `numpy + scipy + matplotlib + pandas + openpyxl` (no `torch`/`pymoo`). Use this if the
  full dependencies are hard to install. It runs AI-HMOPSO, Classical MOPSO, and a pure-numpy
  NSGA-II over the full ZDT suite and writes all results and colored plots to `results/`:
  ```bash
  python run_standalone.py
  ```

### Quick test first (2 minutes):
```bash
python run_experiments.py --quick
```

### Demo on ZDT1 only — see all plots (5 minutes):
```bash
python run_experiments.py --demo
```

### Run one specific problem:
```bash
python run_experiments.py --problem ZDT1
python run_experiments.py --problem ZDT4
python run_experiments.py --problem DTLZ2_3obj
python run_experiments.py --problem DTLZ2_5obj
```

### Full experiment (all problems, 5 runs each):
```bash
python run_experiments.py --runs 5 --iters 200
```

### Full thesis-level experiment (30 runs — takes hours):
```bash
python run_experiments.py --runs 30 --iters 500
```

---

## Step 3 — View Results

After running, open the `results/` folder:

| File | What it contains |
|---|---|
| `results_full.xlsx` | All metrics in Excel with 6 sheets |
| `results_full.csv` | CSV backup of all results |
| `pareto_zdt1.png` | Pareto front comparison plot |
| `convergence_zdt1_hv.png` | Convergence curves |
| `boxplot_igd.png` | Box plots showing consistency |
| `bar_comparison_igdmean.png` | Bar chart summary |
| `rl_params_zdt1.png` | How RL adapted w, c1, c2 |
| `mutation_usage_zdt1.png` | Which mutation strategy was used |

---

## Available Problems

**ZDT Suite (2 objectives):**
- ZDT1, ZDT2, ZDT3, ZDT4, ZDT6

**DTLZ Suite (many objectives):**
- DTLZ1_3obj, DTLZ2_3obj, DTLZ2_5obj
- DTLZ3_3obj, DTLZ4_3obj, DTLZ7_3obj

---

## Algorithms Compared

| Algorithm | Type |
|---|---|
| **AI-HMOPSO** | Proposed — RL + NN archive + hybrid mutation |
| Classical MOPSO | Baseline MOPSO |
| NSGA-II | Standard evolutionary baseline |
| SPEA2 | Strength Pareto baseline |

---

## Metrics Computed

| Metric | Meaning | Better = |
|---|---|---|
| IGD | Inverted Generational Distance | Lower |
| GD | Generational Distance (convergence) | Lower |
| HV | Hypervolume (quality + diversity) | Higher |
| Spacing | Solution distribution uniformity | Lower |
| CT | Computational time (seconds) | Lower |

---

## Common Issues

**torch not found:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**pymoo error:**
```bash
pip install pymoo==0.6.1
```

**Memory error on large runs:**
Reduce population or iterations:
```bash
python run_experiments.py --pop 50 --iters 100
```

---

## Adding Your Own Problem

In `src/experiments.py`, add to `ALL_PROBLEMS`:
```python
'MyProblem': {'name': 'dtlz2', 'n_obj': 8, 'n_var': 17},
```

Then run:
```bash
python run_experiments.py --problem MyProblem
```

---

*Master's Thesis: AI-Based Multi-Objective Optimization Using PSO*
