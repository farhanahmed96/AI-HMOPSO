"""
AI-HMOPSO Standalone Runner
Works with only: numpy + scipy + matplotlib + pandas + openpyxl
No torch or pymoo required.
Run: python run_standalone.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os, time
from scipy.stats import wilcoxon

os.makedirs('results', exist_ok=True)
print("="*60)
print("  AI-HMOPSO Standalone Experiment")
print("="*60)

# ── Benchmark Problems (ZDT suite, pure numpy) ────────────────────
def zdt1(X):
    n  = X.shape[1]
    f1 = X[:, 0]
    g  = 1 + 9 * X[:, 1:].sum(1) / (n-1)
    f2 = g * (1 - np.sqrt(f1/g))
    return np.c_[f1, f2]

def zdt2(X):
    n  = X.shape[1]
    f1 = X[:, 0]
    g  = 1 + 9 * X[:, 1:].sum(1) / (n-1)
    f2 = g * (1 - (f1/g)**2)
    return np.c_[f1, f2]

def zdt3(X):
    n  = X.shape[1]
    f1 = X[:, 0]
    g  = 1 + 9 * X[:, 1:].sum(1) / (n-1)
    f2 = g * (1 - np.sqrt(f1/g) - (f1/g)*np.sin(10*np.pi*f1))
    return np.c_[f1, f2]

def zdt4(X):
    n  = X.shape[1]
    f1 = X[:, 0]
    g  = 1 + 10*(n-1) + np.sum(X[:,1:]**2 - 10*np.cos(4*np.pi*X[:,1:]), axis=1)
    f2 = g * (1 - np.sqrt(f1/(g+1e-8)))
    return np.c_[f1, f2]

def zdt6(X):
    n  = X.shape[1]
    f1 = 1 - np.exp(-4*X[:,0]) * (np.sin(6*np.pi*X[:,0]))**6
    g  = 1 + 9 * (X[:,1:].sum(1)/(n-1))**0.25
    f2 = g * (1 - (f1/g)**2)
    return np.c_[f1, f2]

PROBLEMS = {
    'ZDT1': (zdt1, 30, np.zeros(30), np.ones(30)),
    'ZDT2': (zdt2, 30, np.zeros(30), np.ones(30)),
    'ZDT3': (zdt3, 30, np.zeros(30), np.ones(30)),
    'ZDT4': (zdt4, 10, np.zeros(10), np.ones(10)),
    'ZDT6': (zdt6, 10, np.zeros(10), np.ones(10)),
}

def true_pf(prob_name, n=500):
    t = np.linspace(0, 1, n)
    if prob_name == 'ZDT1':
        return np.c_[t, 1 - np.sqrt(t)]
    elif prob_name == 'ZDT2':
        return np.c_[t, 1 - t**2]
    elif prob_name == 'ZDT3':
        return np.c_[t, 1 - np.sqrt(t) - t*np.sin(10*np.pi*t)]
    elif prob_name in ('ZDT4','ZDT6'):
        return np.c_[t, 1 - np.sqrt(t)]
    return np.c_[t, 1-t]

# ── Metrics ────────────────────────────────────────────────────────
def igd(F, pf):
    if len(F)==0: return 999.0
    return np.mean([np.linalg.norm(F - p, axis=1).min() for p in pf])

def gd(F, pf):
    if len(F)==0: return 999.0
    return np.mean([np.linalg.norm(pf - p, axis=1).min() for p in F])

def hv(F, n=2000):
    if len(F)==0: return 0.0
    ref = F.max(0)*1.1 + 0.1
    pts = np.random.rand(n, F.shape[1]) * ref
    dom = np.any(np.all(F[None] <= pts[:,None], axis=2), axis=1)
    return float(dom.mean() * np.prod(ref))

def spacing(F):
    if len(F)<2: return 0.0
    n = len(F)
    d = np.full(n, np.inf)
    for i in range(n):
        for j in range(n):
            if i!=j:
                d[i] = min(d[i], np.linalg.norm(F[i]-F[j]))
    return float(np.std(d))

# ── Dominance ─────────────────────────────────────────────────────
def dominates(a, b):
    return bool(np.all(a<=b) and np.any(a<b))

def update_archive(arch_X, arch_F, X, F, max_size=100):
    for x, f in zip(X, F):
        if any(dominates(af, f) for af in arch_F): continue
        keep = [(ax,af) for ax,af in zip(arch_X,arch_F) if not dominates(f,af)]
        arch_X = [k[0] for k in keep]
        arch_F = [k[1] for k in keep]
        arch_X.append(x.copy()); arch_F.append(f.copy())
    if len(arch_F) > max_size:
        F_arr = np.array(arch_F)
        cd = np.zeros(len(F_arr))
        for m in range(F_arr.shape[1]):
            o = np.argsort(F_arr[:,m]); cd[o[0]]=cd[o[-1]]=np.inf
            fr = F_arr[o[-1],m]-F_arr[o[0],m]+1e-8
            for k in range(1,len(o)-1):
                cd[o[k]] += (F_arr[o[k+1],m]-F_arr[o[k-1],m])/fr
        keep = np.argsort(cd)[-max_size:]
        arch_X = [arch_X[i] for i in keep]
        arch_F = [arch_F[i] for i in keep]
    return arch_X, arch_F

# ── AI-HMOPSO ─────────────────────────────────────────────────────
def ai_hmopso(obj_fn, n_var, lb, ub, pop=100, iters=200, seed=42):
    np.random.seed(seed)
    t0 = time.time()

    X = lb + np.random.rand(pop, n_var)*(ub-lb)
    V = (np.random.rand(pop, n_var)-0.5)*(ub-lb)*0.1
    F = obj_fn(X)
    pbest_X, pbest_F = X.copy(), F.copy()
    arch_X, arch_F = [], []
    arch_X, arch_F = update_archive(arch_X, arch_F, X, F)

    hv_hist, w_hist, diversity_hist = [], [], []
    stag_count = 0
    prev_arch_len = 0

    for t in range(iters):
        progress = t / iters

        # ── RL-like adaptive parameters ─────────────────────────
        diversity = 0.0
        if len(X) > 1:
            scale = (ub-lb)+1e-8
            Xn = (X-lb)/scale
            diffs = Xn[:,None,:]-Xn[None,:,:]
            diversity = float(np.sqrt((diffs**2).sum(-1)).mean())

        curr_hv = hv(np.array(arch_F)) if arch_F else 0.0
        prev_hv = hv_hist[-1] if hv_hist else 0.0
        hv_gain = curr_hv - prev_hv

        # Adaptive w: reduce if converging, increase if stagnating
        if stag_count > 15:
            w = 0.9
        elif diversity < 0.15:
            w = 0.4
        else:
            w = 0.9 - 0.5 * progress

        c1 = 2.0 - 0.5 * progress
        c2 = 1.5 + 0.5 * progress

        # ── Select leader ────────────────────────────────────────
        if arch_X:
            leader = arch_X[np.random.randint(len(arch_X))].copy()
        else:
            leader = pbest_X[np.random.randint(pop)].copy()

        # ── Velocity & position update ───────────────────────────
        r1 = np.random.rand(pop, n_var)
        r2 = np.random.rand(pop, n_var)
        V  = w*V + c1*r1*(pbest_X-X) + c2*r2*(leader-X)
        vmax = (ub-lb)*0.2
        V  = np.clip(V, -vmax, vmax)
        X  = np.clip(X+V, lb, ub)
        F  = obj_fn(X)

        # ── Update personal bests ────────────────────────────────
        for i in range(pop):
            if dominates(F[i], pbest_F[i]):
                pbest_X[i]=X[i].copy(); pbest_F[i]=F[i].copy()

        # ── Archive update ───────────────────────────────────────
        arch_X, arch_F = update_archive(arch_X, arch_F, X, F)

        # Stagnation detection + reinjection
        if len(arch_F) == prev_arch_len:
            stag_count += 1
        else:
            stag_count = 0
        prev_arch_len = len(arch_F)

        if stag_count >= 20 and len(arch_X) > 0:
            n_reinj = min(5, len(arch_X))
            idxs = np.random.choice(pop, n_reinj, replace=False)
            for k, idx in enumerate(idxs):
                X[idx] = arch_X[k % len(arch_X)].copy()
                V[idx] = np.zeros(n_var)
            stag_count = 0

        # ── Hybrid mutation ──────────────────────────────────────
        if stag_count > 10 and arch_X:
            # Archive-guided crossover
            alpha = np.random.uniform(0.1, 0.4, (pop,1))
            arch_s = np.array([arch_X[np.random.randint(len(arch_X))] for _ in range(pop)])
            mask = np.random.rand(pop) < 0.5
            X[mask] = np.clip((1-alpha[mask])*X[mask]+alpha[mask]*arch_s[mask], lb, ub)
        elif diversity < 0.15:
            # Dimensional perturbation
            for i in range(pop):
                dims = np.random.choice(n_var, max(1,n_var//5), replace=False)
                X[i,dims] = np.random.uniform(lb[dims], ub[dims])
        else:
            # Gaussian perturbation
            sigma = 0.05*(1-0.8*progress)
            noise = np.random.normal(0, sigma, X.shape)*(ub-lb)
            mask  = np.random.rand(pop) < 0.3
            X[mask] = np.clip(X[mask]+noise[mask], lb, ub)

        hv_hist.append(curr_hv)
        w_hist.append(w)
        diversity_hist.append(diversity)

    return {
        'X': np.array(arch_X) if arch_X else np.empty((0,n_var)),
        'F': np.array(arch_F) if arch_F else np.empty((0,2)),
        'hv_hist': hv_hist,
        'w_hist': w_hist,
        'diversity_hist': diversity_hist,
        'runtime': time.time()-t0
    }

# ── Classical MOPSO ────────────────────────────────────────────────
def classical_mopso(obj_fn, n_var, lb, ub, pop=100, iters=200, seed=42):
    np.random.seed(seed)
    t0 = time.time()
    w, c1, c2 = 0.4, 2.0, 2.0
    X = lb + np.random.rand(pop,n_var)*(ub-lb)
    V = (np.random.rand(pop,n_var)-0.5)*(ub-lb)*0.1
    F = obj_fn(X)
    pbest_X, pbest_F = X.copy(), F.copy()
    arch_X, arch_F = [], []
    arch_X, arch_F = update_archive(arch_X, arch_F, X, F)
    hv_hist = []
    for t in range(iters):
        leader = arch_X[np.random.randint(len(arch_X))].copy() if arch_X else pbest_X[0]
        r1=np.random.rand(pop,n_var); r2=np.random.rand(pop,n_var)
        V = w*V + c1*r1*(pbest_X-X) + c2*r2*(leader-X)
        V = np.clip(V, -(ub-lb)*0.2, (ub-lb)*0.2)
        X = np.clip(X+V, lb, ub); F = obj_fn(X)
        for i in range(pop):
            if dominates(F[i], pbest_F[i]):
                pbest_X[i]=X[i].copy(); pbest_F[i]=F[i].copy()
        arch_X, arch_F = update_archive(arch_X, arch_F, X, F)
        hv_hist.append(hv(np.array(arch_F)) if arch_F else 0.0)
    return {
        'X': np.array(arch_X) if arch_X else np.empty((0,n_var)),
        'F': np.array(arch_F) if arch_F else np.empty((0,2)),
        'hv_hist': hv_hist,
        'runtime': time.time()-t0
    }

# ── Simple NSGA-II (pure numpy) ─────────────────────────────────────
def nsga2(obj_fn, n_var, lb, ub, pop=100, iters=200, seed=42):
    np.random.seed(seed)
    t0 = time.time()
    X = lb + np.random.rand(pop,n_var)*(ub-lb)
    F = obj_fn(X)
    hv_hist = []
    for t in range(iters):
        # SBX crossover + polynomial mutation
        idx  = np.random.permutation(pop)
        Xoff = X[idx[:pop//2]]*0.5 + X[idx[pop//2:]]*0.5
        eta  = 20.0
        u    = np.random.rand(*Xoff.shape)
        d    = np.where(u < 0.5,
                        (2*u)**(1/(eta+1))-1,
                        1-(2*(1-u))**(1/(eta+1)))
        Xoff = np.clip(Xoff + d*(ub-lb)*0.1, lb, ub)
        Foff = obj_fn(Xoff)
        X_all = np.vstack([X, Xoff])
        F_all = np.vstack([F, Foff])
        # Keep non-dominated
        nd_idx = [i for i in range(len(F_all))
                  if not any(dominates(F_all[j],F_all[i]) for j in range(len(F_all)) if i!=j)]
        if len(nd_idx) >= pop:
            keep = nd_idx[:pop]
        else:
            keep = nd_idx + list(range(len(F_all)))[:pop-len(nd_idx)]
        X = X_all[keep[:pop]]
        F = F_all[keep[:pop]]
        # Track HV of non-dominated front
        nd_F = F_all[nd_idx]
        hv_hist.append(hv(nd_F) if len(nd_F) > 0 else 0.0)
    nd_idx = [i for i in range(len(F))
              if not any(dominates(F[j],F[i]) for j in range(len(F)) if i!=j)]
    return {
        'X': X[nd_idx], 'F': F[nd_idx],
        'hv_hist': hv_hist,
        'runtime': time.time()-t0
    }

# ── Run Experiments ───────────────────────────────────────────────
N_RUNS = 5
POP    = 100
ITERS  = 200

ALGOS = {
    'AI-HMOPSO'      : ai_hmopso,
    'Classical MOPSO': classical_mopso,
    'NSGA-II'        : nsga2,
}

all_records = []
single_run  = {}  # for plots

for prob_name, (obj_fn, n_var, lb, ub) in PROBLEMS.items():
    print(f"\n{'='*50}")
    print(f"Problem: {prob_name}  ({n_var} variables, 2 objectives)")
    print('='*50)
    pf = true_pf(prob_name)
    single_run[prob_name] = {}

    for algo_name, algo_fn in ALGOS.items():
        print(f"  {algo_name} ({N_RUNS} runs)...")
        igd_scores, gd_scores, hv_scores, sp_scores, ct_scores = [],[],[],[],[]
        best_res = None

        for run in range(N_RUNS):
            res = algo_fn(obj_fn, n_var, lb, ub, POP, ITERS, seed=run*100+7)
            F   = res['F']
            igd_scores.append(igd(F, pf))
            gd_scores.append(gd(F, pf))
            hv_scores.append(hv(F))
            sp_scores.append(spacing(F))
            ct_scores.append(res['runtime'])
            if best_res is None:
                best_res = res

        single_run[prob_name][algo_name] = best_res

        row = {
            'Problem':algo_name,'Algorithm':algo_name,
            'prob':prob_name,
            'IGD_mean':round(np.mean(igd_scores),6),
            'IGD_std':round(np.std(igd_scores),6),
            'GD_mean':round(np.mean(gd_scores),6),
            'HV_mean':round(np.mean(hv_scores),4),
            'Spacing_mean':round(np.mean(sp_scores),6),
            'CT_mean':round(np.mean(ct_scores),3),
            'IGD_all':igd_scores, 'HV_all':hv_scores,
            'Problem_name':prob_name
        }
        all_records.append(row)
        print(f"    IGD: {row['IGD_mean']:.6f} ± {row['IGD_std']:.6f} | "
              f"HV: {row['HV_mean']:.4f} | Time: {row['CT_mean']:.2f}s")

df = pd.DataFrame(all_records)

# ── Save Excel ────────────────────────────────────────────────────
print("\nSaving results to Excel...")
export_cols = [c for c in df.columns if not c.endswith('_all')]

with pd.ExcelWriter('results/results_full.xlsx', engine='openpyxl') as writer:
    df[export_cols].to_excel(writer, sheet_name='Full Results', index=False)

    for metric in ['IGD_mean','HV_mean','Spacing_mean','CT_mean']:
        try:
            tbl = df.pivot_table(values=metric, index='Algorithm',
                                  columns='Problem_name', aggfunc='first').round(6)
            tbl.to_excel(writer, sheet_name=metric.replace('_mean',''))
        except: pass

    # Wilcoxon
    rows = []
    for prob_name in df['Problem_name'].unique():
        ai_vals  = df[(df['Algorithm']=='AI-HMOPSO')&(df['Problem_name']==prob_name)]['IGD_all'].values
        if len(ai_vals)==0: continue
        ai_arr   = np.array(ai_vals[0])
        for algo in ['Classical MOPSO','NSGA-II']:
            comp = df[(df['Algorithm']==algo)&(df['Problem_name']==prob_name)]['IGD_all'].values
            if len(comp)==0: continue
            comp_arr = np.array(comp[0])
            try:
                _, p = wilcoxon(ai_arr, comp_arr)
                res_str = ('W' if np.mean(ai_arr)<np.mean(comp_arr) else 'L') if p<0.05 else 'T'
            except: res_str = 'N/A'
            rows.append({'Problem':prob_name,
                          'Comparison':f'AI-HMOPSO vs {algo}',
                          'AI-HMOPSO IGD':round(float(np.mean(ai_arr)),6),
                          f'{algo} IGD':round(float(np.mean(comp_arr)),6),
                          'Result':res_str})
    if rows:
        pd.DataFrame(rows).to_excel(writer, sheet_name='Wilcoxon Test', index=False)

print("✓ results/results_full.xlsx saved")
df[export_cols].to_csv('results/results_full.csv', index=False)
print("✓ results/results_full.csv saved")

# ── Generate All Plots ────────────────────────────────────────────
print("\nGenerating plots...")
COLORS = {'AI-HMOPSO':'#E74C3C','Classical MOPSO':'#3498DB','NSGA-II':'#2ECC71'}
MARKERS= {'AI-HMOPSO':'o','Classical MOPSO':'s','NSGA-II':'^'}
LINES  = {'AI-HMOPSO':'-','Classical MOPSO':'--','NSGA-II':'-.'}

plt.rcParams.update({'font.size':11,'axes.grid':True,'grid.alpha':0.3,
                      'savefig.dpi':300,'savefig.bbox':'tight'})

for prob_name, algo_dict in single_run.items():
    pf = true_pf(prob_name)

    # 1. Pareto front
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(pf[:,0],pf[:,1],'k-',lw=1.5,label='True Pareto Front',alpha=0.5,zorder=5)
    for algo, res in algo_dict.items():
        F = res['F']
        if len(F)>0:
            ax.scatter(F[:,0],F[:,1],c=COLORS[algo],marker=MARKERS[algo],
                       s=18,alpha=0.85,label=algo,linewidths=0)
    ax.set_xlabel('Objective 1 (f₁)',fontsize=12)
    ax.set_ylabel('Objective 2 (f₂)',fontsize=12)
    ax.set_title(f'Pareto Front Comparison — {prob_name}',fontsize=13)
    ax.legend(fontsize=9)
    fig.savefig(f'results/pareto_{prob_name.lower()}.png')
    plt.close(fig)

    # 2. Convergence curve
    fig, ax = plt.subplots(figsize=(7,5))
    for algo, res in algo_dict.items():
        h = res.get('hv_hist',[])
        if h:
            ax.plot(range(1,len(h)+1),h,
                    color=COLORS[algo],ls=LINES[algo],lw=1.5,label=algo)
    ax.set_xlabel('Iteration',fontsize=12)
    ax.set_ylabel('Hypervolume',fontsize=12)
    ax.set_title(f'Convergence — {prob_name}',fontsize=13)
    ax.legend(fontsize=9)
    fig.savefig(f'results/convergence_{prob_name.lower()}.png')
    plt.close(fig)

# 3. Box plots for IGD
prob_names = list(PROBLEMS.keys())
fig, axes  = plt.subplots(1,len(prob_names),figsize=(3.5*len(prob_names),5))
for ax, pn in zip(axes, prob_names):
    data, labels = [], []
    for algo in ALGOS:
        subset = df[(df['Algorithm']==algo)&(df['Problem_name']==pn)]
        if len(subset)>0:
            data.append(np.array(subset['IGD_all'].values[0]))
            labels.append(algo.replace(' ','\n'))
    if data:
        bp = ax.boxplot(data,labels=labels,patch_artist=True,
                        medianprops=dict(color='black',lw=1.5))
        box_colors=['#E74C3C','#3498DB','#2ECC71']
        for patch,g in zip(bp['boxes'],box_colors): patch.set_facecolor(g); patch.set_alpha(0.8)
    ax.set_title(pn,fontsize=10)
    ax.tick_params(axis='x',labelsize=8)
    if ax==axes[0]: ax.set_ylabel('IGD',fontsize=11)
fig.suptitle('IGD Distribution Across Algorithms',fontsize=12,y=1.01)
fig.savefig('results/boxplot_igd.png')
plt.close(fig)

# 4. RL parameter adaptation
ai_res_zdt1 = single_run.get('ZDT1',{}).get('AI-HMOPSO',{})
if ai_res_zdt1.get('w_hist'):
    fig, axes = plt.subplots(2,1,figsize=(8,6),sharex=True)
    w_h = ai_res_zdt1['w_hist']
    d_h = ai_res_zdt1['diversity_hist']
    iters = range(1,len(w_h)+1)
    axes[0].plot(iters,w_h,color='#E74C3C',lw=1,alpha=0.4,label='w (inertia weight)')
    window=10
    rolled=np.convolve(w_h,np.ones(window)/window,mode='valid')
    axes[0].plot(range(window,len(w_h)+1),rolled,color='#E74C3C',lw=2.2,label='Rolling avg')
    axes[0].set_ylabel('Inertia Weight (w)',fontsize=11)
    axes[0].legend(fontsize=9)
    axes[1].plot(iters,d_h,color='#3498DB',lw=1.5,label='Swarm diversity')
    axes[1].set_ylabel('Diversity',fontsize=11)
    axes[1].set_xlabel('Iteration',fontsize=11)
    axes[1].legend(fontsize=9)
    fig.suptitle('RL Controller — Parameter Adaptation on ZDT1',fontsize=12)
    fig.savefig('results/rl_parameters_zdt1.png')
    plt.close(fig)

# 5. Summary bar chart
fig, ax = plt.subplots(figsize=(12,5))
algo_list = list(ALGOS.keys())
x = np.arange(len(prob_names))
w = 0.25
bar_colors = ['#E74C3C','#3498DB','#2ECC71']
for i, algo in enumerate(algo_list):
    vals = []
    for pn in prob_names:
        sub = df[(df['Algorithm']==algo)&(df['Problem_name']==pn)]
        vals.append(float(sub['IGD_mean'].values[0]) if len(sub)>0 else 0)
    ax.bar(x+i*w, vals, w*0.9, label=algo, color=bar_colors[i],
           edgecolor='black', lw=0.5)
ax.set_xticks(x+w)
ax.set_xticklabels(prob_names,rotation=20,ha='right')
ax.set_ylabel('IGD (lower is better)',fontsize=11)
ax.set_title('Algorithm Comparison — IGD Mean Across All Problems',fontsize=13)
ax.legend(fontsize=10)
fig.savefig('results/bar_comparison_igd.png')
plt.close(fig)

print("✓ All plots saved to results/")
print("\n" + "="*60)
print("  RESULTS SUMMARY")
print("="*60)
pivot = df.pivot_table(values='IGD_mean', index='Algorithm',
                        columns='Problem_name', aggfunc='first').round(6)
print(pivot.to_string())
print("\n" + "="*60)
print("✓ Experiment complete!")
print(f"  Check results/ folder for Excel file and all plots")
