#!/usr/bin/env bash
# Refresh the dashboard's data + figures from the latest experiment run.
# Run from the project root or from dashboard/ — paths are resolved relative to this script.
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

echo "Copying figures..."
mkdir -p "$HERE/public/results"
cp "$ROOT"/results/*.png "$HERE/public/results/"

echo "Regenerating data.js from results_full.csv..."
PY="$ROOT/venv/bin/python"
[ -x "$PY" ] || PY="python3"
"$PY" - "$ROOT" "$HERE" <<'PYEOF'
import pandas as pd, json, os, sys
root, here = sys.argv[1], sys.argv[2]
df = pd.read_csv(os.path.join(root, 'results', 'results_full.csv'))
metrics = [{
    'problem': r['Problem_name'], 'algorithm': r['Algorithm'],
    'IGD': round(float(r['IGD_mean']), 6), 'IGD_std': round(float(r['IGD_std']), 6),
    'GD': round(float(r['GD_mean']), 6), 'HV': round(float(r['HV_mean']), 4),
    'Spacing': round(float(r['Spacing_mean']), 6), 'CT': round(float(r['CT_mean']), 3),
} for _, r in df.iterrows()]

pngs = sorted(f for f in os.listdir(os.path.join(root, 'results')) if f.endswith('.png'))
def pretty(n):
    s = n.replace('.png', '').replace('_', ' ')
    return s.upper() if len(s) < 5 else s.title()
groups = {
    'Pareto Fronts': [f for f in pngs if f.startswith('pareto_')],
    'Convergence Curves': [f for f in pngs if f.startswith('convergence_')],
    'Box Plots': [f for f in pngs if f.startswith('boxplot_')],
    'Bar Comparisons': [f for f in pngs if f.startswith('bar_')],
    'RL Parameter Adaptation': [f for f in pngs if f.startswith('rl_')],
    'Mutation Strategy Usage': [f for f in pngs if f.startswith('mutation_')],
}
images = {g: [{'file': f'results/{f}', 'title': pretty(f)} for f in fs]
          for g, fs in groups.items() if fs}
with open(os.path.join(here, 'src', 'data.js'), 'w') as fh:
    fh.write("// AUTO-GENERATED from results/results_full.csv — do not edit by hand.\n")
    fh.write(f"export const metrics = {json.dumps(metrics, indent=2)};\n\n")
    fh.write(f"export const imageGroups = {json.dumps(images, indent=2)};\n")
print(f"  {len(metrics)} rows, {sum(len(v) for v in images.values())} images")
PYEOF

echo "Done. Run 'npm run dev' to view."
