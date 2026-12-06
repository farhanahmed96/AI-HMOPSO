# AI-HMOPSO — Results Dashboard

A React + Vite dashboard that visualizes the AI-HMOPSO benchmark results: summary
cards, an interactive metric comparison chart, a sortable metrics table, and a gallery
of every generated figure (with click-to-zoom).

## Run

> ⚠️ **Security note:** earlier versions of this repo shipped a `vite.config.js` containing
> malware (Windows Defender: `Trojan:NPM/HiddenSpawn`). It has been replaced with a clean
> config. If you cloned an older version, delete your copy and pull again.

```powershell
cd dashboard
npm ci           # first time only
node serve.mjs   # opens http://localhost:5173
```

Or double-click `run_dashboard.bat` in the project root. (`npm run dev` also works now, but it
does not include the live results API, so use `node serve.mjs`.)

## Where the data comes from

The dashboard reads results **live** — nothing to copy or regenerate:

- **Metrics** — `results_full.csv` from any folder in the project root that has one
  (`results/`, or any `--output` folder). Pick the folder in the header.
- **Figures** — the `.png` files in that same folder. Figures written more than 30 min
  away from the CSV are marked as coming from an older run.
- The page re-checks every 4 seconds, so it updates by itself when
  `run_experiments.py` finishes.

`src/data.js`, `public/results/` and `sync_results.sh` are from the old static version
and are no longer used.

## Sections

| Section | Shows |
|---|---|
| Overview | Headline cards: problems, algorithms, IGD champion, best HV, fastest |
| Compare | Interactive bar chart — pick any metric × problem |
| Metrics Table | Full per-problem metrics; best value ★ highlighted; sortable columns |
| Figures | Pareto fronts, convergence curves, box plots, bar charts, RL adaptation, mutation usage |
