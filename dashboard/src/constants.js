// Same colours as src/visualization.py, so the dashboard matches the PNG figures.
export const ALGO_COLORS = {
  'AI-HMOPSO': '#E74C3C',
  'Classical MOPSO': '#3498DB',
  'NSGA-II': '#2ECC71',
  'SPEA2': '#F39C12',
  'MOEA/D': '#9B59B6',
}
export const PROPOSED = 'AI-HMOPSO'

// Metrics written by src/experiments.py as <KEY>_mean / _std / _min / _max.
export const METRICS = [
  { key: 'IGD', label: 'IGD', lowerBetter: true, desc: 'Inverted Generational Distance — convergence + diversity' },
  { key: 'GD', label: 'GD', lowerBetter: true, desc: 'Generational Distance — convergence' },
  { key: 'HV', label: 'HV', lowerBetter: false, desc: 'Hypervolume — quality + spread' },
  { key: 'Spacing', label: 'Spacing', lowerBetter: true, desc: 'Spacing — uniformity of the front' },
  { key: 'CT', label: 'Time (s)', lowerBetter: true, desc: 'Computational time per run (seconds)' },
]
export const QUALITY_METRICS = METRICS.filter((m) => m.key !== 'CT')

export const color = (algo) => ALGO_COLORS[algo] || '#94a3b8'

// Readable number for values that range from 1e-6 to 1e+1.
export function fmt(v, digits = 4) {
  if (v === null || v === undefined || v === '' || Number.isNaN(v)) return '—'
  const n = Number(v)
  if (n === 0) return '0'
  const a = Math.abs(n)
  if (a < 1e-3 || a >= 1e5) return n.toExponential(2)
  return Number(n.toPrecision(digits)).toString()
}

// Spacing is reported as exactly 0 ± 0 when an algorithm returns fewer than 2 solutions
// (src/metrics.py compute_spacing). That is a failed run, not a perfect one, so treat it
// as "not available" everywhere (no ★, no win, not ranked).
export const degenerateSpacing = (row) => row?.Spacing_mean === 0 && row?.Spacing_std === 0

export const val = (row, key, stat = 'mean') =>
  key === 'Spacing' && degenerateSpacing(row) ? NaN : row?.[`${key}_${stat}`]

// Is `v` the best value among `values` for this metric (relative tolerance for float noise)?
export function isBest(v, values, lowerBetter) {
  const best = lowerBetter ? Math.min(...values) : Math.max(...values)
  return Math.abs(v - best) <= Math.max(1e-12, Math.abs(best) * 1e-9)
}

// Average rank (1 = best) of every algorithm on one metric across all problems.
// Ties share the mean of their ranks (standard Friedman-style ranking).
export function averageRanks(rows, metric) {
  const problems = [...new Set(rows.map((r) => r.Problem))]
  const sum = {}, count = {}
  problems.forEach((p) => {
    const group = rows.filter((r) => r.Problem === p && Number.isFinite(val(r, metric.key)))
    const sorted = [...group].sort((a, b) =>
      metric.lowerBetter ? val(a, metric.key) - val(b, metric.key) : val(b, metric.key) - val(a, metric.key))
    let i = 0
    while (i < sorted.length) {
      let j = i
      while (j + 1 < sorted.length && val(sorted[j + 1], metric.key) === val(sorted[i], metric.key)) j++
      const rank = (i + j + 2) / 2
      for (let k = i; k <= j; k++) {
        const a = sorted[k].Algorithm
        sum[a] = (sum[a] || 0) + rank
        count[a] = (count[a] || 0) + 1
      }
      i = j + 1
    }
  })
  return Object.keys(sum)
    .map((a) => ({ algorithm: a, rank: sum[a] / count[a], problems: count[a] }))
    .sort((x, y) => x.rank - y.rank)
}

// Which algorithm has the best mean on each problem for one metric.
export function winners(rows, metric) {
  const out = {}
  const problems = [...new Set(rows.map((r) => r.Problem))]
  problems.forEach((p) => {
    const group = rows.filter((r) => r.Problem === p && Number.isFinite(val(r, metric.key)))
    const values = group.map((r) => val(r, metric.key))
    out[p] = group.filter((r) => isBest(val(r, metric.key), values, metric.lowerBetter)).map((r) => r.Algorithm)
  })
  return out
}

export const timeAgo = (ms) => {
  const s = Math.round((Date.now() - ms) / 1000)
  if (s < 60) return `${s}s ago`
  if (s < 3600) return `${Math.round(s / 60)} min ago`
  if (s < 86400) return `${Math.round(s / 3600)} h ago`
  return `${Math.round(s / 86400)} d ago`
}
export const stamp = (ms) => new Date(ms).toLocaleString(undefined, {
  day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
})
