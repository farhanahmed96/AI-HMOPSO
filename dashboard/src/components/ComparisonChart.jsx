import { useEffect, useState } from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, ErrorBar,
} from 'recharts'
import { METRICS, color, fmt, val, isBest } from '../constants.js'

function Tip({ active, payload, meta }) {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  return (
    <div className="tip">
      <div className="algo-tag"><span className="dot" style={{ background: color(d.algorithm) }} />{d.algorithm}</div>
      <div>mean <b>{fmt(d.value, 6)}</b> ± {fmt(d.std, 4)}</div>
      <div className="dim">min {fmt(d.min, 5)} · max {fmt(d.max, 5)}</div>
      <div className="dim">{d.runs} runs · {meta.lowerBetter ? 'lower is better' : 'higher is better'}</div>
    </div>
  )
}

export default function ComparisonChart({ rows }) {
  const problems = [...new Set(rows.map((r) => r.Problem))]
  const [metric, setMetric] = useState('IGD')
  const [problem, setProblem] = useState(problems[0])
  const [log, setLog] = useState(false)
  useEffect(() => { if (!problems.includes(problem)) setProblem(problems[0]) }, [problems.join()])

  const meta = METRICS.find((m) => m.key === metric)
  const group = rows.filter((r) => r.Problem === problem)
  const values = group.map((r) => val(r, metric)).filter(Number.isFinite)
  const data = group.map((r) => ({
    algorithm: r.Algorithm,
    value: val(r, metric), std: val(r, metric, 'std') ?? 0,
    min: val(r, metric, 'min'), max: val(r, metric, 'max'), runs: r.n_runs,
    best: Number.isFinite(val(r, metric)) && isBest(val(r, metric), values, meta.lowerBetter),
  }))
  const canLog = data.every((d) => d.value > 0)

  return (
    <div>
      <div className="controls">
        <label>Metric
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {METRICS.map((m) => <option key={m.key} value={m.key}>{m.label} — {m.desc.split(' — ')[0]}</option>)}
          </select>
        </label>
        <label>Problem
          <select value={problem} onChange={(e) => setProblem(e.target.value)}>
            {problems.map((p) => <option key={p} value={p}>{p}</option>)}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={log && canLog} disabled={!canLog} onChange={(e) => setLog(e.target.checked)} />
          log scale
        </label>
        <span className="badge">{meta.lowerBetter ? '↓ lower is better' : '↑ higher is better'}</span>
      </div>

      <div className="glass panel">
        <ResponsiveContainer width="100%" height={360}>
          <BarChart data={data} margin={{ top: 16, right: 16, left: 8, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" vertical={false} />
            <XAxis dataKey="algorithm" tick={{ fill: '#a5b4c8', fontSize: 13 }} axisLine={false} tickLine={false} />
            <YAxis tick={{ fill: '#a5b4c8', fontSize: 12 }} axisLine={false} tickLine={false} width={70}
              scale={log && canLog ? 'log' : 'auto'} domain={log && canLog ? ['auto', 'auto'] : [0, 'auto']}
              allowDataOverflow tickFormatter={(v) => fmt(v, 3)} />
            <Tooltip content={<Tip meta={meta} />} cursor={{ fill: 'rgba(34,211,238,0.06)' }} />
            <Bar dataKey="value" radius={[8, 8, 0, 0]} isAnimationActive animationDuration={600}>
              {data.map((d) => (
                <Cell key={d.algorithm} fill={color(d.algorithm)} fillOpacity={d.best ? 1 : 0.55}
                  stroke={d.best ? '#e2fbff' : 'none'} strokeWidth={d.best ? 1.5 : 0} />
              ))}
              {!log && <ErrorBar dataKey="std" width={10} strokeWidth={1.5} stroke="#e2e8f0" direction="y" />}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="hint">Bars show the mean over {data[0]?.runs ?? '—'} runs; whiskers are ± 1 standard deviation. The best mean is drawn solid with an outline.</p>
      </div>
    </div>
  )
}
