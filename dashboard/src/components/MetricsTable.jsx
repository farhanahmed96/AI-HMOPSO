import { useMemo, useState } from 'react'
import { METRICS, PROPOSED, color, fmt, val, isBest } from '../constants.js'

export default function MetricsTable({ rows }) {
  const [sortKey, setSortKey] = useState('Problem')
  const [asc, setAsc] = useState(true)
  const [suite, setSuite] = useState('All')
  const [query, setQuery] = useState('')

  const bestOf = useMemo(() => {
    const map = {}
    ;[...new Set(rows.map((r) => r.Problem))].forEach((p) => {
      const g = rows.filter((r) => r.Problem === p)
      METRICS.forEach((m) => { map[`${p}|${m.key}`] = g.map((r) => val(r, m.key)).filter(Number.isFinite) })
    })
    return map
  }, [rows])

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    const arr = rows.filter((r) =>
      (suite === 'All' || String(r.Problem).startsWith(suite)) &&
      (!q || `${r.Problem} ${r.Algorithm}`.toLowerCase().includes(q)))
    const get = (r) => (sortKey === 'Problem' || sortKey === 'Algorithm' ? r[sortKey] : val(r, sortKey))
    return [...arr].sort((a, b) => {
      const av = get(a), bv = get(b)
      const c = typeof av === 'string' ? av.localeCompare(bv) || a.Algorithm.localeCompare(b.Algorithm) : av - bv
      return asc ? c : -c
    })
  }, [rows, sortKey, asc, suite, query])

  const onSort = (k) => { if (k === sortKey) setAsc(!asc); else { setSortKey(k); setAsc(true) } }
  const cols = [{ key: 'Problem', label: 'Problem' }, { key: 'Algorithm', label: 'Algorithm' },
    ...METRICS.map((m) => ({ key: m.key, label: m.label, title: m.desc }))]

  return (
    <div>
      <div className="controls">
        <div className="tabs">
          {['All', 'ZDT', 'DTLZ'].map((s) => (
            <button key={s} className={suite === s ? 'active' : ''} onClick={() => setSuite(s)}>{s}</button>
          ))}
        </div>
        <input className="search" placeholder="Filter problem or algorithm…" value={query} onChange={(e) => setQuery(e.target.value)} />
        <span className="badge">{shown.length} rows</span>
      </div>
      <div className="glass table-wrap">
        <table>
          <thead>
            <tr>
              {cols.map((c) => (
                <th key={c.key} title={c.title} onClick={() => onSort(c.key)} aria-sort={sortKey === c.key ? (asc ? 'ascending' : 'descending') : 'none'}>
                  {c.label}{sortKey === c.key ? (asc ? ' ▲' : ' ▼') : ''}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={`${r.Problem}|${r.Algorithm}`} className={r.Algorithm === PROPOSED ? 'mine' : ''}>
                <td className="mono">{r.Problem}</td>
                <td><span className="algo-tag"><span className="dot" style={{ background: color(r.Algorithm) }} />{r.Algorithm}</span></td>
                {METRICS.map((m) => {
                  const v = val(r, m.key)
                  const best = Number.isFinite(v) && isBest(v, bestOf[`${r.Problem}|${m.key}`], m.lowerBetter)
                  if (m.key === 'Spacing' && !Number.isFinite(v)) {
                    return <td key={m.key} className="mono na" title="Spacing is 0 ± 0: fewer than 2 solutions were found in every run, so spacing cannot be measured.">n/a</td>
                  }
                  return (
                    <td key={m.key} className={`mono${best ? ' best' : ''}`}
                      title={`min ${fmt(val(r, m.key, 'min'), 6)} · max ${fmt(val(r, m.key, 'max'), 6)} · ${r.n_runs} runs`}>
                      {fmt(v)} <span className="std">± {fmt(val(r, m.key, 'std'), 3)}</span>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint">Mean ± standard deviation over all runs. ★ = best mean on that problem. Hover a value to see its min / max. Spacing “n/a” = the algorithm found fewer than 2 solutions (reported as 0 ± 0 in the CSV).</p>
    </div>
  )
}
