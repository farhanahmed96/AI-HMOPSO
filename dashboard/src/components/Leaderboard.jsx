import { useState } from 'react'
import { QUALITY_METRICS, METRICS, PROPOSED, averageRanks, color, fmt } from '../constants.js'

// Average rank across all problems — the fair way to compare algorithms over problems
// whose metric scales differ (e.g. HV values are not comparable between problems).
export default function Leaderboard({ rows }) {
  const [key, setKey] = useState('IGD')
  const metric = METRICS.find((m) => m.key === key)
  const ranks = averageRanks(rows, metric)
  const n = ranks.length

  return (
    <div className="glass panel">
      <div className="tabs" role="tablist">
        {[...QUALITY_METRICS, METRICS.find((m) => m.key === 'CT')].map((m) => (
          <button key={m.key} role="tab" aria-selected={key === m.key}
            className={key === m.key ? 'active' : ''} onClick={() => setKey(m.key)}>
            {m.label}
          </button>
        ))}
      </div>
      <p className="hint">{metric.desc}. Rank 1 = best on a problem; averaged over {ranks[0]?.problems ?? 0} problems.</p>
      <ol className="ranks">
        {ranks.map((r, i) => (
          <li key={r.algorithm} className={r.algorithm === PROPOSED ? 'mine' : ''}>
            <span className="pos">#{i + 1}</span>
            <span className="algo-tag"><span className="dot" style={{ background: color(r.algorithm) }} />{r.algorithm}</span>
            <span className="track">
              <span className="fill" style={{ width: `${n > 1 ? ((n - r.rank) / (n - 1)) * 100 : 100}%`, background: color(r.algorithm) }} />
            </span>
            <span className="num">{fmt(r.rank, 3)}</span>
          </li>
        ))}
      </ol>
    </div>
  )
}
