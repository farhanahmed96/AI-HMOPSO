import { METRICS, PROPOSED, color, winners, averageRanks, fmt } from '../constants.js'

const IGD = METRICS.find((m) => m.key === 'IGD')
const HV = METRICS.find((m) => m.key === 'HV')

export default function SummaryCards({ rows }) {
  const problems = [...new Set(rows.map((r) => r.Problem))]
  const algos = [...new Set(rows.map((r) => r.Algorithm))]
  const runs = [...new Set(rows.map((r) => r.n_runs))].filter((v) => v !== undefined && v !== '')
  const has = algos.includes(PROPOSED)

  const winCount = (metric) => Object.values(winners(rows, metric)).filter((w) => w.includes(PROPOSED)).length
  const igdRank = averageRanks(rows, IGD)
  const top = igdRank[0]
  const myRank = igdRank.find((r) => r.algorithm === PROPOSED)

  const cards = [
    {
      label: 'Benchmark problems', value: problems.length,
      meta: `${problems.filter((p) => p.startsWith('ZDT')).length} ZDT · ${problems.filter((p) => p.startsWith('DTLZ')).length} DTLZ`,
    },
    { label: 'Algorithms', value: algos.length, meta: algos.join(' · ') },
    {
      label: 'Independent runs', value: runs.length === 1 ? runs[0] : runs.join(' / ') || '—',
      meta: 'per algorithm × problem (mean ± std)',
    },
    has && {
      label: `${PROPOSED} · IGD wins`, value: `${winCount(IGD)} / ${problems.length}`,
      meta: 'problems with the lowest mean IGD', accent: color(PROPOSED), ai: true,
    },
    has && {
      label: `${PROPOSED} · HV wins`, value: `${winCount(HV)} / ${problems.length}`,
      meta: 'problems with the highest mean HV', accent: color(PROPOSED), ai: true,
    },
    top && {
      label: 'Best average IGD rank', value: top.algorithm,
      meta: `rank ${fmt(top.rank, 3)} of ${algos.length}` + (myRank && top.algorithm !== PROPOSED ? ` · ${PROPOSED}: ${fmt(myRank.rank, 3)}` : ''),
      accent: color(top.algorithm),
    },
  ].filter(Boolean)

  return (
    <div className="cards">
      {cards.map((c) => (
        <div className={`card glass${c.ai ? ' card-ai' : ''}`} key={c.label}>
          <div className="label">{c.label}</div>
          <div className="value" style={c.accent ? { color: c.accent } : null}>{c.value}</div>
          <div className="meta">{c.meta}</div>
        </div>
      ))}
    </div>
  )
}
