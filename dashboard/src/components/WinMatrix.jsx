import { QUALITY_METRICS, color, winners } from '../constants.js'

// Problem × metric grid showing which algorithm has the best mean value.
export default function WinMatrix({ rows }) {
  const problems = [...new Set(rows.map((r) => r.Problem))]
  const table = Object.fromEntries(QUALITY_METRICS.map((m) => [m.key, winners(rows, m)]))

  return (
    <div className="glass table-wrap">
      <table className="matrix">
        <thead>
          <tr>
            <th>Problem</th>
            {QUALITY_METRICS.map((m) => <th key={m.key} title={m.desc}>{m.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {problems.map((p) => (
            <tr key={p}>
              <td className="mono">{p}</td>
              {QUALITY_METRICS.map((m) => {
                const w = table[m.key][p] || []
                return (
                  <td key={m.key}>
                    {w.map((a) => (
                      <span key={a} className="chip" style={{ '--c': color(a) }} title={`${a} has the best mean ${m.label} on ${p}`}>{a}</span>
                    ))}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
