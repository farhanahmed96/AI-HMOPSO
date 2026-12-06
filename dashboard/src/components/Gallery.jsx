import { useEffect, useState } from 'react'
import { stamp } from '../constants.js'

const GROUPS = [
  ['pareto_', 'Pareto Fronts'],
  ['convergence_', 'Convergence Curves'],
  ['boxplot_', 'Box Plots'],
  ['bar_', 'Bar Comparisons'],
  ['rl_', 'RL Parameter Adaptation'],
  ['mutation_', 'Mutation Strategy Usage'],
]

// "convergence_dtlz2_3obj_hv.png" -> "DTLZ2 · 3 obj · HV"
function pretty(file) {
  return file.replace(/\.png$/i, '').split('_').slice(1).map((p) =>
    /^(zdt|dtlz)\d+$/i.test(p) ? p.toUpperCase()
      : /^\d+obj$/i.test(p) ? `${parseInt(p, 10)} obj`
      : ['hv', 'igd', 'gd'].includes(p.toLowerCase()) ? p.toUpperCase()
      : p.replace(/mean$/i, ' mean').replace(/^./, (c) => c.toUpperCase()),
  ).join(' · ') || file
}

export default function Gallery({ figures }) {
  const [zoom, setZoom] = useState(null)
  const [onlyCurrent, setOnlyCurrent] = useState(true)
  useEffect(() => {
    const k = (e) => e.key === 'Escape' && setZoom(null)
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [])

  const old = figures.filter((f) => !f.current).length
  const list = onlyCurrent ? figures.filter((f) => f.current) : figures
  const grouped = GROUPS.map(([prefix, name]) => [name, list.filter((f) => f.file.startsWith(prefix))])
  const other = list.filter((f) => !GROUPS.some(([p]) => f.file.startsWith(p)))
  if (other.length) grouped.push(['Other', other])

  return (
    <div>
      <div className="controls">
        <label className="check">
          <input type="checkbox" checked={onlyCurrent} onChange={(e) => setOnlyCurrent(e.target.checked)} />
          Only figures from this run
        </label>
        {old > 0 && <span className="badge warn">{old} older figure{old > 1 ? 's' : ''} in this folder from earlier runs {onlyCurrent ? '(hidden)' : '(marked)'}</span>}
      </div>

      {grouped.filter(([, f]) => f.length).map(([group, imgs]) => (
        <div className="gallery-group" key={group}>
          <h3>{group} <span className="count">{imgs.length}</span></h3>
          <div className="grid-img">
            {imgs.map((img) => (
              <figure className={`fig glass${img.current ? '' : ' stale'}`} key={img.file} onClick={() => setZoom(img)}>
                <div className="fig-img"><img src={img.url} alt={pretty(img.file)} loading="lazy" /></div>
                <figcaption className="cap">
                  <span>{pretty(img.file)}</span>
                  <span className={`when${img.current ? '' : ' warn'}`}>{img.current ? stamp(img.updated) : `older · ${stamp(img.updated)}`}</span>
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      ))}
      {!list.length && <p className="hint">No figures found in this folder.</p>}

      {zoom && (
        <div className="lightbox" onClick={() => setZoom(null)} role="dialog" aria-label={pretty(zoom.file)}>
          <button className="close" aria-label="Close" onClick={() => setZoom(null)}>×</button>
          <img src={zoom.url} alt={pretty(zoom.file)} onClick={(e) => e.stopPropagation()} />
          <div className="cap">{pretty(zoom.file)} · {zoom.file} · {stamp(zoom.updated)}</div>
        </div>
      )}
    </div>
  )
}
