import { useEffect, useState } from 'react'
import useResults from './useResults.js'
import { PROPOSED, color, stamp, timeAgo } from './constants.js'
import SwarmBackground from './components/SwarmBackground.jsx'
import SummaryCards from './components/SummaryCards.jsx'
import Leaderboard from './components/Leaderboard.jsx'
import ComparisonChart from './components/ComparisonChart.jsx'
import WinMatrix from './components/WinMatrix.jsx'
import MetricsTable from './components/MetricsTable.jsx'
import Gallery from './components/Gallery.jsx'

const SECTIONS = [
  { id: 'overview', label: 'Overview' },
  { id: 'ranking', label: 'Ranking' },
  { id: 'compare', label: 'Compare' },
  { id: 'wins', label: 'Winners' },
  { id: 'table', label: 'Metrics' },
  { id: 'figures', label: 'Figures' },
]

function Section({ id, title, sub, children }) {
  return (
    <section id={id} className="section">
      <h2 className="section-title"><span className="glyph">◆</span>{title}</h2>
      {sub && <p className="section-sub">{sub}</p>}
      {children}
    </section>
  )
}

export default function App() {
  const { folders, folder, setFolder, data, error, lastCheck, flash } = useResults()
  const [active, setActive] = useState('overview')
  const [, tick] = useState(0)
  useEffect(() => { const id = setInterval(() => tick((n) => n + 1), 15000); return () => clearInterval(id) }, [])

  useEffect(() => {
    if (!data) return
    const obs = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && setActive(e.target.id)),
      { rootMargin: '-40% 0px -55% 0px' },
    )
    SECTIONS.forEach((s) => { const el = document.getElementById(s.id); if (el) obs.observe(el) })
    return () => obs.disconnect()
  }, [data])

  const go = (id) => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' })
  const rows = data?.rows ?? []
  const algos = [...new Set(rows.map((r) => r.Algorithm))]
  const baselines = algos.filter((a) => a !== PROPOSED)

  return (
    <>
      <SwarmBackground />
      <div className="app">
        <header className="header">
          <div className="topline">
            <span className="eyebrow">Master's Thesis · Multi-Objective Optimization</span>
            <span className={`live${error ? ' off' : ''}${flash ? ' flash' : ''}`} title={lastCheck ? `Last checked ${stamp(lastCheck)}` : ''}>
              <span className="pulse" />{error ? 'Offline' : flash ? 'New results loaded' : 'Live'}
            </span>
          </div>
          <h1><span className="grad">AI-HMOPSO</span> Results</h1>
          <p className="lead">
            AI-Based Hybrid Multi-Objective Particle Swarm Optimizer — reinforcement-learning parameter control,
            a neural-network archive and a hybrid mutation engine
            {baselines.length > 0 && <> — benchmarked against {baselines.join(', ').replace(/, ([^,]*)$/, ' and $1')}</>}.
          </p>

          {data && (
            <div className="source glass">
              <label>Results folder
                <select value={folder ?? ''} onChange={(e) => setFolder(e.target.value)}>
                  {folders.map((f) => <option key={f.name} value={f.name}>{f.name}/  ·  {stamp(f.updated)}</option>)}
                </select>
              </label>
              <span className="dim">
                <code>{data.folder}/results_full.csv</code> · written {stamp(data.updated)} ({timeAgo(data.updated)}) ·
                {' '}{rows.length} rows · refreshes automatically
              </span>
            </div>
          )}
        </header>

        {error && <div className="alert glass">{error}</div>}
        {!data && !error && <div className="loading"><span className="pulse" /> Loading results…</div>}

        {data && (
          <>
            <nav className="nav">
              {SECTIONS.map((s) => (
                <button key={s.id} className={active === s.id ? 'active' : ''} onClick={() => go(s.id)}>{s.label}</button>
              ))}
              <span className="legend">
                {algos.map((a) => <span key={a}><span className="dot" style={{ background: color(a) }} />{a}</span>)}
              </span>
            </nav>

            <Section id="overview" title="Overview" sub="Headline numbers from the selected results file.">
              <SummaryCards rows={rows} />
            </Section>

            <Section id="ranking" title="Average Rank" sub="How each algorithm ranks across all problems (1 = best). Ranks are fair to compare across problems; raw HV and IGD values are not.">
              <Leaderboard rows={rows} />
            </Section>

            <Section id="compare" title="Head-to-Head" sub="Pick a metric and a problem to compare algorithms, with run-to-run spread.">
              <ComparisonChart rows={rows} />
            </Section>

            <Section id="wins" title="Winner per Problem" sub="Algorithm with the best mean on each problem and metric.">
              <WinMatrix rows={rows} />
            </Section>

            <Section id="table" title="Full Metrics" sub="Every value in results_full.csv. Click a column header to sort.">
              <MetricsTable rows={rows} />
            </Section>

            <Section id="figures" title="Figures" sub="Plots in the results folder. Click to enlarge, Esc to close.">
              <Gallery figures={data.figures} />
            </Section>
          </>
        )}

        <footer className="footer">
          AI-HMOPSO · data read live from <code>{data?.folder ?? 'results'}/</code> · checks for new results every 4 s
          {lastCheck && <> · last check {new Date(lastCheck).toLocaleTimeString()}</>}
        </footer>
      </div>
    </>
  )
}
