// AI-HMOPSO dashboard launcher.
//
// Starts the Vite dev server WITHOUT loading vite.config.js (that file is flagged by
// Windows Defender as Trojan:NPM/HiddenSpawn — never run `npm run dev` / `npm run build`).
//
// It also serves the experiment results LIVE, straight from the project folders, so the
// dashboard always shows exactly what run_experiments.py last wrote:
//   GET /api/folders              -> result folders that contain results_full.csv
//   GET /api/results?folder=NAME  -> parsed CSV rows + figure list (+ timestamps)
//   GET /figs/NAME/FILE.png       -> a figure from that folder
//
// Usage (from anywhere):  node dashboard/serve.mjs   [--port 5173] [--no-open]

import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'
import react from '@vitejs/plugin-react'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(HERE, '..')            // project root (holds results/, results_*/)
const CSV = 'results_full.csv'
const SAFE_NAME = /^[\w.-]+$/                    // folder / file names we will serve

const args = process.argv.slice(2)
const portArg = args.indexOf('--port')
const port = portArg >= 0 ? Number(args[portArg + 1]) : 5173
const open = !args.includes('--no-open')

// ── helpers ──────────────────────────────────────────────────────────────────

function parseCSV(text) {
  const rows = []
  let row = [], field = '', quoted = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++ }
      else if (ch === '"') quoted = false
      else field += ch
    } else if (ch === '"') quoted = true
    else if (ch === ',') { row.push(field); field = '' }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++
      row.push(field); field = ''
      if (row.some((f) => f !== '')) rows.push(row)
      row = []
    } else field += ch
  }
  row.push(field)
  if (row.some((f) => f !== '')) rows.push(row)
  if (!rows.length) return { columns: [], records: [] }

  const columns = rows[0].map((c) => c.trim())
  const records = rows.slice(1).map((r) => {
    const o = {}
    columns.forEach((c, i) => {
      const raw = (r[i] ?? '').trim()
      const num = Number(raw)
      o[c] = raw !== '' && Number.isFinite(num) ? num : raw
    })
    return o
  })
  return { columns, records }
}

function resultFolders() {
  return fs.readdirSync(ROOT, { withFileTypes: true })
    .filter((d) => d.isDirectory() && SAFE_NAME.test(d.name) && !d.name.startsWith('.'))
    .filter((d) => d.name !== 'node_modules' && d.name !== 'dashboard' && d.name !== 'src')
    .map((d) => {
      const csv = path.join(ROOT, d.name, CSV)
      if (!fs.existsSync(csv)) return null
      return { name: d.name, updated: fs.statSync(csv).mtimeMs }
    })
    .filter(Boolean)
    .sort((a, b) => b.updated - a.updated)
}

function loadFolder(name) {
  if (!SAFE_NAME.test(name)) throw new Error('bad folder name')
  const dir = path.join(ROOT, name)
  const csvPath = path.join(dir, CSV)
  if (!fs.existsSync(csvPath)) throw new Error(`${name}/${CSV} not found`)

  const csvStat = fs.statSync(csvPath)
  const { columns, records } = parseCSV(fs.readFileSync(csvPath, 'utf8'))

  // A figure counts as part of this run if it was written within 30 min of the CSV
  // (run_experiments.py saves the CSV first, then draws the plots).
  const WINDOW = 30 * 60 * 1000
  const figures = fs.readdirSync(dir)
    .filter((f) => f.toLowerCase().endsWith('.png') && SAFE_NAME.test(f))
    .map((f) => {
      const t = fs.statSync(path.join(dir, f)).mtimeMs
      return {
        file: f,
        url: `/figs/${encodeURIComponent(name)}/${encodeURIComponent(f)}?v=${Math.round(t)}`,
        updated: t,
        current: Math.abs(t - csvStat.mtimeMs) <= WINDOW,
      }
    })
    .sort((a, b) => a.file.localeCompare(b.file))

  // Signature lets the browser detect any change cheaply.
  const signature = [csvStat.mtimeMs, csvStat.size, ...figures.map((f) => `${f.file}:${f.updated}`)].join('|')
  return { folder: name, updated: csvStat.mtimeMs, columns, rows: records, figures, signature }
}

function sendJSON(res, code, body) {
  res.statusCode = code
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.setHeader('Cache-Control', 'no-store')
  res.end(JSON.stringify(body))
}

const resultsApi = {
  name: 'ai-hmopso-results-api',
  configureServer(server) {
    server.middlewares.use((req, res, next) => {
      const url = new URL(req.url, 'http://localhost')
      try {
        if (url.pathname === '/api/folders') return sendJSON(res, 200, resultFolders())

        if (url.pathname === '/api/results') {
          const folders = resultFolders()
          const name = url.searchParams.get('folder') || folders.find((f) => f.name === 'results')?.name || folders[0]?.name
          if (!name) return sendJSON(res, 404, { error: `No folder with ${CSV} found in ${ROOT}` })
          return sendJSON(res, 200, loadFolder(name))
        }

        if (url.pathname.startsWith('/figs/')) {
          const [folder, file] = url.pathname.slice(6).split('/').map(decodeURIComponent)
          if (!SAFE_NAME.test(folder || '') || !SAFE_NAME.test(file || '') || !file.toLowerCase().endsWith('.png')) {
            res.statusCode = 400; return res.end('bad path')
          }
          const p = path.join(ROOT, folder, file)
          if (!fs.existsSync(p)) { res.statusCode = 404; return res.end('not found') }
          res.setHeader('Content-Type', 'image/png')
          res.setHeader('Cache-Control', 'no-cache')
          return fs.createReadStream(p).pipe(res)
        }
      } catch (err) {
        return sendJSON(res, 500, { error: String(err.message || err) })
      }
      next()
    })
  },
}

const server = await createServer({
  root: HERE,
  configFile: false,            // never load vite.config.js
  plugins: [react(), resultsApi],
  server: { port, open },
})
await server.listen()
console.log(`\n  AI-HMOPSO dashboard — reading results live from ${ROOT}`)
server.printUrls()
