import { useCallback, useEffect, useRef, useState } from 'react'

const POLL_MS = 4000

// Loads results live from serve.mjs and re-checks every few seconds,
// so the screen updates by itself when run_experiments.py writes new results.
export default function useResults() {
  const [folders, setFolders] = useState([])
  const [folder, setFolder] = useState(null)
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [lastCheck, setLastCheck] = useState(null)
  const [flash, setFlash] = useState(false)
  const sig = useRef(null)

  const load = useCallback(async () => {
    try {
      const [fr, rr] = await Promise.all([
        fetch('/api/folders', { cache: 'no-store' }),
        fetch(`/api/results${folder ? `?folder=${encodeURIComponent(folder)}` : ''}`, { cache: 'no-store' }),
      ])
      const fl = await fr.json()
      const res = await rr.json()
      if (!rr.ok) throw new Error(res.error || `HTTP ${rr.status}`)
      setFolders(fl)
      if (!folder) setFolder(res.folder)
      if (res.signature !== sig.current) {
        if (sig.current !== null) { setFlash(true); setTimeout(() => setFlash(false), 2500) }
        sig.current = res.signature
        setData(res)
      }
      setError(null)
    } catch (e) {
      setError(
        String(e.message || e).includes('Failed to fetch') || String(e).includes('JSON')
          ? 'Cannot reach the results API. Start the dashboard with run_dashboard.bat (not npm run dev).'
          : String(e.message || e),
      )
    } finally {
      setLastCheck(Date.now())
    }
  }, [folder])

  useEffect(() => {
    sig.current = null
    load()
    const id = setInterval(load, POLL_MS)
    return () => clearInterval(id)
  }, [load])

  return { folders, folder, setFolder, data, error, lastCheck, flash }
}
