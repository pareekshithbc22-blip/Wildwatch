import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type Summary } from './api'

/** All observation summaries, shared between pages and refreshed on demand. */
let cache: Summary[] | null = null
const subs = new Set<(s: Summary[]) => void>()
let inflight: Promise<Summary[]> | null = null

export function refreshObservations() {
  inflight = api.observations({ limit: '5000' }).then((r) => { cache = r.items; subs.forEach((f) => f(r.items)); inflight = null; return r.items })
    .catch((e) => { inflight = null; throw e })
  return inflight
}

export function useObservations() {
  const [rows, setRows] = useState<Summary[] | null>(cache)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    subs.add(setRows)
    if (!cache) (inflight ?? refreshObservations()).catch((e: Error) => setErr(e.message))
    return () => { subs.delete(setRows) }
  }, [])
  const reload = useCallback(() => refreshObservations().catch((e: Error) => setErr(e.message)), [])
  return { rows, err, reload, setRows }
}

/** Runs `load` now, again every `ms` while the tab is visible, and when the tab is opened again, so new observations show up by themselves. */
export function useAutoRefresh(load: () => Promise<unknown>, ms = 8000) {
  const latest = useRef(load)
  useEffect(() => { latest.current = load })
  useEffect(() => {
    let busy = false
    const run = () => {
      if (busy || document.hidden) return
      busy = true
      latest.current().catch(() => undefined).finally(() => { busy = false })
    }
    run()
    const timer = window.setInterval(run, ms)
    document.addEventListener('visibilitychange', run)
    return () => { window.clearInterval(timer); document.removeEventListener('visibilitychange', run) }
  }, [ms])
}

/** The message for a failed request. A 404 on a page's own data means the running backend is older than the page. */
export const loadError = (e: Error) => e.message.startsWith('404') || e.message === 'Not Found'
  ? 'The backend that is running is older than this page. Close the "WildWatch backend" window and start run.ps1 again.' : e.message
