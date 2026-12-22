import { useState } from 'react'
import { Download } from 'lucide-react'
import { api, type Observation } from '../lib/api'
import { Button } from './ui'

function save(blob: Blob, name: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

export function ExportEvidence({ obs }: { obs: Observation }) {
  const [busy, setBusy] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const run = async (format: 'md' | 'json') => {
    setBusy(format); setNote(null)
    try { save(await api.evidence(obs.id, format), `wildwatch_${obs.id}.${format}`) } catch {
      // The report could not be built on the server, so hand over the record already on screen.
      try { save(new Blob([JSON.stringify(obs, null, 2)], { type: 'application/json' }), `wildwatch_${obs.id}_record.json`); setNote('The report was unavailable, so the raw record was saved.') } catch { setNote('The export failed.') }
    } finally { setBusy(null) }
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button size="sm" loading={busy === 'md'} onClick={() => run('md')}>{busy !== 'md' && <Download className="h-3.5 w-3.5" />}Export Evidence</Button>
      <Button size="sm" variant="ghost" loading={busy === 'json'} onClick={() => run('json')} title="Export Evidence as JSON">JSON</Button>
      {note && <span className="text-xs text-amber-700">{note}</span>}
    </div>
  )
}
