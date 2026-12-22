import { useState } from 'react'
import { ExternalLink, Globe2, RefreshCw } from 'lucide-react'
import { api, type EvidenceSource, type Observation } from '../lib/api'
import { fmtDate, labelName, pct } from '../lib/format'
import { useSpecies } from '../lib/useSpecies'
import { Button, Card, Pill } from './ui'

const SOURCES = [
  { id: 'gbif', name: 'GBIF', tone: 'forest', found: 'records' },
  { id: 'inaturalist', name: 'iNaturalist', tone: 'indigo', found: 'research-grade sightings' },
  { id: 'xeno_canto', name: 'xeno-canto', tone: 'amber', found: 'reference recordings' },
] as const

export function LiveEvidence({ obs, onChange }: { obs: Observation; onChange?: (o: Observation) => void }) {
  const { names } = useSpecies()
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const e = obs.external_lookup
  if (obs.bucket === 'noise' || e?.status === 'no_candidate') return null
  const check = async () => {
    setBusy(true); setErr(null)
    try { onChange?.(await api.lookup(obs.id)) } catch (x) { setErr((x as Error).message) } finally { setBusy(false) }
  }
  const button = onChange && <Button size="sm" loading={busy} onClick={check}>{!busy && <RefreshCw className="h-3.5 w-3.5" />}{e ? 'Check again' : 'Check live sources'}</Button>
  const q = e?.query
  return (
    <Card title={<span className="flex items-center gap-2"><Globe2 className="h-3.5 w-3.5 text-forest-600" />Live Web Evidence</span>} action={button}
      subtitle={q ? <>Public records for the model’s best guess, <b className="font-medium text-ink">{obs.species?.common ?? labelName(q.label, names)}</b>{q.probability != null && ` (${pct(q.probability)})`}. They do not confirm the identification.</> : 'Not checked for this observation'}>
      {e && (
        <ul className="-my-2 divide-y divide-line">
          {SOURCES.map((s) => e.sources[s.id] && <SourceRow key={s.id} meta={s} s={e.sources[s.id]!} radius={e.coordinates?.radius_km} />)}
        </ul>
      )}
      {!e && <p className="text-sm text-slate-500">Look for records of this species near the observation on GBIF and iNaturalist, and for reference recordings on xeno-canto.</p>}
      {err && <p className="mt-2 text-xs text-red-600">{err}</p>}
      {e && <p className="mt-4 text-[11px] text-slate-400">Checked {fmtDate(e.checked_at)}{e.coordinates ? ` · searched around ${e.coordinates.lat.toFixed(2)}, ${e.coordinates.lon.toFixed(2)}` : ' · no GPS position, so nearby records were not searched'}</p>}
    </Card>
  )
}

function SourceRow({ meta, s, radius }: { meta: (typeof SOURCES)[number]; s: EvidenceSource; radius?: number }) {
  const count = s.nearby_count ?? s.recordings_total
  return (
    <li className="flex gap-3 py-3 text-sm">
      <span className="w-24 shrink-0"><Pill tone={meta.tone}>{meta.name}</Pill></span>
      {s.status !== 'ok' ? (
        <span className="text-slate-500">
          {s.status === 'no_match' ? 'No match' : s.status === 'needs_key' ? 'Needs a free API key' : s.status === 'skipped' ? 'Not searched' : 'Unavailable'}{s.note && ` · ${s.note}`}
          {s.url && <> · <Out href={s.url}>Search the site</Out></>}
        </span>
      ) : (
        <div className="flex min-w-0 flex-1 gap-3">
          {s.photo && <img src={s.photo.url} alt={s.common_name ?? s.scientific_name ?? ''} title={s.photo.attribution} loading="lazy" onError={(x) => { x.currentTarget.style.display = 'none' }} className="h-14 w-14 shrink-0 rounded-lg border border-line object-cover" />}
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
              {s.url && <Out href={s.url}>{s.common_name ?? s.scientific_name}</Out>}
              {s.common_name && <span className="italic text-slate-500">{s.scientific_name}</span>}
              {count != null && <span className="text-slate-600"><b className="font-mono font-semibold tabular text-ink">{count.toLocaleString()}</b> {meta.found}{s.nearby_count != null && ` within ${radius} km`}</span>}
              {s.broad && <Pill tone="amber">Whole {s.rank || 'group'}, not one species</Pill>}
              {s.exact === false && <Pill tone="amber">Closest name match</Pill>}
            </div>
            {s.records && s.records.length > 0 && (
              <ul className="mt-1.5 space-y-0.5 text-xs text-slate-500">
                {s.records.map((r) => <li key={r.url} className="truncate"><Out href={r.url}>{r.title || 'Record'}</Out>{[r.date, r.place, r.recordist].filter(Boolean).map((x) => ` · ${x}`).join('')}</li>)}
              </ul>
            )}
            {s.note && <p className="mt-1 text-xs text-slate-500">{s.note}</p>}
            {s.photo?.attribution && <p className="mt-1 truncate text-[11px] text-slate-400">Photo: {s.photo.attribution}</p>}
          </div>
        </div>
      )}
    </li>
  )
}

function Out({ href, children }: { href: string; children: React.ReactNode }) {
  return <a href={href} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 font-medium text-forest-700 hover:underline">{children}<ExternalLink className="h-3 w-3 shrink-0" /></a>
}
