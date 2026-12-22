import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { AudioLines, ImageIcon, Sparkles } from 'lucide-react'
import { api, mediaUrl, type UnknownGroup, type UnknownGroups } from '../lib/api'
import { fmtDate, fmtHz, labelName, pct } from '../lib/format'
import { useSpecies } from '../lib/useSpecies'
import { BucketBadge, Card, Pill, Spinner } from './ui'

const SHOWN = 6

export function UnknownClusters({ className }: { className?: string }) {
  const [data, setData] = useState<UnknownGroups | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.unknownGroups().then((d) => { setData(d); setErr(d.error) }).catch((e: Error) => setErr(e.message)) }, [])
  const waiting = data ? data.ungrouped + data.pending : 0
  return (
    <Card className={className} title={<span className="flex items-center gap-2"><Sparkles className="h-3.5 w-3.5 text-indigo-600" />Unknown Biological Clusters</span>}
      subtitle={`Ambiguous and Unfamiliar observations that look or sound alike, and may be the same animal${data?.clusters.length && waiting ? ` · ${waiting} not in a cluster` : ''}`}>
      {err ? <p className="text-sm text-red-700">{err}</p> : !data ? <Spinner label="Comparing unfamiliar observations…" /> : data.clusters.length === 0 ? (
        <p className="text-sm text-slate-500">{waiting ? `No clusters yet. ${waiting} unfamiliar observation${waiting > 1 ? 's are' : ' is'} waiting for a similar one.` : 'No clusters yet. Unfamiliar observations will be compared here.'}</p>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">{data.clusters.map((c) => <Group key={c.id} c={c} />)}</div>
      )}
    </Card>
  )
}

function Group({ c }: { c: UnknownGroup }) {
  const { names } = useSpecies()
  const [all, setAll] = useState(false)
  const Icon = c.modality === 'audio' ? AudioLines : ImageIcon
  const facts = [c.habitats[0], c.times.join(', '), c.dominant_hz != null && fmtHz(c.dominant_hz), c.elevation_range && (c.elevation_range[0] === c.elevation_range[1] ? `${Math.round(c.elevation_range[0])} m` : `${Math.round(c.elevation_range[0])}–${Math.round(c.elevation_range[1])} m`)].filter(Boolean)
  return (
    <div className="rounded-xl border border-line p-4">
      <div className="flex items-start justify-between gap-2">
        <span className="flex items-center gap-2 text-sm font-semibold"><Icon className="h-4 w-4 text-indigo-600" />{c.name}</span>
        <span className="font-mono text-xs text-slate-500">{c.size} obs.</span>
      </div>
      <p className="mt-1 text-xs text-slate-500">{pct(c.cohesion)} alike · most often guessed as {labelName(c.closest_guess.label, names)}</p>
      <p className="mt-0.5 text-xs text-slate-500">{facts.join(' · ')}</p>
      {c.embedding === 'original + ssl' && <div className="mt-2"><Pill tone="indigo">Original and adapted embeddings</Pill></div>}
      {c.approximate && <div className="mt-2"><Pill tone="amber">Rough match: original media not available</Pill></div>}
      <ul className="mt-3 divide-y divide-line">
        {(all ? c.members : c.members.slice(0, SHOWN)).map((m) => (
          <li key={m.id}><Link to={`/obs/${m.id}`} className="flex items-center gap-2.5 py-1.5 text-xs hover:text-forest-700">
            {m.image && <img src={mediaUrl(m.image)} alt="" loading="lazy" className="h-8 w-8 rounded border border-line object-cover" />}
            <span className="min-w-0 flex-1 truncate">{m.tag ?? fmtDate(m.created_at)}{m.site && ` · ${m.site}`}</span>
            <BucketBadge bucket={m.bucket} />
          </Link></li>
        ))}
      </ul>
      {c.size > SHOWN && <button onClick={() => setAll(!all)} className="mt-2 text-xs font-medium text-forest-700 hover:underline">{all ? 'Show fewer' : `Show all ${c.size}`}</button>}
    </div>
  )
}
