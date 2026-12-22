import { Link } from 'react-router-dom'
import { ArrowRight, GitBranch, MapPinned, Sparkles, Trees } from 'lucide-react'
import type { Observation, RegionMatch, Taxonomy } from '../lib/api'
import { Card, Pill, cx } from './ui'

const RANKS: { k: 'kingdom' | 'phylum' | 'class' | 'order' | 'family' | 'genus' | 'species'; label: string }[] = [
  { k: 'kingdom', label: 'Kingdom' }, { k: 'phylum', label: 'Phylum' }, { k: 'class', label: 'Class' },
  { k: 'order', label: 'Order' }, { k: 'family', label: 'Family' }, { k: 'genus', label: 'Genus' }, { k: 'species', label: 'Species' },
]

export function StatusPill({ t }: { t: Taxonomy }) {
  if (t.status === 'known') return <Pill tone="forest">Known Species</Pill>
  if (t.status === 'ambiguous') return <Pill tone="amber">Ambiguous · closest known match</Pill>
  return <Pill tone="indigo"><Sparkles className="h-3 w-3" />New / Unfamiliar Species</Pill>
}

export function TaxonomyCard({ t }: { t: Taxonomy }) {
  const lin = t.lineage
  const novel = t.status === 'novel'
  return (
    <Card title={<span className="flex items-center gap-2"><GitBranch className="h-4 w-4 text-forest-600" />Biological taxonomy</span>}
      subtitle={novel ? 'Placed under the closest group' : t.predicted && t.status === 'known' ? 'No exact lineage, so placed under the closest group' : 'Lineage as far as the identification is certain'} action={<StatusPill t={t} />}>
      {!lin ? <p className="text-sm text-slate-500">Not enough evidence to place this organism in the tree of life yet.</p> : (
        <>
          <ol className="relative space-y-0.5">
            {RANKS.map(({ k, label }, i) => {
              const v = lin[k]
              const open = v == null
              return (
                <li key={k} className="flex items-center gap-3 text-sm" style={{ paddingLeft: i * 10 }}>
                  <span className={cx('h-2 w-2 shrink-0 rounded-full', open ? 'border border-dashed border-indigo-400' : i >= 4 ? 'bg-forest-600' : 'bg-slate-300')} />
                  <span className="w-16 shrink-0 text-[11px] uppercase tracking-wide text-slate-400">{label}</span>
                  <span className={cx('truncate', open ? 'text-indigo-600' : 'font-medium', (k === 'genus' || k === 'species') && !open && 'italic')}>
                    {open ? (novel ? 'Undetermined (candidate new taxon)' : 'Undetermined') : v}
                  </span>
                </li>
              )
            })}
          </ol>
          {lin.scientific && (
            <div className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-sm">
              <span className="text-slate-500">Scientific name </span><span className="font-medium italic">{lin.scientific}</span>
              {lin.common && <span className="text-slate-500"> · {lin.common}</span>}
            </div>
          )}
          {t.predicted && (
            <div className="mt-3 rounded-lg border border-indigo-100 bg-indigo-50/50 px-3 py-2.5 text-sm">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <span><span className="text-slate-500">Closest predicted family </span><b>{t.predicted.family}</b><span className="text-slate-500"> ({t.predicted.common})</span></span>
                <span className="font-mono text-xs text-indigo-700">{Math.round(t.predicted.confidence * 100)}% of evidence</span>
              </div>
              <div className="mt-1 text-xs text-slate-500">{t.predicted.basis}{t.predicted.alternatives.length > 0 && <> · also near {t.predicted.alternatives.map((a) => a.family).join(', ')}</>}</div>
            </div>
          )}
          {t.family_info && (
            <p className="mt-3 text-xs leading-relaxed text-slate-500"><b className="font-medium text-slate-700">{lin.family}</b> · {t.family_info.traits ? `${t.family_info.diet}. ${t.family_info.traits}` : t.family_info.common}</p>
          )}
        </>
      )}
    </Card>
  )
}

export function regionLine(r: RegionMatch) {
  return `${r.forest_type}, ${r.zone}`
}

export function RegionCard({ r, obsId }: { r: RegionMatch; obsId?: string }) {
  const where = r.match === 'inside' ? `Inside the reserve · ${r.distance_km.toLocaleString()} km from its centre`
    : r.match === 'near' ? `Near the reserve · ${r.distance_km.toLocaleString()} km from its centre`
      : `Nearest mapped protected forest · ${r.distance_km.toLocaleString()} km away`
  return (
    <Card title={<span className="flex items-center gap-2"><Trees className="h-4 w-4 text-forest-600" />Forest region</span>} subtitle="Matched from the GPS coordinates"
      action={<Pill tone={r.match === 'inside' ? 'forest' : 'slate'}>{r.kind}</Pill>}>
      <div className="text-[15px] font-semibold tracking-tight">{r.name}</div>
      <div className="mt-0.5 text-sm text-forest-700">{regionLine(r)}</div>
      <div className="mt-1 text-xs text-slate-500">{r.state} · {where}</div>
      <p className="mt-3 text-sm leading-relaxed text-slate-600">{r.significance}</p>
      {obsId && (
        <Link to={`/discovery?focus=${obsId}`} className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-forest-700 px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-forest-800">
          <MapPinned className="h-4 w-4" />Locate on Discovery Map<ArrowRight className="h-4 w-4" />
        </Link>
      )}
    </Card>
  )
}

export function IdentityCards({ obs }: { obs: Observation }) {
  const hasGps = obs.metadata.lat != null && obs.metadata.lon != null
  if (!obs.taxonomy && !obs.region) return null
  return (
    <div className="grid gap-5 lg:grid-cols-[1.3fr_1fr]">
      {obs.taxonomy ? <TaxonomyCard t={obs.taxonomy} /> : <div />}
      {obs.region && <RegionCard r={obs.region} obsId={hasGps ? obs.id : undefined} />}
    </div>
  )
}
