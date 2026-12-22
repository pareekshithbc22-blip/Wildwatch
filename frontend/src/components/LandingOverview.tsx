import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, GitBranch, Layers, Leaf, ShieldAlert, Sparkles, Trees } from 'lucide-react'
import { api, type Audit, type Evaluation } from '../lib/api'
import { useObservations } from '../lib/data'
import { BUCKETS, BUCKET_META, pct } from '../lib/format'
import { SpeciesPhoto } from './SpeciesPhoto'
import { Stat } from './ui'

/** Live monitoring summary shown on the landing page (formerly the Overview tab). */
export function LandingOverview() {
  const { rows } = useObservations()
  const [audit, setAudit] = useState<Audit | null>(null)
  const [ev, setEv] = useState<Evaluation | null>(null)
  const [taxa, setTaxa] = useState<number | null>(null)
  const [families, setFamilies] = useState<number | null>(null)
  useEffect(() => {
    api.audit().then(setAudit).catch(() => undefined)
    api.evaluation().then(setEv).catch(() => undefined)
    api.discovery().then((d) => setTaxa(d.clusters.length)).catch(() => undefined)
    api.taxonomy().then((t) => setFamilies(t.families.filter((f) => f.detections > 0).length)).catch(() => undefined)
  }, [])

  const known = useMemo(() => new Set(rows?.filter((r) => r.bucket === 'known' && r.label).map((r) => r.label)).size, [rows])
  const threatened = useMemo(() => rows?.filter((r) => r.bucket === 'known' && ['CR', 'EN', 'VU'].includes(r.iucn ?? '')).length ?? 0, [rows])
  const regions = useMemo(() => new Set(rows?.map((r) => r.region).filter(Boolean)).size, [rows])
  const recent = useMemo(() => [...(rows ?? [])].filter((r) => r.bucket !== 'noise').sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 6), [rows])
  const total = audit?.total ?? rows?.length ?? 0
  const dash = (v: number | null | undefined) => (v == null ? '—' : v.toLocaleString())

  return (
    <section id="overview" className="mx-auto max-w-7xl scroll-mt-6 px-6 pt-20 lg:px-10">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest-600">Live overview</p>
          <h2 className="mt-3 max-w-2xl text-3xl font-semibold tracking-tight sm:text-4xl">What the sensor network has recorded so far.</h2>
        </div>
        <Link to="/identify" className="group inline-flex items-center gap-1.5 text-sm font-medium text-forest-700 hover:underline">
          Open the workspace<ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
        </Link>
      </div>

      <div className="mt-8 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Total observations" value={dash(total)} sub="image · audio · video · paired" icon={<Layers className="h-4 w-4" />} />
        <Stat label="Known species" value={dash(rows ? known : null)} sub={`${threatened} threatened detections`} icon={<Leaf className="h-4 w-4" />} />
        <Stat label="Candidate new taxa" value={dash(taxa)} sub={`${audit?.buckets.unknown ?? 0} unknown signals clustered`} icon={<Sparkles className="h-4 w-4" />} tone="indigo" />
        <Stat label="Forest regions covered" value={dash(rows ? regions : null)} sub="matched from GPS" icon={<Trees className="h-4 w-4" />} />
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-[1.4fr_1fr]">
        <div className="card-shadow rounded-2xl border border-line bg-white p-5">
          <div className="text-sm font-semibold">How observations were routed</div>
          <div className="mt-0.5 text-xs text-slate-500">Every observation lands in exactly one of four outcomes</div>
          {audit && (
            <>
              <div className="mt-4 flex h-3 gap-[2px] overflow-hidden rounded-full">
                {BUCKETS.map((b) => <div key={b} style={{ width: `${(audit.buckets[b] / Math.max(1, audit.total)) * 100}%`, background: BUCKET_META[b].color }} />)}
              </div>
              <ul className="mt-4 grid grid-cols-2 gap-x-6 gap-y-2.5">
                {BUCKETS.map((b) => (
                  <li key={b} className="flex items-center gap-2 text-sm">
                    <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: BUCKET_META[b].color }} />
                    <span className="flex-1 truncate text-slate-700">{BUCKET_META[b].label}</span>
                    <span className="font-mono tabular">{audit.buckets[b]}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
        <div className="card-shadow rounded-2xl border border-line bg-white p-5">
          <div className="text-sm font-semibold">Pipeline highlights</div>
          <ul className="mt-3 space-y-2.5 text-sm">
            <Hl icon={<ShieldAlert className="h-4 w-4 text-forest-600" />} k="Open-set accuracy" v={ev && ev.n_scored > 0 ? pct(ev.open_set_accuracy, 1) : '—'} />
            <Hl icon={<Sparkles className="h-4 w-4 text-indigo-600" />} k="Unknowns never forced into a label" v={ev && ev.unknown.n > 0 ? pct(1 - ev.unknown.forced_classification_rate, 1) : '—'} />
            <Hl icon={<Layers className="h-4 w-4 text-slate-500" />} k="Noise filtered before review" v={audit && audit.total > 0 ? pct(audit.noise_filter_rate, 1) : '—'} />
            <Hl icon={<GitBranch className="h-4 w-4 text-forest-600" />} k="Biological families detected" v={dash(families)} />
          </ul>
        </div>
      </div>

      {recent.length > 0 && (
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {recent.map((r) => (
            <Link key={r.id} to={`/obs/${r.id}`} className="card-shadow group flex items-center gap-2.5 rounded-xl border border-line bg-white p-2.5 transition-colors hover:border-forest-200">
              {r.bucket === 'known' && r.label ? <SpeciesPhoto id={r.label} alt={r.label_name ?? r.label} className="h-10 w-10 shrink-0" />
                : <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg" style={{ background: BUCKET_META[r.bucket].color + '1A' }}><Sparkles className="h-4 w-4" style={{ color: BUCKET_META[r.bucket].color }} /></span>}
              <span className="min-w-0">
                <span className="block truncate text-[13px] font-medium">{r.label_name ?? r.cluster_name ?? BUCKET_META[r.bucket].short}</span>
                <span className="block truncate text-[11px] text-slate-500">{r.region ?? r.site ?? '—'}</span>
              </span>
            </Link>
          ))}
        </div>
      )}
    </section>
  )
}

function Hl({ icon, k, v }: { icon: React.ReactNode; k: string; v: string }) {
  return <li className="flex items-center gap-2.5">{icon}<span className="flex-1 text-slate-600">{k}</span><span className="font-mono font-semibold tabular">{v}</span></li>
}
