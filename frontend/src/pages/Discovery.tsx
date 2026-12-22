import { useCallback, useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Boxes, Globe2, RefreshCw, Sparkles, Tag } from 'lucide-react'
import { api, type Cluster, type Discovery as D, type Observation, type Bucket } from '../lib/api'
import { BUCKETS, BUCKET_META, fmtHz, num } from '../lib/format'
import { useSpecies } from '../lib/useSpecies'
import { Drawer } from '../components/Drawer'
import { SatelliteMap } from '../components/SatelliteMap'
import { UnknownClusters } from '../components/UnknownClusters'
import { refreshObservations, useAutoRefresh, useObservations } from '../lib/data'
import { ObservationView } from '../components/ObservationView'
import { AcousticPanel } from '../components/AcousticPanel'
import { EmbeddingChart } from '../components/EmbeddingChart'
import { SafeWidget } from '../components/SafeWidget'
import { BucketBadge, Button, Card, ErrorNote, PageHeader, Pill, Spinner, cx } from '../components/ui'

export default function Discovery() {
  const { names } = useSpecies()
  const [data, setData] = useState<D | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [visible, setVisible] = useState<Record<Bucket, boolean>>({ known: true, unknown: true, ambiguous: true, noise: true })
  const [selCluster, setSelCluster] = useState<Cluster | null>(null)
  const [hoverCluster, setHoverCluster] = useState<string | null>(null)
  const [obs, setObs] = useState<Observation | null>(null)
  const [busy, setBusy] = useState(false)
  const [params] = useSearchParams()
  const focusId = params.get('focus') ?? undefined
  const [view, setView] = useState<'map' | 'embedding'>(params.get('view') === 'embedding' ? 'embedding' : 'map')
  const { rows } = useObservations()
  useEffect(() => { if (focusId) setView('map') }, [focusId])

  const load = useCallback(() => api.discovery().then((d) => { setData((old) => (JSON.stringify(old) === JSON.stringify(d) ? old : d)); setErr(null); setSelCluster((c) => (c ? d.clusters.find((x) => x.id === c.id) ?? null : null)) }).catch((e) => setErr(e.message)), [])
  // New observations appear without a reload: on the map, in the legend and in the lists beside it.
  useAutoRefresh(() => Promise.all([load(), refreshObservations().catch(() => undefined)]))
  const running = false

  const openObs = (id: string) => api.observation(id).then(setObs).catch((e) => setErr(e.message))
  const recluster = async () => { setBusy(true); try { await api.recluster(); await load() } finally { setBusy(false) } }

  const focus = selCluster?.id ?? hoverCluster

  return (
    <>
      <PageHeader eyebrow="Discovery" title="Discovery map" description={<>Every geotagged observation plotted on live satellite imagery of India, colour-coded by outcome. Switch to Embedding space to see the {data?.method ?? 'UMAP'} projection where HDBSCAN groups unknowns into candidate new taxa.</>}
        actions={<div className="flex items-center gap-2">
          <div className="flex rounded-lg bg-slate-100 p-0.5 text-sm">
            {([['map', 'Satellite Map', Globe2], ['embedding', 'Embedding Space', Boxes]] as const).map(([k, label, Icon]) => (
              <button key={k} onClick={() => setView(k)} className={cx('flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors', view === k ? 'bg-white text-ink shadow-sm' : 'text-slate-500 hover:text-ink')}>
                <Icon className="h-3.5 w-3.5" />{label}
              </button>
            ))}
          </div>
          {view === 'embedding' && <Button onClick={recluster} loading={busy}><RefreshCw className="h-3.5 w-3.5" />Re-run HDBSCAN</Button>}
        </div>} />
      <ErrorNote error={err} />
      {view === 'map' && (
        <Card className="overflow-hidden" title="Satellite map of India" subtitle={`${(rows ?? []).filter((r) => r.lat != null && r.lon != null).length} geotagged observations · each matched to its nearest Indian forest reserve · click a pin for its forest profile`}>
          <SatelliteMap points={rows ?? []} focusId={focusId} height={620} />
        </Card>
      )}
      {view === 'map' && <UnknownClusters className="mt-6" />}
      {view === 'embedding' && (!data ? <Card><Spinner label="Projecting embeddings…" /></Card> : (
        <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
          <Card title={<span className="flex items-center gap-2">Embedding space{running && <span className="flex items-center gap-1 text-xs font-normal text-red-600"><span className="h-1.5 w-1.5 animate-pulse rounded-full bg-red-500" />live</span>}</span>} subtitle={`${data.points.length} observations · ${data.clusters.length} unknown ${data.clusters.length === 1 ? 'cluster' : 'clusters'} · ${data.unclustered_unknowns} unclustered unknowns`}
            action={
              <div className="flex flex-wrap gap-1.5">
                {BUCKETS.map((b) => (
                  <button key={b} onClick={() => setVisible({ ...visible, [b]: !visible[b] })}
                    className={cx('flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs', visible[b] ? 'border-line bg-white text-ink' : 'border-transparent bg-slate-50 text-slate-400')}>
                    <span className="h-2 w-2 rounded-full" style={{ background: visible[b] ? BUCKET_META[b].color : '#CBD5E1' }} />{BUCKET_META[b].short}
                    <span className="font-mono text-slate-400">{data.points.filter((p) => p.bucket === b).length}</span>
                  </button>
                ))}
              </div>
            }>
            <SafeWidget fallback={<p className="rounded-lg border border-dashed border-line p-6 text-center text-sm text-slate-500">The embedding map could not be drawn. The lists on this page still work.</p>}>
              <EmbeddingChart data={data} visible={visible} focus={focus} names={names} onOpen={openObs} />
            </SafeWidget>
            <p className="mt-2 text-xs text-slate-500">
            Click any point to open its media and review it. Points close together have similar embeddings. The axes have no unit: only distances between points mean something.</p>
          </Card>

          <div className="space-y-4">
            <Card title="Unknown clusters" subtitle="HDBSCAN · min cluster size 4">
              {data.hdbscan && <ClusterProgress have={data.hdbscan.candidates} need={data.hdbscan.min_cluster_size} clusters={data.clusters.length} />}
              {data.clusters.length === 0 ? <p className="text-sm text-slate-500">{data.hdbscan?.note ?? 'No unknown clusters yet.'}</p> : (
                <ul className="-mx-2 space-y-1">
                  {data.clusters.map((c) => (
                    <li key={c.id}>
                      <button onClick={() => setSelCluster(c)} onMouseEnter={() => setHoverCluster(c.id)} onMouseLeave={() => setHoverCluster(null)}
                        className={cx('w-full rounded-lg px-2 py-2.5 text-left transition-colors hover:bg-indigo-50/60', selCluster?.id === c.id && 'bg-indigo-50')}>
                        <div className="flex items-center justify-between gap-2">
                          <span className="flex items-center gap-2 text-sm font-medium"><Sparkles className="h-3.5 w-3.5 text-indigo-600" />{c.tag ?? c.name}</span>
                          <span className="font-mono text-xs text-slate-500">{c.size} obs.</span>
                        </div>
                        <div className="mt-0.5 pl-5.5 text-xs text-slate-500">{[c.habitats.join(', '), c.dominant_hz > 0 && fmtHz(c.dominant_hz), 'novelty'].filter(Boolean).join(' · ')} <span className="font-mono">{num(c.mean_novelty)}</span></div>
                        {c.verified && <div className="mt-1 pl-5.5"><Pill tone="indigo"><Tag className="h-3 w-3" />Verified by ecologist</Pill></div>}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
            <Card title="Known species groups" subtitle={`${data.known_groups.reduce((n, g) => n + g.size, 0)} observations of ${data.known_groups.length} species`}>
              {data.known_groups.length === 0 && <p className="text-sm text-slate-500">Species appear here once an observation is Known.</p>}
              <ul className="max-h-80 space-y-1.5 overflow-y-auto">
                {data.known_groups.map((g) => (
                  <li key={g.label} className="flex items-center gap-2 text-xs">
                    <span className="w-44 truncate text-slate-600">{g.name}</span>
                    <div className="relative h-1.5 flex-1 rounded-full bg-slate-100"><div className="absolute inset-y-0 left-0 rounded-full bg-emerald-500" style={{ width: `${(g.size / data.known_groups[0].size) * 100}%` }} /></div>
                    <span className="w-6 text-right font-mono tabular">{g.size}</span>
                  </li>
                ))}
              </ul>
            </Card>
          </div>
        </div>
      ))}

      <Drawer open={!!selCluster && !obs} onClose={() => setSelCluster(null)} title={selCluster ? (selCluster.tag ?? selCluster.name) : ''} subtitle={selCluster ? `${selCluster.size} observations · ${selCluster.id}` : ''} width="max-w-2xl">
        {selCluster && <ClusterDetail c={selCluster} onOpen={openObs} onTagged={load} />}
      </Drawer>
      <Drawer open={!!obs} onClose={() => setObs(null)} title={obs ? <span className="flex items-center gap-2">{obs.id}<BucketBadge bucket={obs.bucket} /></span> : ''} subtitle="Observation detail">
        {obs && <ObservationView obs={obs} compact onOpen={openObs} onChange={(o) => { setObs(o); load() }} />}
      </Drawer>
    </>
  )
}

/** How close the unfamiliar observations are to the number HDBSCAN needs. */
function ClusterProgress({ have, need, clusters }: { have: number; need: number; clusters: number }) {
  return (
    <div className="mb-3">
      <div className="flex items-baseline justify-between text-xs"><span className="text-slate-600">{clusters ? 'Unknowns compared' : have < need ? 'Unknowns needed for a cluster' : `Unknowns compared, no ${need} alike yet`}</span><span className="font-mono font-semibold tabular">{clusters || have > need ? have : `${have} / ${need}`}</span></div>
      <div role="progressbar" aria-valuemin={0} aria-valuemax={need} aria-valuenow={Math.min(have, need)} aria-label="Unknowns needed for a cluster" className="mt-1.5 flex gap-1">
        {Array.from({ length: need }, (_, i) => <span key={i} className={cx('h-1.5 flex-1 rounded-full', i < have ? 'bg-indigo-500' : 'bg-slate-200')} />)}
      </div>
    </div>
  )
}

function ClusterDetail({ c, onOpen, onTagged }: { c: Cluster; onOpen: (id: string) => void; onTagged: () => void }) {
  const [name, setName] = useState(c.tag ?? '')
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const [members, setMembers] = useState<{ id: string; bucket: Bucket; site: string | null; priority: number; created_at: string }[]>([])
  useEffect(() => {
    api.observations({ q: '', limit: '2000' }).then((r) => setMembers(r.items.filter((i) => i.cluster_id === c.id)))
  }, [c.id])
  const preview = c.members[0]
  const save = async () => {
    setBusy(true); setMsg(null)
    try { const r = await api.tagCluster(c.id, name, note); setMsg(`Tagged ${r.updated} observations. A learned prototype was added to ChromaDB, so future matches route to "${name}".`); onTagged() } catch (e) { setMsg((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-3 gap-3">
        <Stat k="Observations" v={String(c.size)} />
        <Stat k="Mean novelty" v={num(c.mean_novelty)} />
        <Stat k="Dominant freq." v={fmtHz(c.dominant_hz)} />
        <Stat k="Habitats" v={c.habitats.join(', ') || '—'} />
        <Stat k="Sites" v={c.sites.join(', ') || '—'} />
        <Stat k="Elevation" v={c.elevation_range ? `${Math.round(c.elevation_range[0])}–${Math.round(c.elevation_range[1])} m` : '—'} />
      </div>
      {preview && (
        <Card title="Representative call" subtitle={`Highest-priority member · ${preview}`}>
          <AcousticPanel observationId={preview} audioUrl={`/api/observations/${preview}/media/audio`} />
        </Card>
      )}
      <Card title="Tag / verify cluster" subtitle="Human-in-the-loop active learning">
        <div className="space-y-2">
          <input className="input" placeholder="Working name, e.g. Raorchestes sp. 'Avalanche trill'" value={name} onChange={(e) => setName(e.target.value)} />
          <input className="input" placeholder="Note (optional)" value={note} onChange={(e) => setNote(e.target.value)} />
          <Button variant="primary" disabled={name.length < 2} loading={busy} onClick={save}><Tag className="h-3.5 w-3.5" />Save tag</Button>
          {msg && <p className="text-xs text-slate-600">{msg}</p>}
        </div>
      </Card>
      <Card title="Members" subtitle="Click to inspect">
        {members.length === 0 ? <Spinner /> : (
          <ul className="divide-y divide-line">
            {members.map((m) => (
              <li key={m.id}><button onClick={() => onOpen(m.id)} className="flex w-full items-center justify-between gap-3 py-2 text-left text-sm hover:bg-slate-50">
                <span className="font-mono text-xs text-forest-700">{m.id}</span><span className="flex-1 truncate text-slate-600">{m.site}</span>
                <span className="font-mono text-xs tabular">{num(m.priority)}</span>
              </button></li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  )
}

function Stat({ k, v }: { k: string; v: string }) {
  return <div className="rounded-lg border border-line bg-white px-3 py-2"><div className="text-[11px] uppercase tracking-wide text-slate-400">{k}</div><div className="truncate text-sm font-medium" title={v}>{v}</div></div>
}

