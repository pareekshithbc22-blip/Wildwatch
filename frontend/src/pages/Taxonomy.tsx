import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ChevronDown, ChevronRight, CircleHelp, GitBranch, Mountain, ScanSearch, Search, Sparkles, Sun, Utensils } from 'lucide-react'
import { api, type TaxFamily, type TaxonomyTree, type TaxSpecies } from '../lib/api'
import { loadError, useAutoRefresh } from '../lib/data'
import { CardThumb, type Look } from '../components/SpeciesPhoto'
import { Card, ErrorNote, IucnBadge, PageHeader, Pill, Segmented, Spinner, cx } from '../components/ui'

const MAX_ELEV = 2800

const lookOf = (s: TaxSpecies): Look => ({ name: s.common, cls: s.class, novel: s.key.startsWith('novel:'), sound: s.key === 'ambiguous:unnamed' })
const total = (s: TaxSpecies) => s.observation_ids.length
const totalOf = (f: TaxFamily) => f.detections + f.ambiguous_detections + f.novel_detections

/** Keep only what has actually been detected, in any bucket. */
function detectedOnly(d: TaxonomyTree): TaxonomyTree {
  const species = d.species.filter((s) => total(s) > 0)
  const families = d.families.map((f) => ({ ...f, species: f.species.filter((id) => species.some((s) => s.id === id)) })).filter((f) => f.species.length > 0)
  return { ...d, species, families }
}

function UnconfirmedBadge() {
  return <Pill tone="amber"><CircleHelp className="h-3 w-3" />Unconfirmed / Unknown</Pill>
}

export default function Taxonomy() {
  const [data, setData] = useState<TaxonomyTree | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [cls, setCls] = useState<string>('all')
  const [q, setQ] = useState('')
  const [sel, setSel] = useState<string | null>(null)
  const [closed, setClosed] = useState<Set<string>>(new Set())
  useAutoRefresh(() => api.taxonomy().then((raw) => {
      if (raw.placed == null) throw new Error('404')
      const d = detectedOnly(raw)
      setData(d); setErr(null)
      setSel((s) => (s && d.families.some((f) => f.id === s) ? s : d.families.slice().sort((a, b) => totalOf(b) - totalOf(a))[0]?.id ?? null))
    }).catch((e: Error) => setErr(loadError(e))))

  const tree = useMemo(() => {
    if (!data) return []
    const ql = q.toLowerCase()
    const fams = data.families.filter((f) => cls === 'all' || f.class === cls)
    const byClass = new Map<string, Map<string, TaxFamily[]>>()
    fams.forEach((f) => {
      const members = data.species.filter((s) => f.species.includes(s.id))
      const hit = !ql || `${f.family} ${f.common} ${f.order}`.toLowerCase().includes(ql) || members.some((s) => `${s.common} ${s.scientific} ${s.genus}`.toLowerCase().includes(ql))
      if (!hit) return
      const o = byClass.get(f.class) ?? new Map<string, TaxFamily[]>()
      o.set(f.order, [...(o.get(f.order) ?? []), f])
      byClass.set(f.class, o)
    })
    return [...byClass.entries()].map(([c, orders]) => ({ c, orders: [...orders.entries()].map(([o, fs]) => ({ o, fs })) }))
  }, [data, cls, q])

  const family = data?.families.find((f) => f.id === sel) ?? null
  const classLabel: Record<string, string> = Object.fromEntries((data?.families ?? []).map((f) => [f.class, f.class_common]))
  const classes = Object.keys(classLabel)
  const toggle = (k: string) => setClosed((s) => { const n = new Set(s); if (n.has(k)) n.delete(k); else n.add(k); return n })
  const unconfirmed = data?.species.filter((s) => s.unconfirmed).reduce((n, s) => n + total(s), 0) ?? 0

  return (
    <>
      <PageHeader eyebrow="Biology" title="Taxonomy & lineage"
        description="Every animal WildWatch has detected, placed in the tree of life from class down to species. A detection without an exact place goes under Unknown / Undetermined in the closest group, with a badge."
        actions={<div className="relative"><Search className="absolute left-2.5 top-2.5 h-4 w-4 text-slate-400" /><input className="input w-64 pl-8" placeholder="Family, genus or species" value={q} onChange={(e) => setQ(e.target.value)} /></div>} />
      <ErrorNote error={err} />
      {!data ? !err && <Card><Spinner label="Building the tree…" /></Card> : data.families.length === 0 ? <EmptyTree noise={data.noise} /> : (
        <>
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
            <Segmented value={cls} onChange={setCls} options={[{ value: 'all', label: 'All classes' }, ...classes.map((c) => ({ value: c, label: classLabel[c] }))]} />
            <span className="text-xs text-slate-500">{data.placed} {data.placed === 1 ? 'detection' : 'detections'} on the tree · {unconfirmed} unconfirmed{data.noise > 0 && ` · ${data.noise} noise ${data.noise === 1 ? 'observation holds no animal and stays' : 'observations hold no animal and stay'} in the Atlas only`}</span>
          </div>
          <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_400px]">
            <Card title="Taxonomic hierarchy" subtitle="Class → Order → Family → Genus → Species">
              {tree.length === 0 ? <p className="text-sm text-slate-500">Nothing matches that search.</p> : (
                <div className="space-y-4">
                  {tree.map(({ c, orders }) => (
                    <div key={c}>
                      <button onClick={() => toggle(c)} className="flex w-full items-center gap-2 text-left">
                        {closed.has(c) ? <ChevronRight className="h-4 w-4 text-slate-400" /> : <ChevronDown className="h-4 w-4 text-slate-400" />}
                        <span className="text-[11px] uppercase tracking-wide text-slate-400">Class</span>
                        <span className="font-semibold">{c}</span><span className="text-sm text-slate-500">· {classLabel[c]}</span>
                      </button>
                      {!closed.has(c) && (
                        <div className="ml-2 mt-2 space-y-3 border-l border-line pl-4">
                          {orders.map(({ o, fs }) => (
                            <div key={o}>
                              <div className="flex items-center gap-2 text-sm"><span className="text-[11px] uppercase tracking-wide text-slate-400">Order</span><span className="font-medium">{o}</span></div>
                              <div className="ml-1 mt-1.5 space-y-2 border-l border-line pl-4">
                                {fs.map((f) => <FamilyRow key={f.id} f={f} data={data} active={sel === f.id} onSelect={() => setSel(f.id)} />)}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </Card>
            <div className="space-y-4 xl:sticky xl:top-20 xl:self-start">
              {family ? <FamilyDetail f={family} data={data} /> : <Card><p className="text-sm text-slate-500">Choose a family to see its members and shared traits.</p></Card>}
            </div>
          </div>
        </>
      )}
    </>
  )
}

function EmptyTree({ noise }: { noise: number }) {
  return (
    <Card>
      <div className="mx-auto flex max-w-md flex-col items-center py-14 text-center">
        <span className="flex h-12 w-12 items-center justify-center rounded-2xl bg-forest-50 text-forest-600"><GitBranch className="h-6 w-6" /></span>
        <h2 className="mt-4 text-lg font-semibold tracking-tight">No species identified yet</h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-500">
          As you analyse observations, every identified species appears here in its place in the tree of life, from class down to species. Unknown detections go under the closest group.
          {noise > 0 && <> The {noise} noise {noise === 1 ? 'observation' : 'observations'} saved so far {noise === 1 ? 'holds' : 'hold'} no animal.</>}
        </p>
        <Link to="/identify" className="mt-6 inline-flex items-center gap-2 rounded-lg bg-forest-700 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-forest-800">
          <ScanSearch className="h-4 w-4" />Identify an observation
        </Link>
      </div>
    </Card>
  )
}

function FamilyRow({ f, data, active, onSelect }: { f: TaxFamily; data: TaxonomyTree; active: boolean; onSelect: () => void }) {
  const members = data.species.filter((s) => f.species.includes(s.id)).sort((a, b) => Number(a.estimated) - Number(b.estimated) || total(b) - total(a))
  return (
    <div className={cx('rounded-xl border transition-colors', active ? 'border-forest-300 bg-forest-50/40' : 'border-line bg-white hover:border-forest-200')}>
      <button onClick={onSelect} className="flex w-full flex-wrap items-center gap-x-2 gap-y-1 px-3 py-2.5 text-left">
        <span className="text-[11px] uppercase tracking-wide text-slate-400">Family</span>
        <span className="font-semibold">{f.family}</span>
        <span className="truncate text-sm text-slate-500">· {f.common}</span>
        <span className="ml-auto flex shrink-0 items-center gap-2">
          {f.novel_detections > 0 && <Pill tone="indigo"><Sparkles className="h-3 w-3" />{f.novel_detections} unknown</Pill>}
          <span className="font-mono text-xs text-slate-500">{totalOf(f)} det.</span>
        </span>
      </button>
      <ul className="space-y-1 px-3 pb-2.5">
        {members.map((s) => (
          <li key={s.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg px-1 py-1 text-sm">
            <CardThumb picture={s.picture} look={lookOf(s)} />
            <span className="min-w-0 flex-1">
              <span className="block truncate font-medium">{s.common}</span>
              <span className={cx('block truncate text-xs text-slate-500', !!s.scientific && 'italic')}>{s.scientific ?? (f.determined ? `closest to ${f.family}` : f.order !== f.family ? `closest to ${f.order}` : f.class !== f.family ? `closest to ${f.class}` : 'no close match')}</span>
            </span>
            {s.unconfirmed ? <UnconfirmedBadge /> : s.iucn && <IucnBadge code={s.iucn} />}
            <span className="w-8 text-right font-mono text-xs tabular">{total(s)}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function FamilyDetail({ f, data }: { f: TaxFamily; data: TaxonomyTree }) {
  const members = data.species.filter((s) => f.species.includes(s.id)).sort((a, b) => total(b) - total(a))
  return (
    <>
      <Card title={<span className="flex items-center gap-2"><GitBranch className="h-4 w-4 text-forest-600" />{f.family}</span>} subtitle={`${f.common} · ${f.class} › ${f.order}`}
        action={!f.determined ? <UnconfirmedBadge /> : f.reference ? <Pill tone="indigo">Reference family</Pill> : <Pill tone="forest">{members.filter((m) => !m.estimated).length} identified</Pill>}>
        <p className="text-sm leading-relaxed text-slate-600">{f.traits ?? (f.determined ? 'No trait notes are stored for this family, because it is outside the reference catalogue.' : 'These detections could not be placed in a family. They sit under the closest group that is known.')}</p>
        {f.traits && <dl className="mt-4 space-y-3 text-sm">
          <div className="flex items-start gap-2"><Utensils className="mt-0.5 h-4 w-4 text-slate-400" /><dt className="w-24 shrink-0 text-slate-500">Diet</dt><dd>{f.diet}</dd></div>
          <div className="flex items-start gap-2"><Sun className="mt-0.5 h-4 w-4 text-slate-400" /><dt className="w-24 shrink-0 text-slate-500">Activity</dt>
            <dd className="flex flex-wrap gap-1">{(f.active.length ? f.active : ['—']).map((a) => <span key={a} className="rounded-md bg-slate-100 px-1.5 py-0.5 text-xs capitalize">{a}</span>)}</dd></div>
          <div className="flex items-start gap-2"><Mountain className="mt-0.5 h-4 w-4 text-slate-400" /><dt className="w-24 shrink-0 text-slate-500">Elevation</dt>
            <dd className="flex-1">{f.elev_range ? (
              <>
                <div className="font-mono text-xs">{f.elev_range[0].toLocaleString()}–{f.elev_range[1].toLocaleString()} m</div>
                <div className="relative mt-1 h-1.5 rounded-full bg-slate-100"><div className="absolute inset-y-0 rounded-full bg-forest-500" style={{ left: `${(f.elev_range[0] / MAX_ELEV) * 100}%`, width: `${((Math.min(f.elev_range[1], MAX_ELEV) - f.elev_range[0]) / MAX_ELEV) * 100}%` }} /></div>
              </>
            ) : '—'}</dd></div>
          <div className="flex items-start gap-2"><span className="mt-0.5 h-4 w-4" /><dt className="w-24 shrink-0 text-slate-500">Forest habitat</dt>
            <dd className="flex flex-wrap gap-1">{(f.habitats.length ? f.habitats : ['—']).map((h) => <span key={h} className="rounded-md border border-line px-1.5 py-0.5 text-xs">{h}</span>)}</dd></div>
        </dl>}
        <div className="mt-4 grid grid-cols-3 gap-2">
          <div className="rounded-lg bg-slate-50 px-3 py-2"><div className="font-mono text-lg font-semibold tabular">{f.detections}</div><div className="text-[11px] text-slate-500">known</div></div>
          <div className="rounded-lg bg-amber-50/70 px-3 py-2"><div className="font-mono text-lg font-semibold tabular text-amber-800">{f.ambiguous_detections}</div><div className="text-[11px] text-slate-500">ambiguous</div></div>
          <div className="rounded-lg bg-indigo-50/60 px-3 py-2"><div className="font-mono text-lg font-semibold tabular text-indigo-700">{f.novel_detections}</div><div className="text-[11px] text-slate-500">unfamiliar</div></div>
        </div>
      </Card>
      {members.length > 0 && (
        <Card title="Detected here" subtitle="Open an observation to see its evidence">
          <ul className="divide-y divide-line">
            {members.map((s) => (
              <li key={s.id} className="py-2"><div className="flex items-center gap-3">
                <CardThumb picture={s.picture} look={lookOf(s)} className="h-10 w-10" />
                <div className="min-w-0 flex-1"><div className="truncate text-sm font-medium">{s.common}{s.endemic && <span className="ml-1.5 text-[11px] font-normal text-forest-600">endemic</span>}</div><div className="truncate text-xs italic text-slate-500">{s.scientific}</div></div>
                {s.iucn && <IucnBadge code={s.iucn} />}
                <span className="w-8 text-right font-mono text-sm tabular">{total(s)}</span></div>
                <Ids ids={s.observation_ids} />
              </li>
            ))}
          </ul>
        </Card>
      )}
    </>
  )
}

function Ids({ ids }: { ids: string[] }) {
  return (
    <div className="mt-2 flex flex-wrap gap-1.5">
      {ids.slice(0, 12).map((id) => <Link key={id} to={`/obs/${id}`} className="rounded-md border border-line bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-forest-700 hover:border-forest-300">{id}</Link>)}
      {ids.length > 12 && <span className="py-0.5 text-xs text-slate-500">+{ids.length - 12} more in the Species Atlas</span>}
    </div>
  )
}
