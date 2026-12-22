import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, Mountain, Search, SearchX, Sparkles, Sun, Telescope } from 'lucide-react'
import { CardPhoto, type Look } from '../components/SpeciesPhoto'
import { useSpecies } from '../lib/useSpecies'
import { loadError, refreshObservations, useAutoRefresh, useObservations } from '../lib/data'
import { api, type Atlas, type AtlasCard, type CardPicture, type SpeciesList } from '../lib/api'
import { fmtDate, fmtHz } from '../lib/format'
import { Drawer } from '../components/Drawer'
import { UnknownClusters } from '../components/UnknownClusters'
import { BucketBadge, Card, Empty, ErrorNote, IucnBadge, PageHeader, Pill, Segmented, Spinner, cx } from '../components/ui'

const MAX_ELEV = 2800
type Entry = SpeciesList['species'][number] & { card?: AtlasCard; unlisted?: boolean; novel?: boolean }

const subtitleOf = (s: Entry) => s.is_noise ? 'Environmental noise' : s.card?.scientific ? s.card.scientific
  : s.id.startsWith('novel:') ? 'No matching species' : s.id === 'ambiguous:unnamed' ? 'No clear candidate' : 'Not in the reference catalogue'
const lookOf = (s: Entry): Look => ({ name: s.common, cls: s.card?.class ?? { Mammal: 'Mammalia', Bird: 'Aves' }[s.taxon], noise: s.is_noise, novel: s.id.startsWith('novel:'), sound: s.id === 'ambiguous:unnamed' })
/** A species from the catalogue that was not detected still has its bundled photo. */
const pictureOf = (s: Entry): CardPicture | null => s.card?.picture ?? (s.is_noise ? null : { upload: null, pending: false, reference: { url: `/species/${s.id}.jpg`, bundled: true, credit: 'Wikimedia Commons contributors', source: 'Wikimedia Commons' } })

export default function Species() {
  const { species: catalogue } = useSpecies()
  const { rows } = useObservations()
  const [atlas, setAtlas] = useState<Atlas | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [taxon, setTaxon] = useState<'all' | 'Mammal' | 'Bird' | 'Novel' | 'Noise'>('all')
  const [q, setQ] = useState('')
  const [open, setOpen] = useState<string | null>(null)

  const waiting = !!atlas?.cards.some((c) => c.picture.pending)
  useAutoRefresh(() => api.atlas().then((a) => {
    setAtlas(a); setErr(null)
    if (rows && a.total !== rows.length) refreshObservations().catch(() => undefined)
  }).catch((e: Error) => setErr(loadError(e))), waiting ? 2500 : 8000)

  // One entry per atlas card, plus the reference species without a detection, which only a search shows.
  // Other animals, unfamiliar ones and noise have no range, habitat or Red List details.
  const species = useMemo<Entry[]>(() => {
    if (!catalogue.length || !atlas) return []
    const cards = new Map(atlas.cards.map((c) => [c.key, c]))
    return [
      ...catalogue.map((s) => ({ ...s, card: cards.get(s.id), novel: !!cards.get(s.id)?.buckets.unknown })),
      ...atlas.cards.filter((c) => !catalogue.some((s) => s.id === c.key)).map((c) => ({
        id: c.key, common: c.name, scientific: c.scientific ?? '', taxon: c.group, card: c, novel: !!c.buckets.unknown, iucn: '', iucn_label: '',
        elev_range: [], habitats: [], active: [], endemic: false, is_noise: c.is_noise, audio_band: [0, 0], unlisted: true,
      })),
    ]
  }, [catalogue, atlas])
  // Cards are hidden by default: show only species that have real detections,
  // or, while the user is searching, matching entries from the reference catalogue.
  const query = q.trim().toLowerCase()
  const searching = query.length > 0
  const pool = species.filter((s) => searching ? `${s.common} ${s.scientific}`.toLowerCase().includes(query) : !!s.card)
  const list = pool.filter((s) => (taxon === 'all' ? !s.is_noise : taxon === 'Noise' ? s.is_noise : taxon === 'Novel' ? !!s.novel : s.taxon === taxon && !s.is_noise))
    .sort((a, b) => (b.card?.count ?? 0) - (a.card?.count ?? 0))
  const sel = species.find((s) => s.id === open)
  const selRows = rows?.filter((r) => r.atlas_key === open).sort((a, b) => b.created_at.localeCompare(a.created_at)) ?? []
  const kind = { all: 'species', Mammal: 'mammals', Bird: 'birds', Novel: 'unfamiliar animals', Noise: 'noise classes' }[taxon]
  const counts = { Novel: pool.filter((s) => s.novel).length, all: pool.filter((s) => !s.is_noise).length, Mammal: pool.filter((s) => s.taxon === 'Mammal' && !s.is_noise).length, Bird: pool.filter((s) => s.taxon === 'Bird' && !s.is_noise).length, Noise: pool.filter((s) => s.is_noise).length }

  return (
    <>
      <PageHeader eyebrow="Ecology" title="Species atlas" description={<>The taxonomic reference WildWatch reasons with: Red List status, elevation range, habitats and activity periods, set against every detection. Unfamiliar animals and environmental noise have their own cards. Identifying an animal again adds to its card. Out-of-range detections are what the plausibility check flags. <span className="text-slate-400">Reference photos: Wikimedia Commons and iNaturalist (open a card for the credit).</span></>}
        actions={<div className="relative"><Search className="absolute left-2.5 top-2.5 h-4 w-4 text-slate-400" /><input className="input w-64 pl-8" placeholder="Common or scientific name" value={q} onChange={(e) => setQ(e.target.value)} /></div>} />
      <div className="mb-5"><Segmented value={taxon} onChange={setTaxon} options={[{ value: 'all', label: `All species · ${counts.all}` }, { value: 'Mammal', label: `Mammals · ${counts.Mammal}` }, { value: 'Bird', label: `Birds · ${counts.Bird}` }, { value: 'Novel', label: `Unfamiliar · ${counts.Novel}` }, { value: 'Noise', label: `Noise classes · ${counts.Noise}` }]} /></div>
      {err && <div className="mb-5"><ErrorNote error={err} /></div>}
      {!species.length ? !err && <Card><Spinner label="Loading taxonomy…" /></Card> : !searching && pool.length === 0 ? (
        <Empty icon={<Telescope className="h-10 w-10" />} title="No species detected yet">
          Species cards will appear here after you identify an image, audio or video. Or search above to look up a species in the reference catalogue.
          <div className="mt-5">
            <Link to="/identify" className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-forest-700 bg-forest-700 px-3.5 text-sm font-medium text-white transition-colors hover:bg-forest-800">
              Start identifying<ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </Empty>
      ) : list.length === 0 ? (
        <Empty icon={<SearchX className="h-10 w-10" />} title={searching ? `No ${kind} match “${q.trim()}”` : `No ${kind} detected yet`}>
          {searching ? 'Try another common or scientific name, or switch the filter above.' : 'Switch the filter above to see what has been detected so far.'}
        </Empty>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {list.map((s) => {
            const st = s.card
            return (
              <button key={s.id} onClick={() => setOpen(s.id)} className="card-shadow group flex flex-col rounded-2xl border border-line bg-white p-5 text-left transition-all hover:-translate-y-0.5 hover:border-forest-200 hover:shadow-lg animate-rise">
                <div className="flex items-start gap-3">
                  <CardPhoto picture={pictureOf(s)} look={lookOf(s)} className="h-16 w-16" />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2"><span className="truncate font-semibold">{s.common}</span>{!s.is_noise && !s.unlisted && <IucnBadge code={s.iucn} />}</div>
                    <div className={cx('truncate text-sm text-slate-500', !!s.scientific && !s.is_noise && 'italic')}>{s.is_noise || s.unlisted ? subtitleOf(s) : s.scientific}</div>
                    {st && <div className="mt-1 text-xs text-slate-400">Last seen {fmtDate(st.last_seen)}</div>}
                  </div>
                  <div className="text-right"><div className="font-mono text-xl font-semibold tabular">{st?.count ?? 0}</div><div className="text-[10px] uppercase tracking-wide text-slate-400">{st?.count === 1 ? 'detection' : 'detections'}</div></div>
                </div>
                {st && (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {(['known', 'ambiguous', 'unknown', 'noise'] as const).map((b) => st.buckets[b] && <span key={b} className="flex items-center gap-1"><BucketBadge bucket={b} /><span className="font-mono text-xs text-slate-500">×{st.buckets[b]}</span></span>)}
                  </div>
                )}
                {!s.is_noise && !s.unlisted && (
                  <>
                    <div className="mt-4">
                      <div className="mb-1 flex justify-between text-[11px] text-slate-400"><span className="flex items-center gap-1"><Mountain className="h-3 w-3" />Elevation range</span><span className="font-mono">{s.elev_range[0]}–{s.elev_range[1]} m</span></div>
                      <div className="relative h-5 rounded-md bg-slate-50">
                        <div className="absolute inset-y-1 rounded bg-forest-100" style={{ left: `${(s.elev_range[0] / MAX_ELEV) * 100}%`, width: `${((Math.min(MAX_ELEV, s.elev_range[1]) - s.elev_range[0]) / MAX_ELEV) * 100}%` }} />
                        {st?.elevations.map((e, i) => <span key={i} className={cx('absolute top-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full ring-1 ring-white', e < s.elev_range[0] || e > s.elev_range[1] ? 'bg-red-500' : 'bg-forest-600')} style={{ left: `${(Math.min(MAX_ELEV, e) / MAX_ELEV) * 100}%`, opacity: 0.75 }} />)}
                      </div>
                    </div>
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {s.endemic && <Pill tone="forest"><Sparkles className="h-3 w-3" />W. Ghats endemic</Pill>}
                      {s.habitats.slice(0, 3).map((h) => <Pill key={h}>{h}</Pill>)}{s.habitats.length > 3 && <Pill>+{s.habitats.length - 3}</Pill>}
                    </div>
                    <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
                      <span className="flex items-center gap-1"><Sun className="h-3 w-3" />{s.active.join(' · ')}</span>
                      {s.audio_band[1] > 0 && <span className="font-mono">{fmtHz(s.audio_band[0])}–{fmtHz(s.audio_band[1])}</span>}
                    </div>
                  </>
                )}
              </button>
            )
          })}
        </div>
      )}
      <UnknownClusters className="mt-8" />
      <Credits />
      <Drawer open={!!sel} onClose={() => setOpen(null)} title={sel ? <span className="flex items-center gap-2">{sel.common}{!sel.is_noise && !sel.unlisted && <IucnBadge code={sel.iucn} />}</span> : ''} subtitle={sel && (sel.is_noise || sel.unlisted) ? subtitleOf(sel) : `${sel?.scientific} · ${sel?.iucn_label}`}>
        {sel && (
          <div className="space-y-5">
            <CardPhoto picture={pictureOf(sel)} look={lookOf(sel)} className="h-56 w-full" credit />
            <div className="grid grid-cols-3 gap-3">
              <MiniStat k="Detections" v={sel.card?.count ?? 0} />
              <MiniStat k="Sites" v={sel.card?.sites ?? 0} />
              <MiniStat k="Out of range" v={selRows.filter((r) => r.flags.length).length} />
            </div>
            <Card title="Detections" subtitle="Newest first · open one to see its evidence">
              <ul className="-my-2 divide-y divide-line">
                {selRows.slice(0, 40).map((r) => (
                  <li key={r.id}><Link to={`/obs/${r.id}`} className="flex items-center gap-3 py-2 text-sm hover:text-forest-700">
                    <span className="font-mono text-xs text-slate-400">{r.id}</span><span className="flex-1 truncate">{[fmtDate(r.created_at), r.site, r.habitat].filter(Boolean).join(' · ')}</span>
                    <span className="font-mono text-xs">{r.elevation ? `${Math.round(r.elevation)} m` : ''}</span><BucketBadge bucket={r.bucket} />
                  </Link></li>
                ))}
                {selRows.length === 0 && <li className="py-4 text-sm text-slate-500">No detections yet.</li>}
              </ul>
            </Card>
          </div>
        )}
      </Drawer>
    </>
  )
}

function MiniStat({ k, v }: { k: string; v: React.ReactNode }) {
  return <div className="rounded-xl border border-line bg-white p-3"><div className="text-xs text-slate-500">{k}</div><div className="mt-1 font-mono text-xl font-semibold tabular">{v}</div></div>
}

function Credits() {
  const [c, setC] = useState<Record<string, { file: string; page: string; license?: string; author?: string }> | null>(null)
  const [open, setOpen] = useState(false)
  return (
    <div className="mt-8 text-xs text-slate-500">
      <button className="hover:text-ink" onClick={() => { setOpen(!open); if (!c) fetch('/species/credits.json').then((r) => r.json()).then(setC).catch(() => setC({})) }}>{open ? 'Hide' : 'Show'} photo credits</button>
      {open && c && <ul className="mt-2 grid gap-1 sm:grid-cols-2">{Object.entries(c).map(([id, x]) => <li key={id}><a className="hover:underline" href={x.page} target="_blank" rel="noreferrer">{x.file.replace(/_/g, ' ')}</a>{x.author ? ` · ${x.author}` : ''}{x.license ? ` · ${x.license}` : ''}</li>)}</ul>}
    </div>
  )
}
