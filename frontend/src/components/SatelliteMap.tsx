import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { ArrowRight, Trees } from 'lucide-react'
import { api, type ForestRegion, type Summary } from '../lib/api'
import { BUCKETS, BUCKET_META } from '../lib/format'
import { BucketBadge, cx } from './ui'

/** One fast, key-less satellite layer (Esri World Imagery). */
const IMAGERY = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
const INDIA: [number, number] = [20.5937, 78.9629]

/** Quick-jump buttons; every other reserve sits in the "More reserves" menu. */
const QUICK: { label: string; region?: string; c?: [number, number]; z: number }[] = [
  { label: 'All India', c: INDIA, z: 5 },
  { label: 'Nilgiri Biosphere', c: [11.5, 76.6], z: 9 },
  { label: 'Mudumalai', region: 'Mudumalai Tiger Reserve', z: 11 },
  { label: 'Bandipur', region: 'Bandipur Tiger Reserve', z: 11 },
  { label: 'Nagarhole', region: 'Nagarhole National Park', z: 11 },
  { label: 'Silent Valley', region: 'Silent Valley National Park', z: 12 },
  { label: 'Western Ghats', c: [12.6, 75.6], z: 7 },
  { label: 'Periyar', region: 'Periyar Tiger Reserve', z: 11 },
  { label: 'Jim Corbett', region: 'Jim Corbett National Park', z: 11 },
  { label: 'Kaziranga', region: 'Kaziranga National Park', z: 11 },
  { label: 'Gir', region: 'Gir National Park', z: 11 },
  { label: 'Kanha', region: 'Kanha Tiger Reserve', z: 11 },
  { label: 'Sundarbans', region: 'Sundarbans Tiger Reserve', z: 10 },
]

const esc = (s: unknown) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!))

function popupHtml(r: Summary, g?: ForestRegion) {
  const m = BUCKET_META[r.bucket]
  const name = r.label_name ?? r.cluster_name ?? m.short
  const row = (k: string, v: string, text = false) => `<div class="ww-row"><span>${k}</span><b${text ? ' class="t"' : ''}>${v}</b></div>`
  return `<div class="ww-pop">
    <div class="ww-pill" style="--c:${m.color}"><i></i>${esc(m.label)}</div>
    <div class="ww-name">${esc(name)}</div>
    ${g ? `<div class="ww-forest"><b>${esc(g.name)}</b><span>${esc(g.forest_type)} · ${esc(g.zone)}</span></div>` : ''}
    ${row('Elevation', r.elevation != null ? `${Math.round(r.elevation).toLocaleString()} m` : '—')}
    ${row('Habitat', esc(r.habitat ?? '—'), true)}
    ${row('Confidence', r.certainty.toFixed(2))}
    ${row('Location', `${r.lat!.toFixed(4)}, ${r.lon!.toFixed(4)}`)}
    <a class="ww-open" data-obs="${esc(r.id)}" href="/obs/${esc(r.id)}">Open observation →</a>
  </div>`
}

export function SatelliteMap({ points, focusId, height = 560 }: { points: Summary[]; focusId?: string | null; height?: number }) {
  const el = useRef<HTMLDivElement>(null)
  const map = useRef<L.Map | null>(null)
  const layer = useRef<L.LayerGroup | null>(null)
  const rings = useRef<L.LayerGroup | null>(null)
  const markers = useRef(new Map<string, L.CircleMarker>())
  const focused = useRef<string | null>(null)
  const moving = useRef(false)
  const [active, setActive] = useState('All India')
  const [regions, setRegions] = useState<ForestRegion[]>([])
  const [selId, setSelId] = useState<string | null>(null)
  const nav = useNavigate()
  const byName = useMemo(() => new Map(regions.map((g) => [g.name, g])), [regions])

  useEffect(() => { api.forests().then((r) => setRegions(r.regions)).catch(() => undefined) }, [])

  // create once
  useEffect(() => {
    if (!el.current || map.current) return
    const m = L.map(el.current, { center: INDIA, zoom: 5, minZoom: 4, maxZoom: 18, preferCanvas: true, zoomControl: true })
    L.tileLayer(IMAGERY, { maxZoom: 19, keepBuffer: 2, updateWhenIdle: true, updateWhenZooming: false, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics' }).addTo(m)
    rings.current = L.layerGroup().addTo(m)
    layer.current = L.layerGroup().addTo(m)
    m.on('popupopen', (e) => {
      const a = (e.popup.getElement() as HTMLElement | undefined)?.querySelector<HTMLAnchorElement>('a[data-obs]')
      a?.addEventListener('click', (ev) => { ev.preventDefault(); nav(`/obs/${a.dataset.obs}`) })
    })
    map.current = m
    return () => { m.remove(); map.current = null; focused.current = null }
  }, [nav])

  // reserve outlines (approximate radius), labelled on hover
  useEffect(() => {
    const g = rings.current
    if (!g) return
    g.clearLayers()
    regions.forEach((r) => {
      L.circle([r.lat, r.lon], { radius: r.r_km * 1000, color: '#34D399', weight: 1.2, opacity: 0.75, fillColor: '#34D399', fillOpacity: 0.06, dashArray: '4 4' })
        .bindTooltip(`<b>${esc(r.name)}</b><br>${esc(r.forest_type)}`, { sticky: true, className: 'ww-tip' })
        .addTo(g)
    })
  }, [regions])

  // (re)plot markers whenever observations change
  useEffect(() => {
    const g = layer.current
    if (!g) return
    g.clearLayers()
    markers.current.clear()
    const order = (b: string) => ['noise', 'known', 'ambiguous', 'unknown'].indexOf(b)
    ;[...points].filter((r) => r.lat != null && r.lon != null).sort((a, b) => order(a.bucket) - order(b.bucket)).forEach((r) => {
      const c = BUCKET_META[r.bucket].color
      const mk = L.circleMarker([r.lat!, r.lon!], { radius: r.bucket === 'unknown' ? 7 : 6, color: '#FFFFFF', weight: 1.5, fillColor: c, fillOpacity: r.bucket === 'noise' ? 0.6 : 0.95 })
        .bindPopup(popupHtml(r, r.region ? byName.get(r.region) : undefined), { closeButton: true, maxWidth: 280, className: 'ww-popup' })
        .on('click', () => setSelId(r.id))
      mk.addTo(g)
      markers.current.set(r.id, mk)
    })
    if (focused.current && map.current && !moving.current) markers.current.get(focused.current)?.openPopup()
  }, [points, byName])

  // fly to a newly identified observation
  useEffect(() => {
    const m = map.current
    if (!m || !focusId || focused.current === focusId) return
    const mk = markers.current.get(focusId)
    if (!mk) return
    focused.current = focusId
    setSelId(focusId)
    const ll = mk.getLatLng()
    const pulse = L.marker(ll, { icon: L.divIcon({ className: '', html: '<span class="ww-pulse"></span>', iconSize: [16, 16] }), interactive: false }).addTo(m)
    moving.current = true
    m.once('moveend', () => { moving.current = false; markers.current.get(focusId)?.openPopup() })
    m.flyTo(ll, 13, { duration: 1.4 })
    setActive('')
    const t = setTimeout(() => pulse.remove(), 12000)
    return () => clearTimeout(t)
  }, [focusId, points])

  const jump = (label: string, c: [number, number], z: number) => { setActive(label); map.current?.flyTo(c, z, { duration: 1.2 }) }
  const quick = QUICK.map((q) => ({ ...q, c: q.c ?? (q.region ? byName.get(q.region) && [byName.get(q.region)!.lat, byName.get(q.region)!.lon] as [number, number] : undefined) }))
  const counts = BUCKETS.map((b) => ({ b, n: points.filter((p) => p.bucket === b && p.lat != null && p.lon != null).length }))
  const sel = points.find((p) => p.id === selId) ?? null
  const selRegion = sel?.region ? byName.get(sel.region) : undefined
  const regionObs = selRegion ? points.filter((p) => p.region === selRegion.name) : []

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-1.5">
        {quick.filter((q) => q.c).map((q) => (
          <button key={q.label} onClick={() => jump(q.label, q.c!, q.z)}
            className={cx('rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors', active === q.label ? 'border-forest-700 bg-forest-700 text-white' : 'border-line bg-white text-slate-600 hover:border-forest-300 hover:text-ink')}>
            {q.label}
          </button>
        ))}
        {regions.length > 0 && (
          <select aria-label="More reserves" className="h-7 rounded-lg border border-line bg-white px-2 text-xs text-slate-600" value=""
            onChange={(e) => { const g = byName.get(e.target.value); if (g) jump(g.name, [g.lat, g.lon], 11) }}>
            <option value="">More reserves…</option>
            {[...regions].sort((a, b) => a.name.localeCompare(b.name)).map((g) => <option key={g.name} value={g.name}>{g.name} · {g.state}</option>)}
          </select>
        )}
      </div>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_300px]">
        <div className="relative overflow-hidden rounded-xl border border-line">
          <div ref={el} style={{ height }} className="z-0 bg-[#0b1a12]" />
          <div className="pointer-events-none absolute bottom-3 left-3 z-[500] rounded-lg bg-[#062016]/80 px-3 py-2 text-[11px] text-white backdrop-blur-sm">
            {counts.map(({ b, n }) => (
              <div key={b} className="flex items-center gap-2 py-0.5"><span className="h-2.5 w-2.5 rounded-full ring-1 ring-white" style={{ background: BUCKET_META[b].color }} /><span className="flex-1">{BUCKET_META[b].label}</span><span className="pl-3 font-mono text-white/70">{n}</span></div>
            ))}
            <div className="mt-1 flex items-center gap-2 border-t border-white/15 pt-1"><span className="h-2.5 w-2.5 rounded-full border border-dashed border-mint" /><span>Forest reserve (approx.)</span></div>
          </div>
        </div>
        <aside className="rounded-xl border border-line bg-white p-4" style={{ maxHeight: height, overflowY: 'auto' }}>
          {!sel ? (
            <div className="text-sm text-slate-500">
              <Trees className="mb-2 h-5 w-5 text-forest-600" />
              Click any pin to see the observation and the ecological profile of the forest it was recorded in.
              <div className="mt-4 text-xs text-slate-400">{regions.length} Indian forest reserves, national parks and sanctuaries are mapped.</div>
            </div>
          ) : (
            <>
              <BucketBadge bucket={sel.bucket} />
              <div className="mt-2 text-[15px] font-semibold tracking-tight">{sel.label_name ?? sel.cluster_name ?? BUCKET_META[sel.bucket].short}</div>
              <div className="mt-0.5 font-mono text-xs text-slate-500">{sel.lat!.toFixed(4)}, {sel.lon!.toFixed(4)}{sel.elevation != null && ` · ${Math.round(sel.elevation).toLocaleString()} m`}</div>
              <Link to={`/obs/${sel.id}`} className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-forest-700 hover:underline">Open observation<ArrowRight className="h-3 w-3" /></Link>
              {selRegion && (
                <div className="mt-4 border-t border-line pt-4">
                  <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wide text-forest-600"><Trees className="h-3.5 w-3.5" />Forest profile</div>
                  <div className="mt-2 font-semibold">{selRegion.name}</div>
                  <div className="text-xs text-slate-500">{selRegion.kind} · {selRegion.state}</div>
                  <dl className="mt-3 space-y-2 text-sm">
                    <div><dt className="text-[11px] uppercase tracking-wide text-slate-400">Forest type</dt><dd>{selRegion.forest_type}</dd></div>
                    <div><dt className="text-[11px] uppercase tracking-wide text-slate-400">Ecological zone</dt><dd>{selRegion.zone}</dd></div>
                    <div><dt className="text-[11px] uppercase tracking-wide text-slate-400">Significance</dt><dd className="text-slate-600">{selRegion.significance}</dd></div>
                    <div><dt className="text-[11px] uppercase tracking-wide text-slate-400">Detections here</dt>
                      <dd className="mt-1 flex flex-wrap gap-1.5">{BUCKETS.map((b) => { const n = regionObs.filter((p) => p.bucket === b).length; return n ? <span key={b} className="inline-flex items-center gap-1 rounded-md bg-slate-50 px-1.5 py-0.5 text-xs"><span className="h-2 w-2 rounded-full" style={{ background: BUCKET_META[b].color }} />{BUCKET_META[b].short} {n}</span> : null })}</dd></div>
                  </dl>
                </div>
              )}
            </>
          )}
        </aside>
      </div>
    </div>
  )
}
