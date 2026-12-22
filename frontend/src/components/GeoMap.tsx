import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Minus, Plus, Satellite, Map as MapIcon } from 'lucide-react'
import { cx } from './ui'

export interface GeoPoint { id: string; lat: number; lon: number; color: string; r?: number; ring?: string; title?: string; opacity?: number }
export interface GeoLabel { lat: number; lon: number; text: string; sub?: string }

const TILE = 256
const lon2x = (lon: number, z: number) => ((lon + 180) / 360) * TILE * 2 ** z
const lat2y = (lat: number, z: number) => {
  const r = (lat * Math.PI) / 180
  return ((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * TILE * 2 ** z
}
const STYLES = {
  map: (z: number, x: number, y: number) => `https://${'abcd'[(x + y) % 4]}.basemaps.cartocdn.com/rastertiles/voyager/${z}/${x}/${y}.png`,
  terrain: (z: number, x: number, y: number) => `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${z}/${y}/${x}`,
}

/** Lightweight slippy map: raster tiles + SVG overlay, no extra dependency. Works offline with a contour fallback. */
export function GeoMap({ points, labels = [], height = 420, center = [11.42, 76.7], zoom: z0 = 10, onPoint, children, compact }: {
  points: GeoPoint[]; labels?: GeoLabel[]; height?: number; center?: [number, number]; zoom?: number
  onPoint?: (id: string) => void; children?: ReactNode; compact?: boolean
}) {
  const box = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(800)
  const [z, setZ] = useState(z0)
  const [c, setC] = useState<[number, number]>(center)
  const [style, setStyle] = useState<'map' | 'terrain'>('map')
  const [hover, setHover] = useState<GeoPoint | null>(null)
  const drag = useRef<{ x: number; y: number; c: [number, number] } | null>(null)
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width))
    if (box.current) ro.observe(box.current)
    return () => ro.disconnect()
  }, [])
  const cx0 = lon2x(c[1], z) - w / 2, cy0 = lat2y(c[0], z) - height / 2
  const tiles = useMemo(() => {
    const out: { x: number; y: number; key: string; url: string }[] = []
    const n = 2 ** z
    for (let tx = Math.floor(cx0 / TILE); tx <= Math.floor((cx0 + w) / TILE); tx++)
      for (let ty = Math.floor(cy0 / TILE); ty <= Math.floor((cy0 + height) / TILE); ty++)
        if (ty >= 0 && ty < n) out.push({ x: tx * TILE - cx0, y: ty * TILE - cy0, key: `${z}/${tx}/${ty}`, url: STYLES[style](z, ((tx % n) + n) % n, ty) })
    return out
  }, [cx0, cy0, w, height, z, style])
  const px = (lat: number, lon: number) => [lon2x(lon, z) - cx0, lat2y(lat, z) - cy0]
  const unproject = (x: number, y: number): [number, number] => {
    const n = TILE * 2 ** z
    const lon = (x / n) * 360 - 180
    const lat = (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n))) * 180) / Math.PI
    return [lat, lon]
  }
  const onDown = (e: React.PointerEvent) => { drag.current = { x: e.clientX, y: e.clientY, c }; (e.target as Element).setPointerCapture?.(e.pointerId) }
  const onMove = (e: React.PointerEvent) => {
    if (!drag.current) return
    const d = drag.current
    const X = lon2x(d.c[1], z) - (e.clientX - d.x), Y = lat2y(d.c[0], z) - (e.clientY - d.y)
    setC(unproject(X, Y))
  }
  return (
    <div ref={box} className="relative select-none overflow-hidden rounded-xl border border-line bg-[#E9EFEA]" style={{ height }}
      onPointerDown={onDown} onPointerMove={onMove} onPointerUp={() => (drag.current = null)} onPointerLeave={() => (drag.current = null)}
      onWheel={(e) => { if (!compact) setZ((v) => Math.max(8, Math.min(15, v + (e.deltaY < 0 ? 1 : -1)))) }}>
      <div className="absolute inset-0 forest-surface opacity-[0.08]" />
      {tiles.map((t) => <img key={t.key + style} src={t.url} alt="" draggable={false} onError={(e) => ((e.target as HTMLImageElement).style.visibility = 'hidden')}
        className="pointer-events-none absolute" style={{ left: t.x, top: t.y, width: TILE, height: TILE, filter: style === 'map' ? 'saturate(.75)' : 'saturate(.9) brightness(.95)' }} />)}
      <svg className="absolute inset-0 h-full w-full" style={{ cursor: drag.current ? 'grabbing' : 'grab' }}>
        {labels.map((l) => { const [x, y] = px(l.lat, l.lon); return (
          <g key={l.text} transform={`translate(${x},${y})`} pointerEvents="none">
            <text y={-12} textAnchor="middle" fontSize={11} fontWeight={600} fill="#0B2419" stroke="#fff" strokeWidth={3} paintOrder="stroke">{l.text}</text>
            {l.sub && <text y={2} dy={-1} textAnchor="middle" fontSize={10} fill="#334155" stroke="#fff" strokeWidth={3} paintOrder="stroke" transform="translate(0,-26)">{l.sub}</text>}
          </g>) })}
        {points.map((p) => { const [x, y] = px(p.lat, p.lon); return (
          <circle key={p.id} cx={x} cy={y} r={p.r ?? 5} fill={p.color} fillOpacity={p.opacity ?? 0.85} stroke={p.ring ?? '#fff'} strokeWidth={p.ring ? 2 : 1.5}
            style={{ cursor: onPoint ? 'pointer' : 'default' }} onMouseEnter={() => setHover(p)} onMouseLeave={() => setHover(null)}
            onPointerDown={(e) => e.stopPropagation()} onClick={() => onPoint?.(p.id)} />) })}
      </svg>
      {hover?.title && (() => { const [x, y] = px(hover.lat, hover.lon); return (
        <div className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-full whitespace-nowrap rounded-lg bg-forest-950/90 px-2.5 py-1.5 text-xs text-white shadow-lg" style={{ left: x, top: y - 10 }}>{hover.title}</div>) })()}
      {!compact && (
        <div className="absolute right-3 top-3 flex flex-col gap-1.5">
          <div className="flex flex-col overflow-hidden rounded-lg border border-line bg-white shadow-sm">
            <button className="p-1.5 hover:bg-slate-50" onClick={() => setZ((v) => Math.min(15, v + 1))} aria-label="Zoom in"><Plus className="h-4 w-4" /></button>
            <button className="border-t border-line p-1.5 hover:bg-slate-50" onClick={() => setZ((v) => Math.max(8, v - 1))} aria-label="Zoom out"><Minus className="h-4 w-4" /></button>
          </div>
          <button className="rounded-lg border border-line bg-white p-1.5 shadow-sm hover:bg-slate-50" onClick={() => setStyle(style === 'map' ? 'terrain' : 'map')} aria-label="Switch base map">
            {style === 'map' ? <Satellite className="h-4 w-4" /> : <MapIcon className="h-4 w-4" />}
          </button>
        </div>
      )}
      {children}
      <div className={cx('absolute bottom-1 right-2 text-[9px] text-slate-500', style === 'terrain' && 'text-white/80')}>{style === 'map' ? '© OpenStreetMap · © CARTO' : '© Esri World Imagery'}</div>
    </div>
  )
}
