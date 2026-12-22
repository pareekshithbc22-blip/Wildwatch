import { useMemo } from 'react'
import { CartesianGrid, ReferenceDot, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { Info } from 'lucide-react'
import type { Bucket, Discovery, Point } from '../lib/api'
import { BUCKETS, BUCKET_META, labelName, num, pct } from '../lib/format'

// Brighter than the badge colours, so every bucket stands out on the dark surface.
const DOT: Record<Bucket, string> = { known: '#34D399', unknown: '#A5B4FC', ambiguous: '#FBBF24', noise: '#94A3B8' }
const AXIS = { fontSize: 12, fontWeight: 600, fill: '#D8EDE1' }
const TICK = { fontSize: 11, fill: '#9FC5B1' }

/** Rounded limits with room around the points, also when there is one point or they all share a value. */
function domain(values: number[]): [number, number] {
  const lo = Math.min(...values), hi = Math.max(...values)
  const pad = Math.max((hi - lo) * 0.12, 0.25)
  return [Math.floor((lo - pad) * 10) / 10, Math.ceil((hi + pad) * 10) / 10]
}

export function EmbeddingChart({ data, visible, focus, names, onOpen }: { data: Discovery; visible: Record<Bucket, boolean>; focus: string | null; names: Record<string, string>; onOpen: (id: string) => void }) {
  const shown = useMemo(() => data.points.filter((p) => visible[p.bucket] && Number.isFinite(p.x) && Number.isFinite(p.y)), [data, visible])
  const centroids = useMemo(() => data.clusters.map((c) => {
    const pts = data.points.filter((p) => p.cluster_id === c.id)
    const mean = (k: 'x' | 'y') => pts.reduce((s, p) => s + p[k], 0) / (pts.length || 1)
    return { ...c, x: mean('x'), y: mean('y') }
  }), [data])
  const big = data.points.length < 40
  const hidden = data.points.length - shown.length
  const count = (b: Bucket) => data.points.filter((p) => p.bucket === b).length
  const h = data.hdbscan
  return (
    <div className="overflow-hidden rounded-xl border border-forest-800 bg-forest-950 text-forest-100">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 border-b border-white/10 px-4 py-2.5 text-xs">
        {BUCKETS.map((b) => (
          <span key={b} className={visible[b] ? 'flex items-center gap-1.5' : 'flex items-center gap-1.5 line-through opacity-50'}>
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: DOT[b] }} />{BUCKET_META[b].label}<span className="font-mono font-semibold text-white">{count(b)}</span>
          </span>
        ))}
        {h && (
          <span className="ml-auto flex items-center gap-2" title={h.note ?? undefined}>
            <span className="flex gap-0.5" aria-hidden>{Array.from({ length: h.min_cluster_size }, (_, i) => <span key={i} className="h-2 w-3.5 rounded-sm" style={{ background: i < h.candidates ? DOT.unknown : 'rgba(255,255,255,.18)' }} />)}</span>
            {data.clusters.length > 0 ? <span>{data.clusters.length} {data.clusters.length === 1 ? 'cluster' : 'clusters'} from {h.candidates} unknowns</span>
              : h.candidates > h.min_cluster_size ? <span>{h.candidates} unknowns, no {h.min_cluster_size} alike yet</span>
                : <span><span className="font-mono font-semibold text-white">{h.candidates} / {h.min_cluster_size}</span> unknowns for a cluster</span>}
          </span>
        )}
      </div>
      {data.hdbscan?.note && <p className="flex items-start gap-2 border-b border-white/10 bg-white/5 px-4 py-2.5 text-xs"><Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-mint" />{data.hdbscan.note}</p>}
      <div className="h-[520px]">
        {shown.length === 0 ? (
          <div className="flex h-full items-center justify-center px-6 text-center text-sm">{data.points.length === 0 ? 'No observations yet. Identify a photo or a recording and it appears here.' : `All ${hidden} observations are in buckets that are switched off. Use the buttons above the map to show them.`}</div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 24, right: 28, bottom: 28, left: 12 }}>
              <CartesianGrid stroke="#FFFFFF" strokeOpacity={0.09} />
              <XAxis type="number" dataKey="x" domain={domain(shown.map((p) => p.x))} tick={TICK} tickFormatter={(v: number) => v.toFixed(1)} axisLine={{ stroke: '#52B07D' }} tickLine={false} label={{ value: `${data.method} dimension 1`, position: 'insideBottom', offset: -16, ...AXIS }} />
              <YAxis type="number" dataKey="y" domain={domain(shown.map((p) => p.y))} tick={TICK} tickFormatter={(v: number) => v.toFixed(1)} axisLine={{ stroke: '#52B07D' }} tickLine={false} width={56} label={{ value: `${data.method} dimension 2`, angle: -90, position: 'insideLeft', style: { textAnchor: 'middle' }, ...AXIS }} />
              <ZAxis range={[60, 60]} />
              <Tooltip cursor={{ stroke: '#FFFFFF', strokeOpacity: 0.25, strokeDasharray: '3 3' }} isAnimationActive={false} content={<Tip names={names} />} />
              {BUCKETS.filter((b) => visible[b]).map((b) => (
                <Scatter key={b} data={shown.filter((p) => p.bucket === b)} isAnimationActive={false}
                  onClick={(p: unknown) => onOpen((p as { payload?: Point }).payload?.id ?? (p as Point).id)}
                  shape={(props: unknown) => {
                    const { cx, cy, payload } = props as { cx: number; cy: number; payload: Point }
                    const inFocus = !!focus && payload.cluster_id === focus
                    return <circle cx={cx} cy={cy} r={(big ? 7.5 : 4.5) + (inFocus ? 2 : 0)} fill={DOT[b]} fillOpacity={focus && !inFocus ? 0.2 : 0.95}
                      stroke="#062016" strokeWidth={1.5} style={{ cursor: 'pointer' }} />
                  }} />
              ))}
              {visible.unknown && centroids.map((c, i) => (
                <ReferenceDot key={c.id} x={c.x} y={c.y} r={0}
                  label={{ value: `${c.tag ?? c.name} · ${c.size}`, position: i % 2 ? 'bottom' : 'top', offset: 16, fontSize: 12, fontWeight: 600, fill: '#E0E7FF' }} />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  )
}

function Tip({ active, payload, names }: { active?: boolean; payload?: { payload: Point }[]; names: Record<string, string> }) {
  if (!active || !payload?.length) return null
  const p = payload[0].payload
  return (
    <div className="rounded-lg border border-forest-600 bg-forest-900 px-3 py-2 text-xs text-forest-100 shadow-lg">
      <div className="text-sm font-semibold text-white">{p.name ?? p.cluster_name ?? (p.label ? labelName(p.label, names) : p.bucket === 'unknown' ? 'Unfamiliar animal' : 'Not identified')}</div>
      <div className="mt-1 flex items-center gap-1.5"><span className="h-2 w-2 rounded-full" style={{ background: DOT[p.bucket] }} />{BUCKET_META[p.bucket].label}</div>
      {p.confidence != null && <div className="mt-1">model confidence <span className="font-mono">{pct(p.confidence)}</span> · certainty <span className="font-mono">{num(p.certainty)}</span></div>}
      <div className="mt-1">{p.modality === 'both' ? 'photo and sound' : p.modality === 'audio' ? 'sound' : 'photo'} · priority <span className="font-mono">{num(p.priority)}</span></div>
      <div className="mt-1 font-mono text-[11px] text-forest-300">{p.id} · click to open</div>
    </div>
  )
}
