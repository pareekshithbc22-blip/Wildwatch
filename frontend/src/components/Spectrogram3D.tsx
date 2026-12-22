import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { RotateCcw } from 'lucide-react'
import { api, type AcousticSurface, type ImageProxy } from '../lib/api'
import { viridis } from '../lib/colormap'
import { fmtHz } from '../lib/format'
import { BOX, createSurface, matrix, pointAt, project, type Look, type Surface, type Vec3, type View } from '../lib/surface3d'
import { Segmented, Spinner } from './ui'

const START: View = { yaw: -0.55, pitch: 0.62, zoom: 1 }
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))
type Hover = { x: number; y: number; t: number; f: number }

/** What the viewer draws, with its own axis text, readout and colours. `amp` runs along x, then along z. */
export interface Plot {
  amp: number[][]
  along: { k: number; text: string }[]
  across: { f: number; text: string }[]
  read: (t: number, f: number) => string
  aria: string
  look?: Look
}

const soundPlot = (d: AcousticSurface): Plot => ({
  amp: d.amp,
  along: [0, 0.5, 1].map((k) => ({ k, text: `${(k * d.duration_s).toFixed(1)} s` })),
  across: [500, 2000, 5000, 10000].filter((hz) => hz <= d.freqs[d.freqs.length - 1]).map((hz) => ({ f: d.freqs.findIndex((v) => v >= hz), text: fmtHz(hz) })),
  read: (t, f) => `${((t / (d.amp.length - 1)) * d.duration_s).toFixed(2)} s · ${fmtHz(d.freqs[f])} · ${((d.amp[t][f] - 1) * d.range_db).toFixed(0)} dB`,
  aria: '3D spectrogram: time by frequency, height is loudness. Use the arrow keys to rotate.',
})

/** A photo stands in for missing sound: other colours, and no seconds, hertz or decibels anywhere. */
const PROXY_LOOK: Look = {
  palette: (t) => { const v = clamp(t, 0, 1); return [70 + 185 * v, 58 + 125 * v, 78 + 12 * v] },
  background: [0.16, 0.14, 0.17],
}
const proxyPlot = (d: ImageProxy): Plot => {
  const last = d.brightness[0].length - 1
  return {
    amp: d.brightness, look: PROXY_LOOK,
    along: [{ k: 0, text: 'photo left' }, { k: 1, text: 'photo right' }],
    across: [{ f: 0, text: 'bottom' }, { f: last, text: 'top' }],
    read: (t, f) => `photo brightness ${(d.brightness[t][f] * 100).toFixed(0)}% · not sound`,
    aria: 'Synthetic profile made from the brightness of the photo. It is not recorded sound. Use the arrow keys to rotate.',
  }
}

export function Spectrogram3D({ observationId }: { observationId: string }) {
  const [data, setData] = useState<AcousticSurface | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    setData(null); setErr(null)
    api.surface(observationId).then((d) => { if (live) { if (d.ok && d.amp.length > 1) setData(d); else setErr(d.error ?? 'No sound to show') } })
      .catch((e: Error) => live && setErr(e.message === 'Not Found' ? 'the backend that is running is older than this page. Close its window and start run.ps1 again.' : e.message))
    return () => { live = false }
  }, [observationId])
  return <SoundView data={data} err={err} />
}

/** Recorded sound, already loaded. Also used by the Spectrogram tab, which has its own saved copy. */
export function SoundView({ data, err = null, cut = false }: { data: AcousticSurface | null; err?: string | null; cut?: boolean }) {
  const plot = useMemo(() => (data ? soundPlot(data) : null), [data])
  return (
    <div>
      <PlotView plot={plot} err={err} />
      {data?.silent && <p className="mt-2 text-xs text-slate-500">The recording is silent.</p>}
      {data?.classified_s != null && data.duration_s > data.classified_s + 0.05 && <p className="mt-2 text-xs text-slate-500">The audio model listened to the first {data.classified_s} s only.{!cut && ' The whole recording is drawn here.'}</p>}
    </div>
  )
}

export function ProxyView({ data }: { data: ImageProxy }) {
  const plot = useMemo(() => proxyPlot(data), [data])
  return <PlotView plot={plot} err={null} />
}

function PlotView({ plot, err }: { plot: Plot | null; err: string | null }) {
  const [noWebgl, setNoWebgl] = useState(false)
  const [mode, setMode] = useState<'3d' | '2d'>('3d')
  const failed = useCallback(() => setNoWebgl(true), [])
  const flat = noWebgl || mode === '2d'
  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-slate-500">{noWebgl ? 'This browser has no WebGL, so the flat view is shown' : flat ? 'Hover to read a point' : 'Drag to rotate, use + and − to zoom, hover to read a point'}</p>
        {!noWebgl && <Segmented value={mode} onChange={setMode} options={[{ value: '3d', label: '3D' }, { value: '2d', label: '2D' }]} />}
      </div>
      {err ? <p className="rounded-lg border border-dashed border-line p-4 text-center text-sm text-slate-500">Audio spectrogram unavailable: {err}</p>
        : !plot ? <div className="flex h-72 items-center justify-center rounded-lg border border-line bg-slate-50"><Spinner label="Building the surface…" /></div>
          : flat ? <Flat plot={plot} /> : <Surface3D plot={plot} onFail={failed} />}
    </div>
  )
}

function Readout({ plot, h }: { plot: Plot; h: Hover | null }) {
  if (!h) return null
  return (
    <div className="pointer-events-none absolute z-10 whitespace-nowrap rounded-md bg-white/95 px-2 py-1 font-mono text-[11px] text-ink shadow"
      style={{ left: `${h.x * 100}%`, top: `${h.y * 100}%`, transform: `translate(${h.x > 0.6 ? 'calc(-100% - 10px)' : '10px'}, ${h.y < 0.2 ? '10px' : 'calc(-100% - 8px)'})` }}>
      {plot.read(h.t, h.f)}
    </div>
  )
}

function Surface3D({ plot, onFail }: { plot: Plot; onFail: () => void }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const surface = useRef<Surface | null>(null)
  const drag = useRef<{ x: number; y: number } | null>(null)
  const [view, setView] = useState<View>(START)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [hover, setHover] = useState<Hover | null>(null)
  const nt = plot.amp.length, nf = plot.amp[0].length

  useEffect(() => {
    const c = canvas.current
    if (!c) return
    const lost = (e: Event) => { e.preventDefault(); onFail() }
    try { surface.current = createSurface(c, plot.amp, plot.look) } catch { surface.current = null }
    if (!surface.current) { onFail(); return }
    c.addEventListener('webglcontextlost', lost)
    const measure = () => setSize({ w: c.clientWidth, h: c.clientHeight })
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(c)
    return () => { ro.disconnect(); c.removeEventListener('webglcontextlost', lost); surface.current?.dispose(); surface.current = null }
  }, [plot, onFail])

  useEffect(() => {
    const c = canvas.current
    if (!c || !surface.current || !size.w) return
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    const w = Math.round(size.w * dpr), h = Math.round(size.h * dpr)
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h }
    surface.current.draw(view)
  }, [view, size, plot])

  const zoom = (k: number) => setView((v) => ({ ...v, zoom: clamp(v.zoom * k, 0.6, 2.5) }))
  const turn = (yaw: number, pitch: number) => setView((v) => ({ ...v, yaw: v.yaw + yaw, pitch: clamp(v.pitch + pitch, 0.08, 1.5) }))
  const move = (e: PointerEvent<HTMLCanvasElement>) => {
    if (drag.current) {
      turn((e.clientX - drag.current.x) * 0.008, (e.clientY - drag.current.y) * 0.008)
      drag.current = { x: e.clientX, y: e.clientY }
      return
    }
    const r = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - r.left, py = e.clientY - r.top
    const m = matrix(view, r.width / r.height)
    let best: (Hover & { depth: number }) | null = null, bestScore = 14
    for (let t = 0; t < nt; t++) for (let f = 0; f < nf; f++) {
      const p = project(m, pointAt(t, f, plot.amp[t][f], nt, nf))
      const d = Math.hypot(p.x * r.width - px, p.y * r.height - py)
      if (d > 14) continue
      const score = d + p.depth * 12           // among points under the pointer, the one in front wins
      if (!best || score < bestScore) { best = { x: p.x, y: p.y, t, f, depth: p.depth }; bestScore = score }
    }
    setHover(best)
  }
  const key = (e: KeyboardEvent) => {
    const step: Record<string, () => void> = { ArrowLeft: () => turn(-0.12, 0), ArrowRight: () => turn(0.12, 0), ArrowUp: () => turn(0, 0.1), ArrowDown: () => turn(0, -0.1), '+': () => zoom(1.15), '=': () => zoom(1.15), '-': () => zoom(1 / 1.15) }
    if (step[e.key]) { e.preventDefault(); setHover(null); step[e.key]() }
  }

  const labels: { at: Vec3; text: string }[] = []
  // Axis text sits on the edges that face the camera.
  const zSide = Math.cos(view.yaw) >= 0 ? 1 : -1, xSide = Math.sin(view.yaw) >= 0 ? 1 : -1
  for (const { k, text } of plot.along) labels.push({ at: [(k - 0.5) * BOX.x, -BOX.y / 2, zSide * (BOX.z / 2 + 0.13)], text })
  for (const { f, text } of plot.across) labels.push({ at: [xSide * (BOX.x / 2 + 0.16), -BOX.y / 2, pointAt(0, f, 0, nt, nf)[2]], text })
  const m = size.w ? matrix(view, size.w / size.h) : null

  return (
    <div className="relative overflow-hidden rounded-lg border border-line bg-forest-950">
      <canvas ref={canvas} tabIndex={0} role="img" aria-label={plot.aria}
        className="block h-72 w-full cursor-grab touch-none outline-none focus-visible:ring-2 focus-visible:ring-mint active:cursor-grabbing sm:h-80"
        onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY }; setHover(null); e.currentTarget.setPointerCapture(e.pointerId) }}
        onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }}
        onPointerMove={move} onPointerLeave={() => setHover(null)} onKeyDown={key} />
      {m && labels.map((l) => {
        const p = project(m, l.at)
        return <span key={l.text} className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 whitespace-nowrap font-mono text-[10px] text-white/75" style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%` }}>{l.text}</span>
      })}
      {hover && <span className="pointer-events-none absolute h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white bg-red-500" style={{ left: `${hover.x * 100}%`, top: `${hover.y * 100}%` }} />}
      <Readout plot={plot} h={hover} />
      <div className="absolute right-2 top-2 flex gap-1">
        <Tool label="Zoom out" onClick={() => zoom(1 / 1.2)}>−</Tool>
        <Tool label="Zoom in" onClick={() => zoom(1.2)}>+</Tool>
        <Tool label="Reset the view" onClick={() => { setView(START); setHover(null) }}><RotateCcw className="h-3 w-3" /></Tool>
      </div>
    </div>
  )
}

function Tool({ label, onClick, children }: { label: string; onClick: () => void; children: React.ReactNode }) {
  return <button type="button" aria-label={label} title={label} onClick={onClick} className="flex h-7 w-7 items-center justify-center rounded-md bg-white/10 text-sm text-white hover:bg-white/20">{children}</button>
}

function Flat({ plot }: { plot: Plot }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [hover, setHover] = useState<Hover | null>(null)
  const nt = plot.amp.length, nf = plot.amp[0].length
  useEffect(() => {
    const c = canvas.current, ctx = c?.getContext('2d')
    if (!c || !ctx) return
    c.width = nt; c.height = nf
    const img = ctx.createImageData(nt, nf)
    const color = plot.look?.palette ?? viridis
    plot.amp.forEach((row, t) => row.forEach((v, f) => {
      const [r, g, b] = color(v)
      img.data.set([r, g, b, 255], ((nf - 1 - f) * nt + t) * 4)
    }))
    ctx.putImageData(img, 0, 0)
  }, [plot, nt, nf])
  return (
    <div>
      <div className="relative">
        <canvas ref={canvas} className="block h-72 w-full rounded-lg border border-line sm:h-80" style={{ imageRendering: 'pixelated' }}
          onPointerMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height
            setHover({ x, y, t: clamp(Math.floor(x * nt), 0, nt - 1), f: clamp(nf - 1 - Math.floor(y * nf), 0, nf - 1) })
          }} onPointerLeave={() => setHover(null)} />
        <Readout plot={plot} h={hover} />
      </div>
      <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400"><span>{plot.along[0].text}</span><span>{plot.along[plot.along.length - 1].text}</span></div>
    </div>
  )
}
