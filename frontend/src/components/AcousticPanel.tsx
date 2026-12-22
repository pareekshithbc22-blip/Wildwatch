import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Pause, Play, AudioLines } from 'lucide-react'
import { api, mediaUrl, type Mel } from '../lib/api'
import { fmtHz, num } from '../lib/format'
import { Spinner, Toggle, cx } from './ui'
import { viridis as cmap } from '../lib/colormap'

const BAND_COLORS: Record<string, string> = { mammal_low: '#F59E0B', avian: '#10B981', insect_amphibian: '#6366F1', wind: '#94A3B8' }

export function AcousticPanel({ observationId, audioUrl }: { observationId: string; audioUrl: string | null }) {
  const [mel, setMel] = useState<Mel | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [gate, setGate] = useState(false)
  const [showBands, setShowBands] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [t, setT] = useState(0)
  const canvas = useRef<HTMLCanvasElement>(null)
  const wave = useRef<HTMLCanvasElement>(null)
  const audio = useRef<HTMLAudioElement>(null)

  useEffect(() => {
    setMel(null); setErr(null); setT(0); setPlaying(false)
    api.spectrogram(observationId).then(setMel).catch((e) => setErr(String(e.message ?? e)))
  }, [observationId])

  // map a frequency to the mel row index (0 = lowest)
  const freqRow = useCallback((hz: number) => {
    if (!mel) return 0
    const f = mel.mel_freqs
    let i = 0
    while (i < f.length - 1 && f[i] < hz) i++
    return i
  }, [mel])

  useEffect(() => {
    const c = canvas.current
    if (!mel || !c) return
    const rows = mel.db.length, cols = mel.db[0].length
    c.width = cols; c.height = rows
    const ctx = c.getContext('2d')!
    const img = ctx.createImageData(cols, rows)
    const lo = Math.max(mel.db_min, mel.db_max - 80), span = mel.db_max - lo || 1
    for (let r = 0; r < rows; r++) {
      const src = mel.db[r], m = mel.mask[r]
      const y = rows - 1 - r
      for (let x = 0; x < cols; x++) {
        let v = (src[x] - lo) / span
        if (gate && !m[x]) v *= 0.18
        const [R, G, B] = cmap(v)
        const o = (y * cols + x) * 4
        img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [mel, gate])

  useEffect(() => {
    const c = wave.current
    if (!mel || !c) return
    const w = mel.waveform, W = (c.width = 800), H = (c.height = 56)
    const ctx = c.getContext('2d')!
    ctx.clearRect(0, 0, W, H)
    const prog = mel.duration_s ? t / mel.duration_s : 0
    w.forEach((v, i) => {
      const x = (i / w.length) * W
      const h = Math.max(1, v * (H - 4))
      ctx.fillStyle = i / w.length <= prog ? '#2D6A4F' : '#CBD5E1'
      ctx.fillRect(x, (H - h) / 2, Math.max(1, W / w.length - 0.4), h)
    })
  }, [mel, t])

  useEffect(() => {
    if (!playing) return
    let raf = 0
    const tick = () => { if (audio.current) setT(audio.current.currentTime); raf = requestAnimationFrame(tick) }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing])

  const toggle = () => {
    const a = audio.current
    if (!a) return
    if (a.paused) { a.play(); setPlaying(true) } else { a.pause(); setPlaying(false) }
  }
  const seek = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!mel || !audio.current) return
    const rect = e.currentTarget.getBoundingClientRect()
    const time = ((e.clientX - rect.left) / rect.width) * mel.duration_s
    audio.current.currentTime = time; setT(time)
  }

  const yTicks = useMemo(() => [250, 1000, 2000, 4000, 8000].filter((f) => mel && f <= mel.mel_freqs[mel.mel_freqs.length - 1]), [mel])
  const a = mel?.analysis

  if (err) return <div className="rounded-lg border border-dashed border-line p-6 text-center text-sm text-slate-500">Spectrogram unavailable: {err}</div>
  if (!mel) return <div className="flex h-56 items-center justify-center rounded-lg border border-line bg-slate-50"><Spinner label="Computing Mel-spectrogram (librosa)…" /></div>

  const rows = mel.db.length
  const pos = (hz: number) => (1 - freqRow(hz) / (rows - 1)) * 100

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button onClick={toggle} disabled={!audioUrl} className="flex h-8 w-8 items-center justify-center rounded-full bg-forest-700 text-white hover:bg-forest-800 disabled:opacity-40" aria-label={playing ? 'Pause' : 'Play'}>
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="ml-0.5 h-3.5 w-3.5" />}
          </button>
          <span className="font-mono text-xs tabular text-slate-600">{t.toFixed(2)}s / {mel.duration_s.toFixed(2)}s</span>
        </div>
        <div className="flex items-center gap-4">
          <Toggle checked={showBands} onChange={setShowBands} label="Biological bands" />
          <Toggle checked={gate} onChange={setGate} label="Spectral-gating mask" />
        </div>
      </div>
      {audioUrl && <audio ref={audio} src={mediaUrl(audioUrl)} preload="auto" onEnded={() => setPlaying(false)} onPause={() => setPlaying(false)} />}

      <div className="relative cursor-pointer" onClick={seek}>
        <canvas ref={wave} className="mb-1 h-10 w-full" />
      </div>
      <div className="flex gap-2">
        <div className="relative w-12 shrink-0 text-right font-mono text-[10px] text-slate-400">
          {yTicks.map((f) => <div key={f} className="absolute right-0 -translate-y-1/2" style={{ top: `${pos(f)}%` }}>{fmtHz(f)}</div>)}
        </div>
        <div className="relative flex-1 cursor-crosshair overflow-hidden rounded-md border border-line" onClick={seek}>
          <canvas ref={canvas} className="block h-56 w-full" style={{ imageRendering: 'pixelated' }} />
          {showBands && mel.bands.map((b) => {
            const top = pos(b.hi), bottom = pos(Math.max(b.lo, mel.mel_freqs[0]))
            const act = a?.bands.find((x) => x.id === b.id)?.activity ?? 0
            return (
              <div key={b.id} className="pointer-events-none absolute left-0 right-0 border-y border-dashed"
                style={{ top: `${top}%`, height: `${Math.max(1, bottom - top)}%`, borderColor: BAND_COLORS[b.id], background: `${BAND_COLORS[b.id]}${act > 0.05 ? '1A' : '08'}` }}>
                <span className={`absolute ${b.id === 'insect_amphibian' ? 'left-1' : 'right-1'} top-0.5 rounded bg-white/85 px-1 text-[10px] font-medium`} style={{ color: BAND_COLORS[b.id] }}>{b.label}</span>
              </div>
            )
          })}
          <div className="pointer-events-none absolute inset-y-0 w-px bg-white shadow-[0_0_0_1px_rgba(15,23,42,0.35)]" style={{ left: `${(t / mel.duration_s) * 100}%` }} />
        </div>
      </div>
      <div className="ml-14 mt-1 flex justify-between font-mono text-[10px] text-slate-400"><span>0s</span><span>{(mel.duration_s / 2).toFixed(1)}s</span><span>{mel.duration_s.toFixed(1)}s</span></div>

      {a && (
        <div className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4">
          <Metric k="SNR" v={`${num(a.snr_db, 1)} dB`} />
          <Metric k="Dominant freq." v={fmtHz(a.dominant_hz)} />
          <Metric k="Signal quality" v={num(a.quality)} />
          <Metric k="Noise class" v={a.noise_guess ? a.noise_guess.replace('noise_', '') : 'none'} />
        </div>
      )}
      {a && (
        <div className="mt-4 space-y-2">
          {a.bands.map((b) => (
            <div key={b.id} className="flex items-center gap-3 text-xs">
              <span className="h-2 w-2 rounded-sm" style={{ background: BAND_COLORS[b.id] }} />
              <span className="w-56 truncate text-slate-600">{b.label} <span className="text-slate-400">({fmtHz(b.lo)}–{fmtHz(b.hi)})</span></span>
              <div className="relative h-1.5 flex-1 rounded-full bg-slate-100"><div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.min(1, b.activity * 2) * 100}%`, background: BAND_COLORS[b.id] }} /></div>
              <span className={cx('w-12 text-right font-mono tabular', b.kind === 'noise' ? 'text-slate-400' : 'text-ink')}>{(b.activity * 100).toFixed(1)}%</span>
            </div>
          ))}
          <p className="pt-1 text-[11px] text-slate-400">Band activity = share of time-frequency cells above the spectral-gating noise floor (20th percentile × 6).</p>
        </div>
      )}
    </div>
  )
}

function Metric({ k, v }: { k: string; v: string }) {
  return <div><div className="text-[11px] uppercase tracking-wide text-slate-400">{k}</div><div className="font-mono text-sm tabular text-ink">{v}</div></div>
}

export function NoAudio() {
  return <div className="flex h-40 flex-col items-center justify-center rounded-lg border border-dashed border-line text-sm text-slate-400"><AudioLines className="mb-2 h-5 w-5" />No audio for this observation</div>
}
