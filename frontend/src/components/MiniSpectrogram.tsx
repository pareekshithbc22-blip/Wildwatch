import { useEffect, useRef, useState } from 'react'
import { api } from '../lib/api'
import { viridis } from '../lib/colormap'

const cache = new Map<string, Promise<{ db: number[][]; db_min: number; db_max: number }>>()

/** Small thumbnail Mel-spectrogram for feed rows (fetched lazily, cached per observation). */
export function MiniSpectrogram({ id, className = 'h-12 w-28' }: { id: string; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let alive = true
    if (!cache.has(id)) cache.set(id, api.spectrogram(id))
    cache.get(id)!.then((m) => {
      const c = ref.current
      if (!alive || !c) return
      const rows = m.db.length, cols = m.db[0].length
      c.width = cols; c.height = rows
      const ctx = c.getContext('2d')!
      const img = ctx.createImageData(cols, rows)
      const lo = Math.max(m.db_min, m.db_max - 80), span = m.db_max - lo || 1
      for (let r = 0; r < rows; r++) for (let x = 0; x < cols; x++) {
        const [R, G, B] = viridis((m.db[r][x] - lo) / span)
        const o = ((rows - 1 - r) * cols + x) * 4
        img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255
      }
      ctx.putImageData(img, 0, 0)
    }).catch(() => { cache.delete(id); if (alive) setFailed(true) })
    return () => { alive = false }
  }, [id])
  if (failed) return <div className={`${className} rounded bg-slate-100`} />
  return <canvas ref={ref} className={`${className} rounded border border-line bg-slate-900`} />
}
