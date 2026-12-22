import { useState } from 'react'
import { ImageOff } from 'lucide-react'
import { mediaUrl, type ImageSignal, type ModalityPrediction } from '../lib/api'
import { num } from '../lib/format'
import { Toggle } from './ui'

export function VisualPanel({ image, heatmap, prediction, signal, labelName }: { image: string | null; heatmap: string | null; prediction?: ModalityPrediction; signal?: ImageSignal; labelName: string }) {
  const [showBox, setShowBox] = useState(true)
  const [showHeat, setShowHeat] = useState(false)
  const [opacity, setOpacity] = useState(0.65)
  if (!image) return <div className="flex h-40 flex-col items-center justify-center rounded-lg border border-dashed border-line text-sm text-slate-400"><ImageOff className="mb-2 h-5 w-5" />No image for this observation</div>
  const b = prediction?.bbox
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-4">
          <Toggle checked={showBox} onChange={setShowBox} label="Bounding box" />
          <Toggle checked={showHeat} onChange={setShowHeat} label="Grad-CAM overlay" />
        </div>
        {showHeat && (
          <label className="flex items-center gap-2 text-xs text-slate-500">Opacity
            <input type="range" min={0.1} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="w-24" />
          </label>
        )}
      </div>
      <div className="relative overflow-hidden rounded-md border border-line bg-slate-900">
        <img src={mediaUrl(image)} alt="Camera-trap frame" className="block w-full" />
        {showHeat && heatmap && <img src={mediaUrl(heatmap)} alt="" className="pointer-events-none absolute inset-0 h-full w-full mix-blend-normal" style={{ opacity }} />}
        {showBox && b && (
          <div className="pointer-events-none absolute border-2 border-emerald-400" style={{ left: `${b[0] * 100}%`, top: `${b[1] * 100}%`, width: `${b[2] * 100}%`, height: `${b[3] * 100}%` }}>
            <span className="absolute -top-6 left-[-2px] whitespace-nowrap rounded-sm bg-emerald-400 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-900">
              {labelName} {prediction ? `${(prediction.top_prob * 100).toFixed(0)}%` : ''}
            </span>
          </div>
        )}
      </div>
      <p className="mt-2 text-[11px] text-slate-400">
        Grad-CAM overlay: {prediction?.attention === 'saliency-proxy' || !prediction?.attention ? 'computed from a saliency proxy until the vision model exposes its activations' : prediction.attention}.
      </p>
      {signal && (
        <div className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4">
          <div><div className="text-[11px] uppercase tracking-wide text-slate-400">Quality</div><div className="font-mono text-sm tabular">{num(signal.quality)}</div></div>
          <div><div className="text-[11px] uppercase tracking-wide text-slate-400">Sharpness</div><div className="font-mono text-sm tabular">{num(signal.sharpness)}</div></div>
          <div><div className="text-[11px] uppercase tracking-wide text-slate-400">Brightness</div><div className="font-mono text-sm tabular">{num(signal.brightness)}</div></div>
          <div><div className="text-[11px] uppercase tracking-wide text-slate-400">Mode</div><div className="text-sm">{signal.night ? 'IR / night' : 'Daylight'}</div></div>
        </div>
      )}
      {signal && signal.issues.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">{signal.issues.map((i) => <span key={i} className="rounded-md bg-amber-50 px-2 py-0.5 text-xs text-amber-800">{i}</span>)}</div>
      )}
    </div>
  )
}
