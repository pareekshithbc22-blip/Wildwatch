import { useEffect, useState } from 'react'
import { useParams } from 'react-router-dom'
import { Leaf, Printer } from 'lucide-react'
import { api, mediaUrl, type Observation } from '../lib/api'
import { BUCKET_META, fmtDate, num, pct } from '../lib/format'
import { MiniSpectrogram } from '../components/MiniSpectrogram'
import { Button, Spinner } from '../components/ui'

export default function Report() {
  const { id } = useParams()
  const [o, setO] = useState<Observation | null>(null)
  useEffect(() => { if (id) api.observation(id).then(setO).catch(() => undefined) }, [id])
  if (!o) return <div className="p-10"><Spinner label="Preparing report…" /></div>
  const m = BUCKET_META[o.bucket]
  const name = o.species?.common ?? o.label_display ?? o.cluster?.tag ?? o.cluster?.name ?? m.label
  const md = o.metadata
  return (
    <div className="mx-auto max-w-[820px] bg-white p-10 text-[13px] leading-relaxed text-ink print:p-0">
      <div className="no-print mb-6 flex justify-end"><Button variant="primary" onClick={() => window.print()}><Printer className="h-3.5 w-3.5" />Print / save as PDF</Button></div>
      <header className="flex items-start justify-between border-b-2 border-forest-700 pb-4">
        <div className="flex items-center gap-3"><div className="flex h-10 w-10 items-center justify-center rounded-lg bg-forest-700"><Leaf className="h-5 w-5 text-mint" /></div>
          <div><div className="text-lg font-semibold">WildWatch field report</div><div className="text-xs text-slate-500">Nilgiri Biosphere Reserve · Mission 02</div></div></div>
        <div className="text-right font-mono text-xs text-slate-500"><div>{o.id}</div><div>{fmtDate(o.created_at)}</div></div>
      </header>
      <section className="mt-5 grid grid-cols-[1fr_auto] gap-6">
        <div>
          <div className="text-xs font-semibold uppercase tracking-wide" style={{ color: m.color }}>{m.label}</div>
          <h1 className="mt-1 text-2xl font-semibold">{name}</h1>
          {o.species && !o.species.is_noise && <div className="italic text-slate-600">{o.species.scientific} · {o.species.iucn_label}</div>}
          <table className="mt-4 w-full text-xs"><tbody>
            {[['Site', md.site], ['Coordinates', md.lat != null ? `${md.lat?.toFixed(4)}, ${md.lon?.toFixed(4)}` : null], ['Elevation', md.elevation != null ? `${Math.round(md.elevation)} m` : null], ['Habitat', md.habitat], ['Time of day', md.time_of_day], ['Modality', o.modality], ['Review status', o.review.status]].map(([k, v]) => (
              <tr key={k as string} className="border-b border-line"><td className="py-1.5 text-slate-500">{k}</td><td className="py-1.5 text-right">{v ?? '—'}</td></tr>))}
          </tbody></table>
        </div>
        <div className="w-56 space-y-2 rounded-xl border border-line p-4 text-xs">
          {[['Certainty', o.scores.certainty], ['Novelty', o.scores.novelty], ['Signal quality', o.scores.signal_quality], ['Priority', o.priority.score]].map(([k, v]) => (
            <div key={k as string}><div className="flex justify-between"><span className="text-slate-500">{k}</span><span className="font-mono">{num(v as number)}</span></div>
              <div className="mt-1 h-1.5 rounded-full bg-slate-100"><div className="h-full rounded-full bg-forest-600" style={{ width: `${(v as number) * 100}%` }} /></div></div>))}
          {o.plausibility.score != null && <div className="border-t border-line pt-2">Plausibility <span className="float-right font-mono">{pct(o.plausibility.score)}</span></div>}
        </div>
      </section>
      {(o.media.image || o.media.audio) && (
        <section className="mt-6 grid grid-cols-2 gap-4">
          {o.media.image && <figure><img src={mediaUrl(o.media.image)} className="w-full rounded-lg border border-line" /><figcaption className="mt-1 text-[11px] text-slate-500">Camera-trap frame</figcaption></figure>}
          {o.media.heatmap && <figure><img src={mediaUrl(o.media.heatmap)} className="w-full rounded-lg border border-line" /><figcaption className="mt-1 text-[11px] text-slate-500">Attention map (explainability)</figcaption></figure>}
          {o.media.audio && <figure className="col-span-2"><MiniSpectrogram id={o.id} className="h-40 w-full" /><figcaption className="mt-1 text-[11px] text-slate-500">Mel-spectrogram · dominant {o.signal.audio ? `${Math.round(o.signal.audio.dominant_hz)} Hz · SNR ${o.signal.audio.snr_db.toFixed(1)} dB` : ''}</figcaption></figure>}
        </section>
      )}
      <section className="mt-6">
        <h2 className="text-sm font-semibold">Why WildWatch reached this verdict</h2>
        <ul className="mt-1 list-disc pl-5">{o.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
      </section>
      <section className="mt-5">
        <h2 className="text-sm font-semibold">Ecological brief · {o.brief.verdict}</h2>
        <p className="mt-1 text-slate-700">{o.brief.brief}</p>
        {o.brief.conflict_resolution && <p className="mt-2 text-slate-700"><b>Conflict resolution ({o.brief.conflict_resolution.type}):</b> {o.brief.conflict_resolution.explanation}</p>}
        {o.plausibility.checks.length > 0 && <ul className="mt-2 text-xs">{o.plausibility.checks.map((c) => <li key={c.check}>{c.ok ? '✓' : '✗'} <b>{c.check}:</b> {c.detail}</li>)}</ul>}
      </section>
      {o.brief.recommended_actions.length > 0 && (
        <section className="mt-5"><h2 className="text-sm font-semibold">Recommended actions</h2><ol className="mt-1 list-decimal pl-5">{o.brief.recommended_actions.map((a) => <li key={a}>{a}</li>)}</ol></section>
      )}
      <footer className="mt-8 border-t border-line pt-3 text-[11px] text-slate-400">Generated by WildWatch · open-set multimodal biodiversity intelligence · {new Date().toLocaleString()}</footer>
    </div>
  )
}
