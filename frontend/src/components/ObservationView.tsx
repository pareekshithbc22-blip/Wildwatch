import { useState } from 'react'
import { AlertTriangle, Box, BrainCircuit, CheckCircle2, CircleSlash, Film, FlaskConical, GitCompareArrows, Leaf, MapPin, MinusCircle, Sparkles, XCircle } from 'lucide-react'
import { api, mediaUrl, type Observation, type ModalityPrediction, type ModalityStatus } from '../lib/api'
import { BUCKET_META, fmtDate, labelName, num, pct } from '../lib/format'
import { useSpecies } from '../lib/useSpecies'
import { AcousticPanel } from './AcousticPanel'
import { VisualPanel } from './VisualPanel'
import { IdentityCards } from './IdentityCards'
import { LiveEvidence } from './LiveEvidence'
import { ExportEvidence } from './ExportEvidence'
import { SafeWidget } from './SafeWidget'
import { Spectrogram3D } from './Spectrogram3D'
import { SslCard } from './SslCard'
import { TtaCard } from './TtaCard'
import { BucketBadge, Button, Card, IucnBadge, KV, Meter, Pill, cx } from './ui'

export function ObservationView({ obs, onChange, onOpen, compact, threshold = 0.7 }: { obs: Observation; onChange?: (o: Observation) => void; onOpen?: (id: string) => void; compact?: boolean; threshold?: number }) {
  const { names } = useSpecies()
  const name = obs.species?.common ?? obs.label_display ?? (obs.bucket === 'unknown' ? (obs.cluster?.tag ?? obs.cluster?.name ?? 'Unfamiliar animal') : labelName(obs.label, names))
  const both = obs.modality === 'both'
  return (
    <div className="space-y-5">
      <Verdict obs={obs} name={name} threshold={threshold} />
      <IdentityCards obs={obs} />
      <LiveEvidence obs={obs} onChange={onChange} />
      <SafeWidget><ModalityCard obs={obs} /></SafeWidget>
      {obs.conflict && <ConflictCard obs={obs} names={names} />}
      {obs.video && <VideoCard obs={obs} />}
      <div className={cx('grid gap-5', !compact && both && 'xl:grid-cols-2')}>
        {obs.media.image && (
          <Card title="Visual XAI" subtitle={obs.video ? 'Key frame · detection box · Grad-CAM overlay' : 'Camera-trap frame · detection box · Grad-CAM overlay'}>
            <VisualPanel image={obs.media.image} heatmap={obs.media.heatmap} prediction={obs.predictions.image} signal={obs.signal.image} labelName={labelName(obs.predictions.image?.top, names)} />
          </Card>
        )}
        {obs.media.audio && (
          <Card title="Acoustic XAI" subtitle={obs.video ? 'Audio track from the video · Mel-spectrogram · playback' : 'Mel-spectrogram · synced playback · noise gating'}>
            <AcousticPanel observationId={obs.id} audioUrl={obs.media.audio} />
          </Card>
        )}
      </div>
      {obs.media.audio ? (
        <Card title={<span className="flex items-center gap-2"><Box className="h-3.5 w-3.5 text-forest-600" />3D Audio Spectrogram</span>} subtitle="The sound itself: time, frequency and loudness, measured from the recording (STFT, mel scale)">
          <SafeWidget fallback={<p className="text-sm text-slate-500">The 3D audio spectrogram could not be drawn.</p>}><Spectrogram3D observationId={obs.id} /></SafeWidget>
        </Card>
      ) : <p className="text-xs text-slate-500">There is no 3D Audio Spectrogram here, because this result has no recording. Add an audio file to get one.</p>}
      <div className={cx('grid gap-5', !compact && 'xl:grid-cols-5')}>
        <div className={cx('space-y-5', !compact && 'xl:col-span-3')}><PlausibilityCard obs={obs} /><BriefCard obs={obs} /></div>
        <div className={cx('space-y-5', !compact && 'xl:col-span-2')}>
          <ModelCard obs={obs} names={names} />
          <SafeWidget><TtaCard obs={obs} names={names} /></SafeWidget>
          <SafeWidget><SslCard obs={obs} /></SafeWidget>
          <ReviewCard obs={obs} onChange={onChange} />
        </div>
      </div>
      {obs.neighbours && obs.neighbours.length > 0 && (
        <Card title="Nearest observations in ChromaDB" subtitle="Cosine similarity of fused embeddings">
          <ul className="divide-y divide-line">
            {obs.neighbours.map((n) => (
              <li key={n.id} className="flex items-center justify-between gap-3 py-2 text-sm">
                <button className="font-mono text-xs text-forest-700 hover:underline disabled:no-underline disabled:text-slate-500" disabled={!onOpen} onClick={() => onOpen?.(n.id)}>{n.id}</button>
                <span className="flex-1 truncate text-slate-600">{n.label ? labelName(n.label, names) : n.cluster_id ? n.cluster_id.replace('unknown_', 'Unknown Cluster #') : '—'}</span>
                <BucketBadge bucket={n.bucket} />
                <span className="w-14 text-right font-mono text-xs tabular">{num(n.similarity, 3)}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}
    </div>
  )
}

function Verdict({ obs, name, threshold }: { obs: Observation; name: string; threshold: number }) {
  const m = BUCKET_META[obs.bucket]
  const md = obs.metadata
  // Older sound-only uploads were saved with the form's camera-trap default.
  const sensor = obs.modality === 'audio' && md.sensor?.startsWith('Camera Trap') ? 'Bioacoustic Recorder' : md.sensor
  return (
    <section className="rounded-xl border border-line bg-white">
      <div className="flex flex-wrap items-start justify-between gap-6 p-5">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <BucketBadge bucket={obs.bucket} size="lg" />
            {obs.conflict && <Pill tone="amber"><GitCompareArrows className="h-3 w-3" />Cross-modal conflict</Pill>}
            {obs.plausibility.score != null && obs.plausibility.score < 0.5 && <Pill tone="red"><AlertTriangle className="h-3 w-3" />Ecologically implausible</Pill>}
            {obs.review.status !== 'auto' && obs.review.status !== 'pending' && <Pill tone="forest"><CheckCircle2 className="h-3 w-3" />{obs.review.status}</Pill>}
          </div>
          <h2 className="mt-3 text-2xl font-semibold tracking-tight">{name}</h2>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-slate-500">
            {obs.species && !obs.species.is_noise && <span className="italic">{obs.species.scientific}</span>}
            {obs.species && !obs.species.is_noise && <span className="flex items-center gap-1.5"><IucnBadge code={obs.species.iucn} />{obs.species.iucn_label}</span>}
            {obs.species?.endemic && <Pill tone="forest">Western Ghats endemic</Pill>}
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
            <span className="font-mono">{obs.id}</span>
            <span>{fmtDate(obs.created_at)}</span>
            {(md.lat != null && md.lon != null) && <span className="flex items-center gap-1 font-mono"><MapPin className="h-3 w-3" />{md.lat.toFixed(4)}, {md.lon.toFixed(4)}</span>}
            {md.elevation != null && <span className="font-mono">{Math.round(md.elevation).toLocaleString()} m</span>}
            {md.habitat && <span>{md.habitat}</span>}
            {md.time_of_day && <span className="capitalize">{md.time_of_day}</span>}
            {md.site && <span>{md.site}</span>}
            {sensor && <span>{sensor}</span>}
            {md.weather && <span>Weather: {md.weather}</span>}
          </div>
        </div>
        <div className="w-full max-w-xs space-y-3">
          <Meter label="Combined certainty" right={num(obs.scores.certainty)} value={obs.scores.certainty} threshold={threshold} color={m.color} />
          <Meter label="Prototype similarity (NCM)" right={num(obs.scores.nearest_similarity)} value={obs.scores.nearest_similarity} color="#64748B" />
          <Meter label="Scientific priority" right={num(obs.priority.score)} value={obs.priority.score} color="#1B4332" />
          <SafeWidget><ExportEvidence obs={obs} /></SafeWidget>
        </div>
      </div>
      <div className="border-t border-line bg-slate-50/60 px-5 py-3">
        <div className="mb-1.5 flex flex-wrap items-center gap-2">
          <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">Why this bucket</p>
          <BucketBadge bucket={obs.bucket} />
        </div>
        {obs.triage?.summary && <p className="mb-1 text-sm font-medium text-ink">{obs.triage.summary}</p>}
        <ul className="space-y-0.5 text-sm text-slate-700">{obs.reasons.map((r, i) => <li key={i}>• {r}</li>)}</ul>
        {!!obs.triage?.cautions?.length && <ul className="mt-1.5 space-y-0.5 text-sm text-amber-800">{obs.triage.cautions.map((c) => <li key={c} className="flex items-start gap-1.5"><AlertTriangle className="mt-1 h-3 w-3 shrink-0" />{c}</li>)}</ul>}
        {!!obs.triage?.evidence?.length && (
          <dl className="mt-3 grid gap-x-8 border-t border-line pt-2 sm:grid-cols-2">
            {obs.triage.evidence.map((e) => (
              <div key={e.check} className="flex items-baseline gap-2 py-1 text-xs">
                <span className={cx('h-1.5 w-1.5 shrink-0 -translate-y-px rounded-full', e.ok == null ? 'bg-slate-300' : e.ok ? 'bg-emerald-500' : 'bg-amber-500')} />
                <dt className="shrink-0 text-slate-500">{e.check}</dt>
                <dd className="flex-1 text-right"><span className="font-mono tabular text-ink">{e.value}</span> <span className="text-slate-500">{e.reading}</span></dd>
              </div>
            ))}
          </dl>
        )}
      </div>
    </section>
  )
}

const MODALITY: Record<ModalityStatus, { label: string; tone: 'slate' | 'forest' | 'amber' }> = {
  audio_only: { label: 'Sound only', tone: 'slate' }, image_only: { label: 'Photo only', tone: 'slate' },
  multimodal_agree: { label: 'Photo and sound agree', tone: 'forest' }, multimodal_conflict: { label: 'Photo and sound conflict', tone: 'amber' },
}

function ModalityCard({ obs }: { obs: Observation }) {
  const c = obs.conflict_resolution, s = obs.modality_status && MODALITY[obs.modality_status]
  if (!c || !s) return null
  return (
    <section className="rounded-xl border border-line bg-white px-5 py-4">
      <div className="flex flex-wrap items-center gap-2"><h3 className="text-sm font-semibold">How the evidence was combined</h3><Pill tone={s.tone}>{s.label}</Pill></div>
      <p className="mt-1.5 text-sm text-slate-600">{c.explanation}</p>
      {c.candidates.length > 1 && (
        <div className="mt-3 overflow-x-auto"><table className="w-full min-w-[460px] text-left text-xs">
          <thead className="text-slate-400"><tr>{['Source', 'Heard or seen', 'Confidence', 'Signal quality', 'Ecological fit', 'Weight'].map((h) => <th key={h} className="py-1 pr-3 font-medium">{h}</th>)}</tr></thead>
          <tbody>{c.candidates.map((x) => (
            <tr key={x.modality} className="border-t border-line"><td className="py-1.5 pr-3">{x.modality === 'image' ? 'Photo' : 'Sound'}</td><td className="pr-3 font-medium">{x.name ?? '—'}</td>
              <td className="pr-3 font-mono">{pct(x.confidence)}</td><td className="pr-3 font-mono">{num(x.signal_quality)}</td><td className="pr-3 font-mono">{x.ecological_weight == null ? 'not used' : num(x.ecological_weight)}</td><td className="font-mono">{num(x.weight)}</td></tr>
          ))}</tbody>
        </table></div>
      )}
    </section>
  )
}

function ConflictCard({ obs, names }: { obs: Observation; names: Record<string, string> }) {
  const cr = obs.brief.conflict_resolution
  return (
    <section className="rounded-xl border border-amber-200 bg-amber-50/50 p-5">
      <div className="flex items-center gap-2 text-sm font-semibold text-amber-900"><GitCompareArrows className="h-4 w-4" />Cross-modal conflict</div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        {(['image', 'audio'] as const).map((m) => obs.predictions[m] && (
          <div key={m} className="rounded-lg border border-amber-200 bg-white px-3 py-2">
            <div className="text-[11px] uppercase tracking-wide text-slate-400">{m} model</div>
            <div className="text-sm font-medium">{labelName(obs.predictions[m]!.top, names)} <span className="font-mono text-xs text-slate-500">{pct(obs.predictions[m]!.top_prob)}</span></div>
          </div>
        ))}
      </div>
      {cr && (
        <div className="mt-3 text-sm text-slate-700">
          <span className="mr-2 rounded bg-white px-1.5 py-0.5 text-xs font-medium text-amber-900 ring-1 ring-amber-200">{cr.type}</span>
          {cr.explanation}
        </div>
      )}
    </section>
  )
}

const CHECK_ROWS = [
  { key: 'Habitat', label: 'Habitat' },
  { key: 'Elevation', label: 'Elevation' },
  { key: 'Activity', label: 'Time of day' },
]

function PlausibilityCard({ obs }: { obs: Observation }) {
  const p = obs.plausibility
  const sp = obs.species
  const applicable = obs.bucket === 'known' && sp && !sp.is_noise
  const tone = p.score == null ? 'text-slate-500' : p.score >= 0.75 ? 'text-emerald-700' : p.score >= 0.5 ? 'text-amber-700' : 'text-red-700'
  return (
    <Card title={<span className="flex items-center gap-2"><Leaf className="h-3.5 w-3.5 text-forest-600" />Ecological plausibility</span>}
      subtitle="Rule-based check against the local species metadata"
      action={p.score != null ? <div className="text-right"><div className={cx('font-mono text-lg font-semibold', tone)}>{num(p.score)}</div><div className="text-[10px] uppercase tracking-wide text-slate-400">score</div></div> : undefined}>
      {!applicable ? (
        <p className="text-sm text-slate-500">{obs.bucket === 'unknown' ? 'Not applied: the signal does not match a known species, so there is no range to check against. It is held for discovery instead.' : obs.bucket === 'noise' ? 'Not applied: no biological signal was found.' : 'Applied once a reviewer confirms the species.'}</p>
      ) : (
        <ul className="divide-y divide-line">
          {CHECK_ROWS.map(({ key, label }) => {
            const c = p.checks.find((x) => x.check === key)
            return (
              <li key={key} className="flex items-start gap-3 py-2.5 text-sm">
                {c ? (c.ok ? <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" /> : <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />) : <MinusCircle className="mt-0.5 h-4 w-4 shrink-0 text-slate-300" />}
                <span className="w-24 shrink-0 font-medium">{label}</span>
                <span className="text-slate-600">{c ? c.detail : 'No metadata provided'}</span>
              </li>
            )
          })}
          <li className="flex items-start gap-3 py-2.5 text-sm">
            <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center"><IucnBadge code={sp.iucn} /></span>
            <span className="w-24 shrink-0 pl-3 font-medium">IUCN status</span>
            <span className="text-slate-600">{sp.iucn_label}{sp.endemic ? ' · Western Ghats endemic' : ''}</span>
          </li>
        </ul>
      )}
    </Card>
  )
}

function VideoCard({ obs }: { obs: Observation }) {
  const v = obs.video!
  return (
    <Card title={<span className="flex items-center gap-2"><Film className="h-3.5 w-3.5 text-forest-600" />Video</span>}
      subtitle={`${v.frames_sampled} frames sampled${v.duration ? ` from ${v.duration.toFixed(1)} s` : ''} · sharpest frame used for vision · ${v.has_audio ? 'audio track extracted for acoustics' : 'no audio track found'}`}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
        <video src={mediaUrl(v.url)} controls className="w-full rounded-lg border border-line bg-slate-900" />
        <div className="grid grid-cols-4 gap-2 self-start">
          {v.frames.map((f, i) => (
            <figure key={f.url} className={cx('overflow-hidden rounded-md border', f.key ? 'border-emerald-500 ring-2 ring-emerald-500/30' : 'border-line')}>
              <img src={mediaUrl(f.url)} alt={`Frame ${i + 1}`} className="aspect-video w-full object-cover" />
              <figcaption className="flex justify-between px-1.5 py-1 font-mono text-[10px] text-slate-500"><span>{f.t != null ? `${f.t.toFixed(1)}s` : `#${i + 1}`}</span><span className={f.key ? 'font-semibold text-emerald-700' : ''}>{f.key ? 'key' : num(f.quality)}</span></figcaption>
            </figure>
          ))}
        </div>
      </div>
    </Card>
  )
}

function BriefCard({ obs }: { obs: Observation }) {
  const b = obs.brief
  const tone = b.verdict === 'Plausible' ? 'text-emerald-700' : b.verdict === 'Implausible' ? 'text-red-700' : b.verdict === 'Questionable' ? 'text-amber-700' : 'text-slate-500'
  return (
    <Card title={<span className="flex items-center gap-2"><Sparkles className="h-3.5 w-3.5 text-forest-600" />Ecological brief</span>}
      subtitle="Generated locally from species metadata and ChromaDB evidence"
      action={<div className={cx('text-sm font-semibold', tone)}>{b.verdict}</div>}>
      <p className="text-[15px] leading-relaxed text-slate-700">{b.brief}</p>
      {b.recommended_actions.length > 0 && (
        <div className="mt-4">
          <p className="mb-2 text-[11px] font-medium uppercase tracking-wide text-slate-400">Recommended actions</p>
          <ul className="space-y-1.5">{b.recommended_actions.map((a) => <li key={a} className="flex items-start gap-2 text-sm"><span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-forest-500" />{a}</li>)}</ul>
        </div>
      )}
    </Card>
  )
}

function PredList({ p, names }: { p: ModalityPrediction; names: Record<string, string> }) {
  return (
    <div>
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-medium capitalize text-ink">{p.modality} model</span>
        <span className="font-mono text-slate-400">Edge Impulse · {p.latency_ms} ms</span>
      </div>
      <div className="space-y-1.5">
        {p.ranked.slice(0, 4).map((r, i) => (
          <div key={r.label} className="flex items-center gap-2 text-xs">
            <span className={cx('w-40 truncate', i === 0 ? 'font-medium text-ink' : 'text-slate-500')}>{labelName(r.label, names)}</span>
            <div className="relative h-1.5 flex-1 rounded-full bg-slate-100"><div className="absolute inset-y-0 left-0 rounded-full bg-forest-500" style={{ width: `${r.prob * 100}%`, opacity: i === 0 ? 1 : 0.45 }} /></div>
            <span className="w-10 text-right font-mono tabular text-slate-600">{pct(r.prob)}</span>
          </div>
        ))}
      </div>
      {p.error && <p className="mt-1 text-[11px] text-amber-700">{p.error}</p>}
    </div>
  )
}

function ModelCard({ obs, names }: { obs: Observation; names: Record<string, string> }) {
  return (
    <Card title={<span className="flex items-center gap-2"><BrainCircuit className="h-3.5 w-3.5 text-forest-600" />Open-set evidence</span>} subtitle="Edge Impulse outputs · NCM prototypes · signal QC">
      <div className="space-y-4">
        {obs.predictions.image && <PredList p={obs.predictions.image} names={names} />}
        {obs.predictions.audio && <PredList p={obs.predictions.audio} names={names} />}
      </div>
      <dl className="mt-4 divide-y divide-line border-t border-line pt-2">
        <KV k="Classifier (fused)" v={num(obs.scores.classifier, 3)} mono />
        <KV k="Prototype sim. (predicted class)" v={num(obs.scores.prototype_similarity, 3)} mono />
        <KV k="Signal quality" v={num(obs.scores.signal_quality, 3)} mono />
        <KV k="NCM agreement" v={obs.scores.ncm_agree ? 'agrees' : 'disagrees'} />
        <KV k="Novelty" v={num(obs.scores.novelty, 3)} mono />
        <KV k="Priority = novelty · IUCN risk · anomaly" v={`${num(obs.priority.novelty)} · ${num(obs.priority.risk)} · ${num(obs.priority.anomaly)}`} mono />
      </dl>
      {obs.nearest_prototypes.length > 0 && (
        <div className="mt-3">
          <p className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-slate-400">Nearest class prototypes</p>
          {obs.nearest_prototypes.map((p) => (
            <div key={p.label} className="flex justify-between py-0.5 text-xs"><span className="text-slate-600">{p.display || labelName(p.label, names)}{p.custom && <span className="ml-1 text-indigo-600">(learned)</span>}</span><span className="font-mono tabular">{num(p.similarity, 3)}</span></div>
          ))}
        </div>
      )}
    </Card>
  )
}

function ReviewCard({ obs, onChange }: { obs: Observation; onChange?: (o: Observation) => void }) {
  const { species } = useSpecies()
  const [mode, setMode] = useState<'none' | 'relabel' | 'taxon'>('none')
  const [label, setLabel] = useState('')
  const [taxon, setTaxon] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const act = async (action: string, extra: Record<string, string> = {}) => {
    setBusy(action); setErr(null)
    try { const o = await api.review(obs.id, { action, ...extra }); onChange?.(o); setMode('none') } catch (e) { setErr((e as Error).message) } finally { setBusy(null) }
  }
  return (
    <Card title={<span className="flex items-center gap-2"><FlaskConical className="h-3.5 w-3.5 text-forest-600" />Ecologist review</span>} subtitle="Human-in-the-loop · verified labels update ChromaDB prototypes">
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="primary" loading={busy === 'confirm'} onClick={() => act('confirm')} disabled={!obs.label}><CheckCircle2 className="h-3.5 w-3.5" />Confirm</Button>
        <Button size="sm" onClick={() => setMode(mode === 'relabel' ? 'none' : 'relabel')}>Relabel</Button>
        <Button size="sm" onClick={() => setMode(mode === 'taxon' ? 'none' : 'taxon')}>New taxon</Button>
        <Button size="sm" variant="ghost" loading={busy === 'mark_unknown'} onClick={() => act('mark_unknown')}>Mark unknown</Button>
        <Button size="sm" variant="ghost" loading={busy === 'mark_noise'} onClick={() => act('mark_noise')}><CircleSlash className="h-3.5 w-3.5" />Noise</Button>
      </div>
      {mode === 'relabel' && (
        <div className="mt-3 flex gap-2">
          <select value={label} onChange={(e) => setLabel(e.target.value)} className="h-8 flex-1 rounded-lg border border-line bg-white px-2 text-sm">
            <option value="">Choose species…</option>
            {species.map((s) => <option key={s.id} value={s.id}>{s.common}{s.is_noise ? ' (noise)' : ''}</option>)}
          </select>
          <Button size="sm" variant="primary" disabled={!label} loading={busy === 'relabel'} onClick={() => act('relabel', { label })}>Save</Button>
        </div>
      )}
      {mode === 'taxon' && (
        <div className="mt-3 flex gap-2">
          <input value={taxon} onChange={(e) => setTaxon(e.target.value)} placeholder="e.g. Raorchestes sp. 'Avalanche'" className="h-8 flex-1 rounded-lg border border-line px-2 text-sm" />
          <Button size="sm" variant="primary" disabled={taxon.length < 2} loading={busy === 'new_taxon'} onClick={() => act('new_taxon', { name: taxon })}>Create</Button>
        </div>
      )}
      {err && <p className="mt-2 text-xs text-red-600">{err}</p>}
      <p className="mt-3 text-xs text-slate-500">Status: <span className="font-medium text-ink">{obs.review.status}</span>{obs.review.by && <> · by {obs.review.by}</>}</p>
    </Card>
  )
}
