import { useEffect, useState } from 'react'
import { CheckCircle2, Cpu, Database, Leaf, RotateCcw, SlidersHorizontal, XCircle } from 'lucide-react'
import { SslStatusCard } from '../components/SslStatusCard'
import { TtaStatusCard } from '../components/TtaCard'
import { SafeWidget } from '../components/SafeWidget'
import { api, type Settings, type SystemStatus } from '../lib/api'
import { Button, Card, ErrorNote, KV, PageHeader, Pill, Spinner } from '../components/ui'

const SLIDERS: { key: keyof Settings; label: string; min: number; max: number; step: number; help: string; fmt?: (v: number) => string }[] = [
  { key: 'known_threshold', label: 'Open-set confidence threshold (Known)', min: 0.4, max: 0.95, step: 0.01, help: 'Combined certainty needed to auto-accept as a Known species. A taxonomy species whose own prototype is the closest match, at 0.65 similarity or more, is also accepted. Higher = more items go to review.' },
  { key: 'novelty_threshold', label: 'Novelty threshold', min: 0.3, max: 0.9, step: 0.01, help: 'If similarity to the nearest ChromaDB prototype is below this, a clear biological signal is routed to Unfamiliar / Novel.' },
  { key: 'min_signal_quality', label: 'Minimum signal quality', min: 0, max: 0.8, step: 0.01, help: 'Below this, blur / IR-night / low-SNR inputs are held as Ambiguous (covariate shift).' },
  { key: 'min_snr_db', label: 'Minimum acoustic SNR', min: -5, max: 15, step: 0.5, help: 'Audio below this SNR with no biological band activity is routed to Environmental Noise.', fmt: (v) => `${v.toFixed(1)} dB` },
]

export default function System() {
  const [s, setS] = useState<SystemStatus | null>(null)
  const [draft, setDraft] = useState<Settings | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const load = () => api.system().then((x) => { setS(x); setDraft(x.settings) }).catch((e) => setErr(e.message))
  useEffect(() => { load() }, [])

  const apply = async (values: Settings) => {
    setBusy('apply'); setMsg(null)
    try { const r = await api.updateSettings({ ...values, reroute: true }); setMsg(`Saved. ${r.rerouted} stored observations changed bucket under the new thresholds.`); load() } catch (e) { setErr((e as Error).message) } finally { setBusy(null) }
  }
  const reset = async () => {
    if (!window.confirm('Wipe ChromaDB and re-seed demo data? Uploaded observations will be deleted.')) return
    setBusy('reset')
    try { const r = await api.reset(); setMsg(`Database reset · ${r.observations} seed observations loaded.`); load() } catch (e) { setErr((e as Error).message) } finally { setBusy(null) }
  }

  if (!s || !draft) return err ? <ErrorNote error={err} /> : <Card><Spinner label="Loading system status…" /></Card>
  const dirty = SLIDERS.some(({ key }) => draft[key] !== s.settings[key])

  return (
    <>
      <PageHeader eyebrow="Settings" title="Settings" description="Tune the four open-set routing thresholds and check the status of the recognition models, vector store and ecological reasoner." />
      <ErrorNote error={err} />
      <Card title={<span className="flex items-center gap-2"><SlidersHorizontal className="h-3.5 w-3.5 text-forest-600" />Open-set routing thresholds</span>}
        subtitle="Applying re-routes every stored observation (no model calls) and re-runs HDBSCAN"
        action={<div className="flex gap-2">
          <Button size="sm" variant="ghost" onClick={() => setDraft(s.defaults)}>Defaults</Button>
          <Button size="sm" variant="primary" disabled={!dirty} loading={busy === 'apply'} onClick={() => apply(draft)}>Apply & re-route</Button>
        </div>}>
        <div className="grid gap-x-10 gap-y-6 md:grid-cols-2">
          {SLIDERS.map((sl) => (
            <div key={sl.key}>
              <div className="flex items-baseline justify-between">
                <label htmlFor={sl.key} className="text-sm font-medium">{sl.label}</label>
                <span className="font-mono text-sm tabular">{sl.fmt ? sl.fmt(draft[sl.key]) : draft[sl.key].toFixed(2)}</span>
              </div>
              <input id={sl.key} type="range" min={sl.min} max={sl.max} step={sl.step} value={draft[sl.key]} onChange={(e) => setDraft({ ...draft, [sl.key]: +e.target.value })} className="mt-2 w-full" />
              <p className="mt-1 text-xs text-slate-500">{sl.help}</p>
            </div>
          ))}
        </div>
        {msg && <p className="mt-4 rounded-lg bg-forest-50 px-3 py-2 text-sm text-forest-700">{msg}</p>}
      </Card>

      <div className="mt-6 grid gap-6 xl:grid-cols-3">
        <Card title={<span className="flex items-center gap-2"><Database className="h-3.5 w-3.5 text-forest-600" />ChromaDB</span>} subtitle="chromadb.PersistentClient">
          <dl className="divide-y divide-line">
            <KV k="Observation vectors" v={s.chroma.observation_vectors.toLocaleString()} mono />
            <KV k="Class prototypes" v={s.chroma.prototype_vectors} mono />
            <KV k="Learned (ecologist) prototypes" v={s.chroma.custom_prototypes} mono />
            <KV k="Embedding dimension" v={s.chroma.embedding_dim} mono />
            <KV k="Unknown clusters" v={s.clusters} mono />
            <KV k="Distance" v="cosine (HNSW)" />
          </dl>
        </Card>

        <Card title={<span className="flex items-center gap-2"><Cpu className="h-3.5 w-3.5 text-forest-600" />Edge Impulse models</span>} subtitle="Per-modality recognition">
          <div className="space-y-3">
            {Object.entries(s.edge_impulse.models).map(([m, st]) => (
              <div key={m} className="flex items-center justify-between rounded-xl border border-line px-3 py-2.5">
                <div>
                  <div className="text-sm font-medium">{m === 'audio' ? 'Audio MFE classifier' : 'Visual classifier'}</div>
                  <div className="text-xs text-slate-500">{m === 'audio' ? 'Mel-filterbank energy features → species / noise classes' : 'Camera-trap frames → species / empty-frame classes'}</div>
                </div>
                <Pill tone={st.connected || st.backend === 'mock' ? 'forest' : 'red'}>{st.connected || st.backend === 'mock' ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}{st.connected || st.backend === 'mock' ? 'Ready' : 'Offline'}</Pill>
              </div>
            ))}
          </div>
        </Card>

        <Card title={<span className="flex items-center gap-2"><Leaf className="h-3.5 w-3.5 text-forest-600" />Ecological reasoner</span>} subtitle="Runs locally in the WildWatch backend">
          <dl className="divide-y divide-line">
            <KV k="Status" v={<Pill tone="forest"><CheckCircle2 className="h-3 w-3" />Active · local</Pill>} />
            <KV k="Knowledge" v="species metadata + ChromaDB prototypes" />
            <KV k="Output" v="plausibility · conflict resolution · brief" />
            <KV k="Checks" v="elevation · habitat · activity time · IUCN" />
          </dl>
        </Card>
      </div>

      <SafeWidget><SslStatusCard status={s.ssl_adapter} onTrained={(x) => setS({ ...s, ssl_adapter: x })} /></SafeWidget>
      <SafeWidget><TtaStatusCard status={s.tta} /></SafeWidget>

      <Card className="mt-6" title="Demo data">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-slate-600">Wipe ChromaDB and the observation log, then reload the seed dataset.</p>
          <Button variant="danger" loading={busy === 'reset'} onClick={reset}><RotateCcw className="h-3.5 w-3.5" />Reset & re-seed</Button>
        </div>
      </Card>
    </>
  )
}
