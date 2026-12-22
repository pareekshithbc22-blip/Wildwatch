import { Copy } from 'lucide-react'
import type { Observation, TtaStatus } from '../lib/api'
import { fmtDate, labelName, num, pct } from '../lib/format'
import { Card, KV, Pill } from './ui'

const TITLE = <span className="flex items-center gap-2"><Copy className="h-3.5 w-3.5 text-forest-600" />Confidence check</span>

export function TtaCard({ obs, names }: { obs: Observation; names: Record<string, string> }) {
  const t = obs.tta
  if (!t) return null
  const rows = Object.entries(t.modalities ?? {})
  return (
    <Card title={TITLE} subtitle="Test-time augmentation: the model also looks at slightly changed copies. It does not decide the bucket.">
      {rows.length === 0 ? <p className="text-sm text-slate-500">It could not be worked out for this observation. The raw confidence stands.</p> : rows.map(([m, r]) => (
        <div key={m} className="mt-3 first:mt-0">
          <p className="text-xs font-medium">{m === 'audio' ? 'Sound' : 'Photo'}: {labelName(r.label, names)}</p>
          <dl className="divide-y divide-line">
            <KV k="Raw confidence" v={pct(r.raw_confidence, 1)} mono />
            <KV k={r.fitted ? 'Calibrated confidence' : 'Confidence over all copies'} v={pct(r.tta_calibrated_confidence, 1)} mono />
            <KV k="Copies that give the same name" v={`${Math.round(r.view_agreement * r.views)} of ${r.views}`} />
          </dl>
          {!r.same_label && <p className="mt-1 text-xs text-amber-800">Taken together, the copies point to {labelName(r.tta_label, names)} instead.</p>}
          {!r.fitted && <p className="mt-1 text-[11px] text-slate-400">Averaged only. There is no labelled test set for photos to calibrate it on.</p>}
        </div>
      ))}
    </Card>
  )
}

export function TtaStatusCard({ status }: { status?: TtaStatus }) {
  if (!status) return null
  const a = status.calibration?.audio
  const rows = a ? ([['Raw model', a.accuracy_raw, a.held_out.raw], ['With copies, calibrated', a.accuracy_tta, a.held_out.tta_calibrated]] as const) : []
  return (
    <Card className="mt-6" title={TITLE} subtitle={`Test-time augmentation · ${status.audio_views} versions of each recording, ${status.image_views} of each photo · it never changes the bucket`}
      action={<Pill tone={status.enabled ? 'forest' : 'slate'}>{status.enabled ? 'On' : 'Off'}</Pill>}>
      {!a ? <p className="text-sm text-slate-500">Not measured yet.</p> : (
        <>
          <div className="overflow-x-auto"><table className="w-full min-w-[520px] text-left text-sm">
            <thead className="text-xs text-slate-400"><tr>{['Sound', 'Names the right class', 'Average confidence', 'Calibration error', 'Brier score'].map((h) => <th key={h} className="py-1.5 pr-4 font-medium">{h}</th>)}</tr></thead>
            <tbody>{rows.map(([k, acc, c]) => (
              <tr key={k} className="border-t border-line"><td className="py-2 pr-4 font-medium">{k}</td><td className="pr-4 font-mono text-xs">{pct(acc, 2)}</td><td className="pr-4 font-mono text-xs">{pct(c.mean_confidence, 1)}</td><td className="pr-4 font-mono text-xs">{num(c.ece, 3)}</td><td className="font-mono text-xs">{num(c.brier, 3)}</td></tr>
            ))}</tbody>
          </table></div>
          <p className="mt-3 text-xs text-slate-500">Measured {fmtDate(a.measured_at)} on {a.files} labelled recordings ({a.source}). Lower is better for the last two columns. The copies corrected {a.tta_fixed} names and spoiled {a.tta_broke}. Photos are averaged but not calibrated, because there is no labelled test set for them.</p>
        </>
      )}
    </Card>
  )
}
