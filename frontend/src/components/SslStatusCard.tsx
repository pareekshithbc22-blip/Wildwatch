import { useState } from 'react'
import { BrainCog, Play } from 'lucide-react'
import { api, type SslStatus } from '../lib/api'
import { fmtDate, num, pct } from '../lib/format'
import { Button, Card, Pill } from './ui'

export function SslStatusCard({ status, onTrained }: { status?: SslStatus; onTrained: (s: SslStatus) => void }) {
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  if (!status) return null
  const train = async () => {
    setBusy(true); setMsg(null)
    try { const r = await api.trainSsl(); setMsg(r.message ?? null); onTrained(r) } catch (e) { setMsg((e as Error).message) } finally { setBusy(false) }
  }
  const spaces = Object.entries(status.spaces)
  return (
    <Card className="mt-6" title={<span className="flex items-center gap-2"><BrainCog className="h-3.5 w-3.5 text-forest-600" />Self-supervised adapter</span>}
      subtitle={status.trained && status.trained_at ? `Trained ${fmtDate(status.trained_at)} in ${status.seconds} s · saved in ${status.file} · the ONNX models are not changed` : 'Not trained yet · the ONNX models are not changed'}
      action={<Button size="sm" loading={busy} onClick={train}>{!busy && <Play className="h-3.5 w-3.5" />}{status.trained ? 'Train again' : 'Train'}</Button>}>
      {status.error && <p className="mb-2 text-sm text-red-700">{status.error}</p>}
      {msg && <p className="mb-3 rounded-lg bg-forest-50 px-3 py-2 text-sm text-forest-700">{msg}</p>}
      {spaces.length === 0 ? <p className="text-sm text-slate-500">It learns from about half of the stored photos and recordings of animals, without labels. Everything works without it.</p> : (
        <div className="overflow-x-auto"><table className="w-full min-w-[640px] text-left text-sm">
          <thead className="text-xs text-slate-400"><tr>{['', 'Real observations', 'Made-up examples', 'Loss', 'Finds its own disturbed copy', 'Used in clusters'].map((h) => <th key={h} className="py-1.5 pr-4 font-medium">{h}</th>)}</tr></thead>
          <tbody>{spaces.map(([m, s]) => (
            <tr key={m} className="border-t border-line align-top">
              <td className="py-2 pr-4 font-medium">{m === 'audio' ? 'Sound' : 'Photo'}</td>
              <td className="py-2 pr-4">{s.real_used} of {s.real_available}<div className="text-xs text-slate-500">{s.real_views} disturbed views{s.prototypes != null && ` · ${s.prototypes} prototype${s.prototypes === 1 ? '' : 's'}`}</div></td>
              <td className="py-2 pr-4">{s.synthetic_used}<div className="text-xs text-slate-500">{s.synthetic_views} disturbed views</div></td>
              <td className="py-2 pr-4 font-mono text-xs">{num(s.loss_first)} → {num(s.loss_last)}</td>
              <td className="py-2 pr-4"><span className="font-mono text-xs">{pct(s.check.adapted.view_match, 1)}</span> <span className="text-xs text-slate-500">(before: {pct(s.check.original.view_match, 1)})</span><div className="text-xs text-slate-500">checked on {s.check_on}</div></td>
              <td className="py-2"><Pill tone={s.active ? 'forest' : 'slate'}>{s.active ? 'Yes' : 'No, it did worse'}</Pill></td>
            </tr>
          ))}</tbody>
        </table></div>
      )}
      {spaces.some(([, s]) => !s.enough_real_data) && <p className="mt-3 text-xs text-slate-500">There are too few stored observations to tell whether the adapter helps on real data. Train it again once there are 40 or more.</p>}
    </Card>
  )
}
