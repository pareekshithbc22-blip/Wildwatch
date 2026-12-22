import { BrainCog } from 'lucide-react'
import type { Observation } from '../lib/api'
import { num, pct } from '../lib/format'
import { Card, KV } from './ui'

export function SslCard({ obs }: { obs: Observation }) {
  const s = obs.ssl
  if (!s || obs.bucket === 'noise') return null
  const rows = Object.entries(s.modalities ?? {})
  return (
    <Card title={<span className="flex items-center gap-2"><BrainCog className="h-3.5 w-3.5 text-forest-600" />Self-supervised adapter</span>} subtitle="A second opinion on the embedding. It does not decide the bucket.">
      {rows.length === 0 ? (
        <p className="text-sm text-slate-500">{s.status === 'not_trained' ? 'Not trained when this was analysed. Train it on the Settings page.' : 'No adapter score for this observation.'}</p>
      ) : rows.map(([m, r]) => (
        <dl key={m} className="divide-y divide-line">
          <KV k={`Consistency (${m})`} v={num(r.ssl_consistency_score, 3)} mono />
          <KV k="Novelty distance, refined" v={r.refined_novelty == null ? 'nothing to compare yet' : num(r.refined_novelty, 3)} mono={r.refined_novelty != null} />
          <KV k="Novelty distance, original" v={num(r.original_novelty, 3)} mono />
          {r.prototype_agreement != null && <KV k="Match with its learned prototype" v={pct(r.prototype_agreement)} mono />}
          <KV k="Compared with" v={`${r.references} known example${r.references === 1 ? '' : 's'}`} />
        </dl>
      ))}
      {rows.length > 0 && <p className="mt-2 text-[11px] text-slate-400">Consistency is how alike the embedding stays when the file is slightly changed (1 is identical). Novelty is the distance to the closest known example.</p>}
    </Card>
  )
}
