import type { Bucket } from './api'

export const BUCKETS: Bucket[] = ['known', 'unknown', 'ambiguous', 'noise']

export const BUCKET_META: Record<Bucket, { label: string; short: string; color: string; pill: string; dot: string; desc: string }> = {
  known: { label: 'Known', short: 'Known', color: '#059669', pill: 'bg-emerald-50 text-emerald-700 ring-emerald-200', dot: 'bg-emerald-500', desc: 'High confidence and agreement with a known prototype' },
  unknown: { label: 'Unfamiliar / Novel', short: 'Novel', color: '#4F46E5', pill: 'bg-indigo-50 text-indigo-700 ring-indigo-200', dot: 'bg-indigo-500', desc: 'Clear biological signal far from every known prototype' },
  ambiguous: { label: 'Ambiguous', short: 'Ambiguous', color: '#D97706', pill: 'bg-amber-50 text-amber-800 ring-amber-200', dot: 'bg-amber-500', desc: 'Covariate shift, overlapping calls or cross-modal conflict' },
  noise: { label: 'Environmental Noise', short: 'Noise', color: '#64748B', pill: 'bg-slate-100 text-slate-600 ring-slate-200', dot: 'bg-slate-400', desc: 'Rain, engines, other non-animal sounds or an empty frame' },
}

export const IUCN_STYLE: Record<string, string> = {
  CR: 'bg-red-50 text-red-700 ring-red-200', EN: 'bg-orange-50 text-orange-700 ring-orange-200',
  VU: 'bg-amber-50 text-amber-800 ring-amber-200', NT: 'bg-lime-50 text-lime-800 ring-lime-200',
  LC: 'bg-slate-50 text-slate-600 ring-slate-200', DD: 'bg-slate-50 text-slate-600 ring-slate-200',
}

export const pct = (v: number | null | undefined, d = 0) => (v == null ? '—' : `${(v * 100).toFixed(d)}%`)
export const num = (v: number | null | undefined, d = 2) => (v == null ? '—' : v.toFixed(d))
export const titleCase = (s: string) => s.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
export const fmtDate = (iso: string) => new Date(iso).toLocaleString(undefined, { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })
export const fmtHz = (hz: number) => (hz >= 1000 ? `${(hz / 1000).toFixed(1)} kHz` : `${Math.round(hz)} Hz`)

export function labelName(id: string | null | undefined, names: Record<string, string>) {
  if (!id) return '—'
  return names[id] ?? titleCase(id.replace(/^custom_/, ''))
}
