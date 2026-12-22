import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, CornerDownLeft, FileSearch, Search } from 'lucide-react'
import { useObservations } from '../lib/data'
import { BucketBadge, cx } from './ui'
import type { NavItem } from '../nav'

interface Item { id: string; group: string; label: string; hint?: string; icon?: React.ReactNode; run: () => void; right?: React.ReactNode }

export function CommandPalette({ open, onClose, nav }: { open: boolean; onClose: () => void; nav: NavItem[] }) {
  const navigate = useNavigate()
  const { rows } = useObservations()
  const [q, setQ] = useState('')
  const [sel, setSel] = useState(0)
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => { if (open) { setQ(''); setSel(0); setTimeout(() => input.current?.focus(), 10) } }, [open])

  const items = useMemo<Item[]>(() => {
    const ql = q.trim().toLowerCase()
    const go = (to: string) => () => { navigate(to); onClose() }
    const pages: Item[] = nav.map((n) => ({ id: 'p' + n.to, group: 'Go to', label: n.label, hint: n.hint, icon: <n.icon className="h-4 w-4" />, run: go(n.to) }))
    const actions: Item[] = [
      { id: 'a1', group: 'Actions', label: 'Identify a new observation', hint: 'Image, audio, video or paired', run: go('/identify') },
      { id: 'a2', group: 'Actions', label: 'Batch import a field dataset', hint: 'CSV + media, from Identify', run: go('/identify') },
      { id: 'a3', group: 'Actions', label: 'Browse taxonomy and lineage', hint: 'Class → order → family → genus → species', run: go('/taxonomy') },
      { id: 'a4', group: 'Actions', label: 'Inspect unknown clusters', hint: 'Discovery map', run: go('/discovery') },
    ]
    const match = (s: string) => !ql || s.toLowerCase().includes(ql)
    const out = [...pages.filter((i) => match(i.label + ' ' + (i.hint ?? ''))), ...actions.filter((i) => match(i.label + ' ' + i.hint))]
    if (ql.length >= 2 && rows) {
      rows.filter((r) => [r.id, r.label_name, r.cluster_name, r.site].some((v) => v?.toLowerCase().includes(ql))).slice(0, 8)
        .forEach((r) => out.push({ id: r.id, group: 'Observations', label: r.label_name ?? r.cluster_name ?? 'Unassigned', hint: `${r.id} · ${r.site ?? '—'}`, icon: <FileSearch className="h-4 w-4" />, right: <BucketBadge bucket={r.bucket} />, run: go(`/obs/${r.id}`) }))
    }
    return out
  }, [q, rows, nav, navigate, onClose])

  useEffect(() => { setSel(0) }, [q])
  if (!open) return null
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); setSel((s) => Math.min(items.length - 1, s + 1)) }
    if (e.key === 'ArrowUp') { e.preventDefault(); setSel((s) => Math.max(0, s - 1)) }
    if (e.key === 'Enter') items[sel]?.run()
    if (e.key === 'Escape') onClose()
  }
  let lastGroup = ''
  return (
    <div className="no-print fixed inset-0 z-50 flex items-start justify-center bg-forest-950/40 px-4 pt-[12vh] backdrop-blur-sm animate-fade" onClick={onClose}>
      <div className="w-full max-w-xl overflow-hidden rounded-2xl border border-line bg-white shadow-2xl animate-rise" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search className="h-4 w-4 text-slate-400" />
          <input ref={input} value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={onKey} placeholder="Search pages, actions, species, sites, observation ids…"
            className="h-12 flex-1 bg-transparent text-sm outline-none placeholder:text-slate-400" />
          <span className="kbd">Esc</span>
        </div>
        <ul className="max-h-[55vh] overflow-y-auto p-2">
          {items.length === 0 && <li className="px-3 py-8 text-center text-sm text-slate-500">No matches</li>}
          {items.map((it, i) => {
            const head = it.group !== lastGroup ? (lastGroup = it.group) : null
            return (
              <li key={it.id}>
                {head && <div className="px-3 pb-1 pt-2 text-[10px] font-semibold uppercase tracking-wider text-slate-400">{head}</div>}
                <button onMouseEnter={() => setSel(i)} onClick={it.run}
                  className={cx('flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm', i === sel ? 'bg-forest-50 text-forest-800' : 'text-slate-700')}>
                  <span className="text-slate-400">{it.icon ?? <ArrowRight className="h-4 w-4" />}</span>
                  <span className="min-w-0 flex-1"><span className="font-medium">{it.label}</span>{it.hint && <span className="ml-2 truncate text-xs text-slate-400">{it.hint}</span>}</span>
                  {it.right}
                  {i === sel && <CornerDownLeft className="h-3.5 w-3.5 text-slate-400" />}
                </button>
              </li>
            )
          })}
        </ul>
      </div>
    </div>
  )
}
