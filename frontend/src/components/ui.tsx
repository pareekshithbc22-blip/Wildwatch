import type { ReactNode, ButtonHTMLAttributes } from 'react'
import { Loader2 } from 'lucide-react'
import type { Bucket } from '../lib/api'
import { BUCKET_META, IUCN_STYLE } from '../lib/format'

export function cx(...c: (string | false | null | undefined)[]) { return c.filter(Boolean).join(' ') }

export function Card({ children, className, title, action, subtitle }: { children: ReactNode; className?: string; title?: ReactNode; subtitle?: ReactNode; action?: ReactNode }) {
  return (
    <section className={cx('card-shadow rounded-2xl border border-line bg-white', className)}>
      {(title || action) && (
        <header className="flex items-start justify-between gap-4 border-b border-line px-5 py-4">
          <div>
            <h3 className="text-sm font-semibold tracking-tight text-ink">{title}</h3>
            {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className="p-5">{children}</div>
    </section>
  )
}

export function PageHeader({ title, description, actions, eyebrow }: { title: string; description?: ReactNode; actions?: ReactNode; eyebrow?: ReactNode }) {
  return (
    <div className="mb-7 flex flex-wrap items-end justify-between gap-4 animate-rise">
      <div>
        {eyebrow && <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-forest-500">{eyebrow}</div>}
        <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-[28px]">{title}</h1>
        {description && <p className="mt-1.5 max-w-3xl text-sm leading-relaxed text-slate-500">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function Stat({ label, value, sub, icon, tone = 'forest' }: { label: ReactNode; value: ReactNode; sub?: ReactNode; icon?: ReactNode; tone?: 'forest' | 'indigo' | 'amber' | 'slate' | 'red' }) {
  const t = { forest: 'bg-forest-50 text-forest-600', indigo: 'bg-indigo-50 text-indigo-600', amber: 'bg-amber-50 text-amber-700', slate: 'bg-slate-100 text-slate-600', red: 'bg-red-50 text-red-600' }[tone]
  return (
    <div className="card-shadow rounded-2xl border border-line bg-white p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-500">{label}</span>
        {icon && <span className={cx('flex h-7 w-7 items-center justify-center rounded-lg', t)}>{icon}</span>}
      </div>
      <div className="mt-2 font-mono text-2xl font-semibold tabular tracking-tight text-ink">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-500">{sub}</div>}
    </div>
  )
}

export function BucketBadge({ bucket, size = 'sm' }: { bucket: Bucket; size?: 'sm' | 'lg' }) {
  const m = BUCKET_META[bucket]
  return (
    <span className={cx('inline-flex items-center gap-1.5 rounded-full font-medium ring-1 ring-inset whitespace-nowrap', m.pill,
      size === 'lg' ? 'px-3 py-1 text-sm' : 'px-2 py-0.5 text-xs')}>
      <span className={cx('rounded-full', m.dot, size === 'lg' ? 'h-2 w-2' : 'h-1.5 w-1.5')} />
      {size === 'lg' ? m.label : m.short}
    </span>
  )
}

export function IucnBadge({ code }: { code: string | null | undefined }) {
  if (!code || code === 'NE') return <span className="text-xs text-slate-400">—</span>
  return <span className={cx('inline-flex rounded px-1.5 py-0.5 font-mono text-[11px] font-medium ring-1 ring-inset', IUCN_STYLE[code] ?? IUCN_STYLE.LC)}>{code}</span>
}

export function Pill({ children, tone = 'slate' }: { children: ReactNode; tone?: 'slate' | 'forest' | 'amber' | 'indigo' | 'red' }) {
  const tones = {
    slate: 'bg-slate-100 text-slate-600', forest: 'bg-forest-50 text-forest-700', amber: 'bg-amber-50 text-amber-800',
    indigo: 'bg-indigo-50 text-indigo-700', red: 'bg-red-50 text-red-700',
  }
  return <span className={cx('inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-medium', tones[tone])}>{children}</span>
}

type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: 'primary' | 'secondary' | 'ghost' | 'danger'; loading?: boolean; size?: 'sm' | 'md' }
export function Button({ variant = 'secondary', loading, size = 'md', className, children, disabled, ...rest }: BtnProps) {
  const v = {
    primary: 'bg-forest-700 text-white hover:bg-forest-800 border-forest-700',
    secondary: 'bg-white text-ink hover:bg-slate-50 border-line',
    ghost: 'bg-transparent text-slate-600 hover:bg-slate-100 border-transparent',
    danger: 'bg-white text-red-700 hover:bg-red-50 border-red-200',
  }[variant]
  return (
    <button {...rest} disabled={disabled || loading}
      className={cx('inline-flex items-center justify-center gap-1.5 rounded-lg border font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50',
        size === 'sm' ? 'h-8 px-2.5 text-xs' : 'h-9 px-3.5 text-sm', v, className)}>
      {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
      {children}
    </button>
  )
}

export function Meter({ value, color = '#2D6A4F', threshold, label, right }: { value: number; color?: string; threshold?: number; label?: ReactNode; right?: ReactNode }) {
  return (
    <div>
      {(label || right) && (
        <div className="mb-1 flex items-baseline justify-between text-xs">
          <span className="text-slate-600">{label}</span>
          <span className="font-mono tabular text-ink">{right}</span>
        </div>
      )}
      <div className="relative h-1.5 rounded-full bg-slate-100">
        <div className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: color }} />
        {threshold != null && <div className="absolute -top-1 h-3.5 w-px bg-ink/60" style={{ left: `${threshold * 100}%` }} title={`threshold ${threshold}`} />}
      </div>
    </div>
  )
}

export function KV({ k, v, mono }: { k: ReactNode; v: ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5 text-sm">
      <dt className="text-slate-500">{k}</dt>
      <dd className={cx('text-right text-ink', mono && 'font-mono tabular text-[13px]')}>{v}</dd>
    </div>
  )
}

export function Spinner({ label }: { label?: string }) {
  return <div className="flex items-center gap-2 text-sm text-slate-500"><Loader2 className="h-4 w-4 animate-spin" />{label}</div>
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-forest-200 bg-white/70 px-6 py-14 text-center">
      {icon && <div className="mb-3 text-slate-300">{icon}</div>}
      <p className="text-sm font-medium text-ink">{title}</p>
      {children && <div className="mt-1 max-w-md text-sm text-slate-500">{children}</div>}
    </div>
  )
}

export function ErrorNote({ error }: { error: string | null }) {
  if (!error) return null
  return <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">{error}</div>
}

export function Segmented<T extends string>({ value, options, onChange }: { value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void }) {
  return (
    <div className="inline-flex rounded-lg border border-line bg-white p-0.5">
      {options.map((o) => (
        <button key={o.value} onClick={() => onChange(o.value)}
          className={cx('rounded-md px-2.5 py-1 text-xs font-medium transition-colors', value === o.value ? 'bg-forest-50 text-forest-700' : 'text-slate-500 hover:text-ink')}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode }) {
  return (
    <label className="inline-flex cursor-pointer select-none items-center gap-2 text-xs text-slate-600">
      <button type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)}
        className={cx('relative h-4 w-7 rounded-full transition-colors', checked ? 'bg-forest-600' : 'bg-slate-300')}>
        <span className={cx('absolute top-0.5 h-3 w-3 rounded-full bg-white transition-all', checked ? 'left-3.5' : 'left-0.5')} />
      </button>
      {label}
    </label>
  )
}
