/** WildWatch emblem: a watching eye (lens arcs) whose pupil is a forest leaf. */
const LID_TOP = 'M7.5 24.5C12.5 16.2 18 12.5 24 12.5S35.5 16.2 40.5 24.5'
const LID_LOW = 'M11.5 28.6C15.2 32.6 19.4 34.6 24 34.6S32.8 32.6 36.5 28.6'
const LEAF = 'M24 15.2C29.6 19.4 30.4 27.6 24 33.4C17.6 27.6 18.4 19.4 24 15.2Z'
const VEINS = 'M24 18.6V30.8M24 23.6L26.6 21.4M24 27.2L21.4 25'

export function LogoMark({ size = 40, className, mono = false }: { size?: number; className?: string; mono?: boolean }) {
  const ink = mono ? 'currentColor' : '#FFFFFF'
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" fill="none" className={className} aria-label="WildWatch">
      {!mono && <rect width="48" height="48" rx="11" fill="#064E3B" />}
      {!mono && <rect x=".5" y=".5" width="47" height="47" rx="10.5" stroke="#FFFFFF" strokeOpacity=".08" />}
      <path d={LID_TOP} stroke={ink} strokeWidth="2" strokeLinecap="round" />
      <path d={LID_LOW} stroke={ink} strokeOpacity=".45" strokeWidth="1.7" strokeLinecap="round" />
      <path d={LEAF} fill={mono ? 'currentColor' : '#34D399'} />
      <path d={VEINS} stroke={mono ? '#FFFFFF' : '#064E3B'} strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  )
}

export function Wordmark({ dark = true, sub = 'Wildlife intelligence' }: { dark?: boolean; sub?: string }) {
  return (
    <div className="flex items-center gap-3">
      <LogoMark size={38} className="shrink-0" />
      <div>
        <div className={dark ? 'text-[17px] font-semibold tracking-tight text-white' : 'text-[17px] font-semibold tracking-tight text-ink'}>Wild<span className={dark ? 'text-mint' : 'text-forest-600'}>Watch</span></div>
        <div className={dark ? 'text-[10px] font-semibold uppercase tracking-[0.2em] text-white/50' : 'text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-500'}>{sub}</div>
      </div>
    </div>
  )
}
