import { useCallback, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { LogoMark } from './Logo'
import './WildlifeMontage.css'

/** Local photographs only, so the transition works offline. */
const SHOTS = [
  { src: '/landing/leopard.jpg', alt: 'Indian leopard' },
  { src: '/species/asian_elephant.jpg', alt: 'Asian elephant' },
  { src: '/landing/tahr.jpg', alt: 'Nilgiri tahr' },
  { src: '/species/bengal_tiger.jpg', alt: 'Bengal tiger' },
  { src: '/landing/laughingthrush.jpg', alt: 'Laughingthrush' },
  { src: '/species/nilgiri_langur.jpg', alt: 'Nilgiri langur' },
]
const DURATION = 2200

/** Full-screen staggered photo montage shown for ~2.2 s before entering the workspace. */
export function WildlifeMontage({ to }: { to: string }) {
  const nav = useNavigate()
  const done = useRef(false)
  const go = useCallback(() => {
    if (done.current) return
    done.current = true
    nav(to)
  }, [nav, to])

  useEffect(() => {
    const t = setTimeout(go, DURATION)
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') go() }
    window.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { clearTimeout(t); window.removeEventListener('keydown', onKey); document.body.style.overflow = prev }
  }, [go])

  return (
    <div role="dialog" aria-label="Entering WildWatch" onClick={go}
      className="ww-montage fixed inset-0 z-[100] flex cursor-pointer flex-col items-center justify-center overflow-hidden bg-[#062016] px-6 text-white">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,rgba(52,211,153,.10),transparent_65%)]" />
      <button onClick={(e) => { e.stopPropagation(); go() }}
        className="absolute right-5 top-5 rounded-full border border-white/20 px-3.5 py-1.5 text-xs font-medium text-white/70 backdrop-blur-sm transition-colors hover:border-white/40 hover:text-white">
        Skip →
      </button>

      <div className="ww-strip relative flex w-full max-w-6xl items-center justify-center gap-3 sm:gap-4">
        {SHOTS.map((s, i) => (
          <figure key={s.src} className="ww-shot relative aspect-[3/4] w-[15%] min-w-0 overflow-hidden rounded-2xl ring-1 ring-white/10"
            style={{ animationDelay: `${i * 130}ms`, marginTop: i % 2 ? '7vh' : '-7vh' }}>
            <img src={s.src} alt={s.alt} className="ww-shot-img h-full w-full object-cover" style={{ animationDelay: `${i * 130}ms` }} />
            <div className="absolute inset-0 bg-gradient-to-t from-[#062016]/55 via-transparent to-transparent" />
            <figcaption className="absolute bottom-2 left-2.5 right-2 truncate text-[10px] font-medium uppercase tracking-[0.14em] text-white/75 sm:text-[11px]">{s.alt}</figcaption>
          </figure>
        ))}
      </div>

      <div className="ww-line relative mt-12 flex max-w-2xl flex-col items-center text-center">
        <LogoMark size={34} />
        <p className="mt-5 text-lg font-medium leading-snug tracking-[-0.01em] text-white/90 sm:text-2xl">
          Every call heard. Every sighting verified.
          <span className="mt-1 block text-white/55">Protecting what the forest cannot explain alone.</span>
        </p>
      </div>

      <div className="absolute inset-x-0 bottom-0 h-[2px] bg-white/5"><div className="ww-progress h-full bg-mint" /></div>
    </div>
  )
}
