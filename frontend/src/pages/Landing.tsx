import { useEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, AudioLines, Camera, Film, Leaf, ScanSearch, Sparkles } from 'lucide-react'
import { LogoMark } from '../components/Logo'
import { WildlifeMontage } from '../components/WildlifeMontage'

/** Fade-and-rise once the element scrolls into view. */
function Reveal({ children, delay = 0, className = '' }: { children: ReactNode; delay?: number; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const [shown, setShown] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { setShown(true); io.disconnect() } }, { threshold: 0.15 })
    io.observe(el)
    return () => io.disconnect()
  }, [])
  return (
    <div ref={ref} className={className}
      style={{ opacity: shown ? 1 : 0, transform: shown ? 'none' : 'translateY(18px)', transition: `opacity .8s ease ${delay}ms, transform .8s cubic-bezier(.2,.7,.2,1) ${delay}ms` }}>
      {children}
    </div>
  )
}

const FEATURES = [
  {
    img: '/landing/leopard.jpg', icon: ScanSearch, n: '01', title: 'Multimodal Identification',
    body: 'Drop in a camera-trap image, a field recording, a video clip, or an image and audio pair. Edge Impulse models score each modality, then a fusion step weighs them by signal quality.',
    tags: [{ i: Camera, t: 'Image' }, { i: AudioLines, t: 'Audio' }, { i: Film, t: 'Video' }],
  },
  {
    img: '/landing/laughingthrush.jpg', icon: Sparkles, n: '02', title: 'Open-Set Unknown Species Discovery',
    body: 'Every embedding is compared with ChromaDB class prototypes. Signals far from all known species are never forced into a label: they are held as Unknown and grouped into HDBSCAN clusters.',
    tags: [{ i: Sparkles, t: 'Nearest-class mean' }, { i: Sparkles, t: 'HDBSCAN' }],
  },
  {
    img: '/landing/tahr.jpg', icon: Leaf, n: '03', title: 'Local Ecological Plausibility & XAI',
    body: 'Each detection is checked against elevation, habitat, activity time and IUCN status on this machine. Saliency overlays and Mel-spectrograms show exactly what the model looked at and listened to.',
    tags: [{ i: Leaf, t: 'Range & habitat' }, { i: Leaf, t: 'Grad-CAM · Mel' }],
  },
]

export default function Landing() {
  const [montage, setMontage] = useState(false)
  const start = (e: MouseEvent) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return
    e.preventDefault()
    setMontage(true)
  }
  return (
    <div className="min-h-screen bg-[#F8FAFC] text-ink">
      {montage && <WildlifeMontage to="/identify" />}
      {/* ------------------------------------------------------------ hero */}
      <section className="relative isolate flex min-h-[100svh] flex-col overflow-hidden bg-[#062016] text-white">
        <img src="/landing/hero.jpg" alt="Misty grassland ridges of Mukurthi National Park, Nilgiris"
          className="absolute inset-0 -z-20 h-full w-full object-cover" style={{ animation: 'kenburns 32s ease-in-out infinite alternate' }} />
        <div className="absolute inset-0 -z-10 bg-gradient-to-r from-[#062016]/90 via-[#062016]/65 to-transparent" />
        <div className="absolute inset-x-0 bottom-0 -z-10 h-56 bg-gradient-to-t from-[#062016]/85 to-transparent" />

        <header className="rise-1 mx-auto flex w-full max-w-7xl items-center justify-between px-6 py-6 lg:px-10">
          <Link to="/" className="flex items-center gap-3">
            <LogoMark size={36} />
            <div className="leading-tight">
              <div className="text-[17px] font-semibold tracking-tight">Wild<span className="text-mint">Watch</span></div>
              <div className="text-[10px] font-semibold uppercase tracking-[0.22em] text-white/55">Wildlife intelligence</div>
            </div>
          </Link>
        </header>

        <div className="mx-auto grid w-full max-w-7xl flex-1 items-center gap-12 px-6 pb-16 pt-6 lg:grid-cols-[1.25fr_1fr] lg:px-10">
          <div className="max-w-2xl">
            <div className="rise-2 inline-flex items-center gap-2 rounded-full border border-white/20 bg-white/5 px-3 py-1 text-xs font-medium text-white/85 backdrop-blur-sm">
              <span className="h-1.5 w-1.5 rounded-full bg-mint" />Nilgiri Biosphere Reserve · Western Ghats
            </div>
            <h1 className="rise-3 mt-6 text-[40px] font-semibold leading-[1.05] tracking-[-0.025em] sm:text-[60px]">
              Know what the forest<br />sees and hears.
              <span className="mt-2 block text-white/60">And when it is something new.</span>
            </h1>
            <p className="rise-4 mt-6 max-w-xl text-[17px] leading-relaxed text-white/75">
              WildWatch identifies wildlife from camera-trap images, field recordings and video, flags species it has never seen instead of guessing, and checks every detection against the ecology of the Shola landscape.
            </p>
            <div className="rise-5 mt-9 flex flex-wrap items-center gap-3">
              <Link to="/identify" onClick={start} className="group inline-flex items-center gap-2 rounded-xl bg-white px-6 py-3.5 text-[15px] font-semibold text-[#062016] shadow-[0_10px_30px_-10px_rgba(0,0,0,.5)] transition-transform hover:-translate-y-0.5">
                Start Identifying<ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
              </Link>
            </div>
          </div>

          {/* example result card */}
          <div className="rise-5 hidden justify-end lg:flex">
            <div className="w-[340px] overflow-hidden rounded-2xl border border-white/15 bg-[#062016]/55 shadow-[0_40px_80px_-30px_rgba(0,0,0,.7)] backdrop-blur-md" style={{ animation: 'floaty 7s ease-in-out infinite' }}>
              <div className="relative">
                <img src="/landing/tahr.jpg" alt="Nilgiri tahr" className="h-48 w-full object-cover" />
                <div className="absolute left-[11%] top-[14%] h-[72%] w-[60%] rounded-md border-2 border-mint/90 shadow-[0_0_0_9999px_rgba(6,32,22,.15)]" />
                <span className="absolute left-[11%] top-[calc(14%-22px)] rounded bg-mint px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#062016]">tahr 0.94</span>
              </div>
              <div className="space-y-3 p-4">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-[15px] font-semibold">Nilgiri Tahr</div>
                    <div className="text-xs italic text-white/55">Nilgiritragus hylocrius</div>
                  </div>
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-400/15 px-2.5 py-1 text-xs font-medium text-emerald-300 ring-1 ring-inset ring-emerald-300/30"><span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />Known Species</span>
                </div>
                <div className="grid grid-cols-3 gap-2 text-center">
                  {[['Confidence', '0.94'], ['Prototype sim.', '0.88'], ['Plausibility', '0.97']].map(([k, v]) => (
                    <div key={k} className="rounded-lg bg-white/5 py-2"><div className="font-mono text-sm font-semibold">{v}</div><div className="mt-0.5 text-[10px] uppercase tracking-wide text-white/45">{k}</div></div>
                  ))}
                </div>
                <div className="flex items-center gap-2 text-[11px] text-white/55"><span className="rounded bg-orange-400/15 px-1.5 py-0.5 font-mono text-orange-300">EN</span>Montane grassland · 2,140 m · dawn</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* -------------------------------------------------------- features */}
      <section className="mx-auto max-w-7xl px-6 py-24 lg:px-10">
        <Reveal>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-forest-600">How it works</p>
          <h2 className="mt-3 max-w-2xl text-3xl font-semibold tracking-tight sm:text-4xl">One pipeline from raw field media to a decision an ecologist can trust.</h2>
        </Reveal>
        <div className="mt-12 grid gap-6 md:grid-cols-3">
          {FEATURES.map((f, i) => (
            <Reveal key={f.n} delay={i * 140}>
              <article className="group h-full overflow-hidden rounded-2xl border border-line bg-white card-shadow transition-shadow hover:shadow-[0_20px_40px_-20px_rgba(6,32,22,.25)]">
                <div className="relative h-44 overflow-hidden">
                  <img src={f.img} alt="" className="h-full w-full object-cover transition-transform duration-700 group-hover:scale-105" />
                  <div className="absolute inset-0 bg-gradient-to-t from-[#062016]/70 to-transparent" />
                  <span className="absolute bottom-3 left-4 font-mono text-xs font-semibold text-white/80">{f.n}</span>
                </div>
                <div className="p-6">
                  <h3 className="flex items-center gap-2 text-lg font-semibold tracking-tight"><f.icon className="h-[18px] w-[18px] text-forest-600" />{f.title}</h3>
                  <p className="mt-2.5 text-sm leading-relaxed text-slate-600">{f.body}</p>
                  <div className="mt-4 flex flex-wrap gap-1.5">
                    {f.tags.map(({ i: I, t }) => <span key={t} className="inline-flex items-center gap-1 rounded-md border border-line bg-[#F8FAFC] px-2 py-1 text-[11px] font-medium text-slate-600"><I className="h-3 w-3" />{t}</span>)}
                  </div>
                </div>
              </article>
            </Reveal>
          ))}
        </div>

      </section>

      <footer className="border-t border-line">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-6 py-6 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between lg:px-10">
          <span>WildWatch · Ooty Hacks 2026 · Mission 02, Beyond the Canopy</span>
          <span>Photographs: Wikimedia Commons contributors (Mukurthi National Park, Nilgiri tahr, Indian leopard, Nilgiri laughingthrush)</span>
        </div>
      </footer>
    </div>
  )
}
