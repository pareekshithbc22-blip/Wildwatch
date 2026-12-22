import { useEffect, useMemo, useRef, useState, type DragEvent, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, AudioLines, ExternalLink, FileSpreadsheet, FileText, Files, Film, ImageIcon, Layers, MapPinned, ScanSearch, Upload, X } from 'lucide-react'
import { api, type Observation } from '../lib/api'
import { refreshObservations } from '../lib/data'
import { BUCKET_META } from '../lib/format'
import { useToast } from '../lib/toast'
import { ObservationView } from '../components/ObservationView'
import { Drawer } from '../components/Drawer'
import { Button, ErrorNote, PageHeader, cx } from '../components/ui'
import Ingest from './Ingest'

type Mode = 'image' | 'audio' | 'video' | 'paired' | 'all'

const MODES: { id: Mode; label: string; hint: string; icon: typeof ImageIcon }[] = [
  { id: 'image', label: 'Image', hint: 'JPG · PNG', icon: ImageIcon },
  { id: 'audio', label: 'Audio', hint: 'WAV · MP3', icon: AudioLines },
  { id: 'video', label: 'Video', hint: 'MP4', icon: Film },
  { id: 'paired', label: 'Image + Audio', hint: 'Paired evidence', icon: Layers },
  { id: 'all', label: 'All together', hint: 'Image, audio, video', icon: Files },
]

/** UI label -> habitat value used by the species knowledge base. */
const HABITATS = [
  { l: 'Shola Forest', v: 'Shola forest' },
  { l: 'Tropical Evergreen', v: 'Evergreen forest' },
  { l: 'Moist Deciduous', v: 'Moist deciduous forest' },
  { l: 'Dry Deciduous', v: 'Dry deciduous forest' },
  { l: 'Montane Grassland', v: 'Montane grassland' },
  { l: 'Wetland / Mangrove', v: 'Wetland / reservoir' },
  { l: 'Scrub / Arid', v: 'Scrub / arid' },
  { l: 'Plantation / Forest Edge', v: 'Tea / plantation' },
]
const SENSORS = ['Camera Trap (Day)', 'Camera Trap (Night/IR)', 'Bioacoustic Recorder', 'Drone / Aerial', 'Mobile / Field']
/** Sources that can produce a sound-only file. The first one is the default for audio uploads. */
const AUDIO_SENSORS = ['Bioacoustic Recorder', 'Drone / Aerial', 'Mobile / Field']
const WEATHER = ['Clear', 'Rain', 'Heavy Wind', 'Fog / Mist']
const TOD = [{ id: 'dawn', l: 'Dawn' }, { id: 'day', l: 'Day' }, { id: 'dusk', l: 'Dusk' }, { id: 'night', l: 'Night' }]
const has = { image: (m: Mode) => m === 'image' || m === 'paired' || m === 'all', audio: (m: Mode) => m === 'audio' || m === 'paired' || m === 'all', video: (m: Mode) => m === 'video' || m === 'all' }

const isImage = (f: File) => f.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp)$/i.test(f.name)
const isAudio = (f: File) => f.type.startsWith('audio/') || /\.(wav|mp3|flac|ogg|m4a)$/i.test(f.name)
const isVideo = (f: File) => f.type.startsWith('video/') || /\.(mp4|mov|m4v|webm|avi)$/i.test(f.name)

export default function Identify() {
  const toast = useToast()
  const [mode, setMode] = useState<Mode>('image')
  const [image, setImage] = useState<File | null>(null)
  const [audio, setAudio] = useState<File | null>(null)
  const [video, setVideo] = useState<File | null>(null)
  const [md, setMd] = useState({ lat: '', lon: '', elevation: '', habitat: '', time_of_day: 'dawn', sensor: 'Camera Trap (Day)', weather: 'Clear' })
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [result, setResult] = useState<Observation | null>(null)
  const [threshold, setThreshold] = useState(0.7)
  const [batch, setBatch] = useState(false)
  const [drag, setDrag] = useState(false)
  const [tried, setTried] = useState(false)
  const pick = useRef<HTMLInputElement>(null)
  const resultRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    api.system().then((s) => setThreshold(s.settings.known_threshold)).catch(() => undefined)
  }, [])

  const accept = [has.image(mode) && 'image/*', has.audio(mode) && 'audio/*,.wav,.mp3,.flac,.ogg', has.video(mode) && 'video/*,.mp4,.mov'].filter(Boolean).join(',')
  const media = [has.image(mode) && image, has.audio(mode) && audio, has.video(mode) && video].filter(Boolean) as File[]
  const sensors = mode === 'audio' || (media.length > 0 && media.every(isAudio)) ? AUDIO_SENSORS : SENSORS
  const sensor = sensors.includes(md.sensor) ? md.sensor : sensors[0]
  const latOk = md.lat.trim() !== '' && !Number.isNaN(+md.lat) && Math.abs(+md.lat) <= 90
  const lonOk = md.lon.trim() !== '' && !Number.isNaN(+md.lon) && Math.abs(+md.lon) <= 180
  const elevOk = md.elevation.trim() !== '' && !Number.isNaN(+md.elevation)
  const missing = [media.length === 0 && 'a media file', !latOk && 'latitude', !lonOk && 'longitude', !elevOk && 'elevation', !md.habitat && 'habitat'].filter(Boolean) as string[]
  const ready = missing.length === 0

  const take = (files: File[]) => {
    const img = files.find(isImage), aud = files.find(isAudio), vid = files.find(isVideo)
    if (img) setImage(img)
    if (aud) setAudio(aud)
    if (vid) setVideo(vid)
    const kinds = [img || (has.image(mode) && image), aud || (has.audio(mode) && audio), vid || (has.video(mode) && video)].filter(Boolean).length
    if (kinds >= 3 || (vid && (img || aud))) setMode('all')
    else if (img && aud) setMode('paired')
    else if (vid && !has.video(mode)) setMode('video')
    else if (img && !has.image(mode)) setMode(aud || audio ? 'paired' : 'image')
    else if (aud && !has.audio(mode)) setMode(img || image ? 'paired' : 'audio')
  }
  const onDrop = (e: DragEvent) => { e.preventDefault(); setDrag(false); take(Array.from(e.dataTransfer.files)) }
  const set = (k: keyof typeof md) => (e: { target: { value: string } }) => setMd({ ...md, [k]: e.target.value })

  const show = (o: Observation) => {
    setResult(o)
    refreshObservations().catch(() => undefined)
    toast(<>Routed to <b>{BUCKET_META[o.bucket].label}</b>{o.species ? ` · ${o.species.common}` : ''}</>)
    setTimeout(() => resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60)
  }

  const run = async () => {
    setTried(true)
    if (!ready) return
    const f = new FormData()
    if (has.image(mode) && image) f.append('image', image)
    if (has.audio(mode) && audio) f.append('audio', audio)
    if (has.video(mode) && video) f.append('video', video)
    Object.entries({ ...md, sensor }).forEach(([k, v]) => v !== '' && f.append(k, v))
    setBusy('upload'); setErr(null)
    try { show(await api.analyze(f)) } catch (e) { setErr((e as Error).message) } finally { setBusy(null) }
  }

  const rows = useMemo(() => [
    has.image(mode) && { f: image, set: setImage, icon: <ImageIcon className="h-4 w-4" />, label: 'Image' },
    has.audio(mode) && { f: audio, set: setAudio, icon: <AudioLines className="h-4 w-4" />, label: 'Audio' },
    has.video(mode) && { f: video, set: setVideo, icon: <Film className="h-4 w-4" />, label: 'Video' },
  ].filter(Boolean) as { f: File | null; set: (f: File | null) => void; icon: ReactNode; label: string }[], [mode, image, audio, video])

  const soft = (bad: boolean) => cx('input', tried && bad && 'border-amber-300 bg-amber-50/40')
  const dropText = mode === 'all' ? 'an image, an audio file and a video' : mode === 'paired' ? 'an image and an audio file' : mode === 'video' ? 'a video' : mode === 'image' ? 'an image' : 'an audio file'
  const hasGps = result?.metadata.lat != null && result?.metadata.lon != null

  return (
    <>
      <PageHeader eyebrow="Identify" title="Identify an observation"
        description="Add your media and where it was recorded. WildWatch recognises it, checks it against every known species, and routes it to one of four outcomes."
        actions={<Button onClick={() => setBatch(true)}><FileSpreadsheet className="h-4 w-4" />Batch CSV / folder import</Button>} />

      <section className="card-shadow mx-auto max-w-4xl rounded-2xl border border-line bg-white">
        <div className="p-6 sm:p-8">
          <h2 className="text-[15px] font-semibold">Media</h2>
          <p className="mt-0.5 text-sm text-slate-500">Choose what you have, then drop it in.</p>
          <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-5">
            {MODES.map(({ id, label, hint, icon: I }) => (
              <button key={id} onClick={() => setMode(id)}
                className={cx('flex items-center gap-2.5 rounded-xl border px-3 py-2.5 text-left transition-colors',
                  mode === id ? 'border-forest-600 bg-forest-50 ring-1 ring-forest-600' : 'border-line bg-white hover:border-forest-200')}>
                <I className={cx('h-[18px] w-[18px] shrink-0', mode === id ? 'text-forest-700' : 'text-slate-400')} />
                <span className="min-w-0"><span className="block truncate text-sm font-medium">{label}</span><span className="block truncate text-[11px] text-slate-500">{hint}</span></span>
              </button>
            ))}
          </div>

          <div onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={onDrop}
            onClick={() => pick.current?.click()} role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && pick.current?.click()}
            className={cx('mt-4 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-9 text-center transition-colors',
              drag ? 'border-forest-500 bg-forest-50' : tried && media.length === 0 ? 'border-amber-300 bg-amber-50/40' : 'border-slate-300 bg-[#F8FAFC] hover:border-forest-300 hover:bg-forest-50/40')}>
            <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-white text-forest-700 shadow-sm ring-1 ring-line"><Upload className="h-5 w-5" /></span>
            <p className="mt-3 text-[15px] font-medium">Drag and drop {dropText} here</p>
            <p className="mt-1 text-sm text-slate-500">or click to browse · up to 200 MB{has.video(mode) ? ' · video key frames and audio are extracted automatically' : ''}</p>
            <input ref={pick} type="file" multiple={mode === 'paired' || mode === 'all'} accept={accept} className="hidden" onChange={(e) => { take(Array.from(e.target.files ?? [])); e.target.value = '' }} />
          </div>

          <div className={cx('mt-3 grid gap-2', rows.length === 2 && 'sm:grid-cols-2', rows.length === 3 && 'sm:grid-cols-3')}>
            {rows.map(({ f, set: setF, icon, label }) => (
              <div key={label} className="flex items-center gap-3 rounded-xl border border-line px-3 py-2">
                <span className="text-slate-400">{icon}</span>
                <div className="min-w-0 flex-1">
                  <div className="text-[11px] uppercase tracking-wide text-slate-400">{label}</div>
                  <div className="truncate text-sm">{f ? f.name : <span className="text-slate-400">Not added</span>}</div>
                </div>
                {f && <button onClick={() => setF(null)} className="rounded p-1 text-slate-400 hover:bg-slate-100" aria-label={`Remove ${label}`}><X className="h-3.5 w-3.5" /></button>}
              </div>
            ))}
          </div>
        </div>

        <div className="border-t border-line p-6 sm:p-8">
          <h2 className="text-[15px] font-semibold">Where and how it was recorded</h2>
          <p className="mt-0.5 text-sm text-slate-500">Used for the ecological plausibility check and to plot the observation on the Discovery Map.</p>
          <div className="mt-4 grid gap-x-5 gap-y-4 sm:grid-cols-2">
            <Field label="Latitude"><input className={soft(!latOk) + ' font-mono'} value={md.lat} onChange={set('lat')} inputMode="decimal" placeholder="e.g. 11.4102" /></Field>
            <Field label="Longitude"><input className={soft(!lonOk) + ' font-mono'} value={md.lon} onChange={set('lon')} inputMode="decimal" placeholder="e.g. 76.6950" /></Field>
            <Field label="Elevation above sea level (m)"><input className={soft(!elevOk) + ' font-mono'} value={md.elevation} onChange={set('elevation')} inputMode="numeric" placeholder="e.g. 2240" /></Field>
            <Field label="Habitat / geographical feature">
              <select className={soft(!md.habitat)} value={md.habitat} onChange={set('habitat')}>
                <option value="">Select habitat</option>
                {HABITATS.map((h) => <option key={h.v} value={h.v}>{h.l}</option>)}
              </select>
            </Field>
            <Field label="Sensor / capture source">
              <select className="input" value={sensor} onChange={set('sensor')}>{sensors.map((x) => <option key={x}>{x}</option>)}</select>
            </Field>
            <Field label="Weather condition">
              <select className="input" value={md.weather} onChange={set('weather')}>{WEATHER.map((x) => <option key={x}>{x}</option>)}</select>
            </Field>
            <div className="sm:col-span-2">
              <Field label="Time of day">
                <div className="grid grid-cols-4 gap-1 rounded-xl bg-slate-100 p-1">
                  {TOD.map((t) => (
                    <button key={t.id} onClick={() => setMd({ ...md, time_of_day: t.id })}
                      className={cx('rounded-lg py-1.5 text-sm font-medium transition-colors', md.time_of_day === t.id ? 'bg-white text-ink shadow-sm' : 'text-slate-500 hover:text-ink')}>{t.l}</button>
                  ))}
                </div>
              </Field>
            </div>
          </div>
        </div>

        <div className="flex flex-col-reverse items-stretch gap-3 rounded-b-2xl border-t border-line bg-[#F8FAFC] px-6 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-8">
          <p className="text-sm text-slate-500">{ready ? 'Ready to identify.' : `To identify, add ${missing.length > 1 ? missing.slice(0, -1).join(', ') + ' and ' + missing[missing.length - 1] : missing[0]}.`}</p>
          <Button variant="primary" className={cx('h-11 min-w-44 text-[15px]', !ready && 'opacity-60')} loading={busy === 'upload'} onClick={run}>
            <ScanSearch className="h-4 w-4" />{busy === 'upload' ? (has.video(mode) && video ? 'Extracting frames…' : 'Identifying…') : 'Identify'}
          </Button>
        </div>
      </section>

      <div ref={resultRef} className="mt-8 min-w-0 scroll-mt-20">
        <ErrorNote error={err} />
        {result && (
          <>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-semibold tracking-tight">Result</h2>
              <div className="flex flex-wrap gap-2">
                {hasGps && <Link to={`/discovery?focus=${result.id}`}><Button size="sm" variant="primary"><MapPinned className="h-3.5 w-3.5" />Locate on Discovery Map<ArrowRight className="h-3.5 w-3.5" /></Button></Link>}
                <Link to={`/obs/${result.id}`}><Button size="sm"><ExternalLink className="h-3.5 w-3.5" />Open full page</Button></Link>
                <Link to={`/report/${result.id}`} target="_blank"><Button size="sm"><FileText className="h-3.5 w-3.5" />Field report</Button></Link>
              </div>
            </div>
            {result.spectrogram_archive?.ok === false && <p className="mb-4 text-sm text-amber-700">This result was saved, but its entry in the Spectrogram tab could not be written.</p>}
            <ObservationView obs={result} onChange={(o) => { setResult(o); refreshObservations().catch(() => undefined) }} threshold={threshold} />
          </>
        )}
      </div>

      <Drawer open={batch} onClose={() => setBatch(false)} width="max-w-6xl" title="Batch import" subtitle="Metadata CSV + media files · cleaned, then identified row by row">
        <Ingest embedded />
      </Drawer>
    </>
  )
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return <div><span className="mb-1 block text-xs font-medium text-slate-500">{label}</span>{children}</div>
}
