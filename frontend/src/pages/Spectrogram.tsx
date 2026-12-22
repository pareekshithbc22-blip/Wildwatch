import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { AudioLines, AudioWaveform, ExternalLink, ImageIcon, VolumeX } from 'lucide-react'
import { api, mediaUrl, type ImageProxy, type RecordedProfile, type SpectrogramArchive, type SpectrogramEntry } from '../lib/api'
import { loadError } from '../lib/data'
import { fmtDate, pct } from '../lib/format'
import { ProxyView, SoundView } from '../components/Spectrogram3D'
import { SafeWidget } from '../components/SafeWidget'
import { BucketBadge, Button, Card, Empty, ErrorNote, KV, PageHeader, Spinner, cx } from '../components/ui'

type Profile = RecordedProfile | ImageProxy | null

/** An archive: it loads once when the tab is opened. New entries come from completed identify runs only. */
export default function Spectrogram() {
  const [archive, setArchive] = useState<SpectrogramArchive | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [params, setParams] = useSearchParams()
  useEffect(() => {
    let live = true
    api.spectrogramArchive().then((a) => live && setArchive(a)).catch((e: Error) => live && setErr(loadError(e)))
    return () => { live = false }
  }, [])
  const entries = archive?.entries ?? []
  const selected = entries.find((e) => e.id === params.get('id')) ?? entries[0]

  return (
    <>
      <PageHeader eyebrow="Archive" title="Spectrogram" description="Every identified observation, with its 3D spectrogram. An entry is saved when an identify run finishes and keeps the result it had then. Photos without sound are listed too, with a clearly marked stand-in." />
      <ErrorNote error={err} />
      {!archive ? !err && <Card><Spinner label="Loading the archive…" /></Card>
        : !selected ? <Empty icon={<AudioWaveform className="h-8 w-8" />} title="No detections yet"><Link to="/identify" className="font-medium text-forest-700 hover:underline">Identify an observation</Link> and it will appear here.</Empty>
          : (
            <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_340px]">
              <Selected key={selected.id} entry={selected} />
              <Card title="Past detections" subtitle={`${archive.total} saved, newest first`} className="self-start">
                <ul className="-mx-2 max-h-[640px] space-y-1 overflow-y-auto">
                  {entries.map((e) => <li key={e.id}><Row entry={e} active={e.id === selected.id} onSelect={() => setParams({ id: e.id }, { replace: true })} /></li>)}
                </ul>
                {archive.unreadable > 0 && <p className="mt-3 text-xs text-amber-700">{archive.unreadable} saved {archive.unreadable === 1 ? 'entry' : 'entries'} could not be read.</p>}
              </Card>
            </div>
          )}
    </>
  )
}

const KIND = {
  recorded: { icon: AudioLines, text: 'Recorded sound' },
  image_proxy: { icon: ImageIcon, text: 'Photo, no sound' },
  unavailable: { icon: VolumeX, text: 'No spectrogram' },
}

function Row({ entry, active, onSelect }: { entry: SpectrogramEntry; active: boolean; onSelect: () => void }) {
  const { icon: Icon, text } = KIND[entry.kind]
  return (
    <button onClick={onSelect} aria-current={active || undefined}
      className={cx('flex w-full items-center gap-3 rounded-lg px-2 py-2 text-left transition-colors', active ? 'bg-forest-50 ring-1 ring-inset ring-forest-200' : 'hover:bg-slate-50')}>
      <Thumb entry={entry} />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-medium text-ink">{entry.name}</span>
        <span className="flex items-center gap-1 text-xs text-slate-500"><Icon className="h-3 w-3 shrink-0" />{text}</span>
        <span className="block text-xs text-slate-400">{fmtDate(entry.created_at)}</span>
      </span>
      <BucketBadge bucket={entry.bucket} />
    </button>
  )
}

function Thumb({ entry }: { entry: SpectrogramEntry }) {
  const [broken, setBroken] = useState(false)
  const Icon = KIND[entry.kind].icon
  return entry.image && !broken
    ? <img src={mediaUrl(entry.image)} alt="" onError={() => setBroken(true)} className="h-11 w-11 shrink-0 rounded-lg object-cover" />
    : <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-forest-950 text-mint"><Icon className="h-5 w-5" /></span>
}

function Selected({ entry }: { entry: SpectrogramEntry }) {
  const [profile, setProfile] = useState<Profile>(null)
  const [note, setNote] = useState<string | null>(entry.note)
  const [ready, setReady] = useState(entry.kind === 'unavailable')
  useEffect(() => {
    if (entry.kind === 'unavailable') return
    let live = true
    api.spectrogramEntry(entry.id).then((e) => { if (live) { setProfile(e.profile); setNote(e.note); setReady(true) } })
      .catch((e: Error) => { if (live) { setNote(e.message); setReady(true) } })
    return () => { live = false }
  }, [entry])
  const failed = <p className="text-sm text-slate-500">This spectrogram could not be drawn.</p>
  const where = [entry.site, entry.region, entry.habitat].filter(Boolean).join(' · ')

  return (
    <Card className="min-w-0 self-start" title={<span className="flex flex-wrap items-center gap-2 text-base">{entry.name}<BucketBadge bucket={entry.bucket} /></span>}
      subtitle={entry.scientific && <i>{entry.scientific}</i>}
      action={<Link to={`/obs/${entry.id}`} className="shrink-0 whitespace-nowrap"><Button size="sm"><ExternalLink className="h-3.5 w-3.5" />Open observation</Button></Link>}>
      {entry.badge && <p className="mb-3 inline-flex items-center gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-sm font-medium text-amber-900"><VolumeX className="h-4 w-4 shrink-0" />{entry.badge}</p>}
      {!ready ? <div className="flex h-72 items-center justify-center rounded-lg border border-line bg-slate-50"><Spinner label="Loading the spectrogram…" /></div>
        : profile?.kind === 'recorded' ? (
          <>
            <SafeWidget fallback={failed}><SoundView data={profile} cut={profile.file_duration_s != null} /></SafeWidget>
            <p className="mt-2 text-xs text-slate-500">Measured from the recording (STFT, mel scale). Height and colour are loudness.</p>
            {profile.file_duration_s != null && <p className="mt-1 text-xs text-amber-700">The file is {profile.file_duration_s} s long. Only its first {profile.duration_s.toFixed(0)} s are analysed and drawn.</p>}
          </>
        ) : profile?.kind === 'image_proxy' ? (
          <>
            <SafeWidget fallback={failed}><ProxyView data={profile} /></SafeWidget>
            <p className="mt-2 text-xs text-slate-600"><b>What this shows:</b> {profile.generated_from}</p>
          </>
        ) : (
          <div className="flex h-72 flex-col items-center justify-center gap-3 rounded-lg border border-dashed border-line bg-slate-50 px-6 text-center">
            <VolumeX className="h-7 w-7 text-slate-300" /><p className="max-w-md text-sm text-slate-600">{note ?? 'There is no spectrogram for this observation.'}</p>
          </div>
        )}
      <dl className="mt-4 divide-y divide-line border-t border-line">
        <KV k="Identified" v={fmtDate(entry.created_at)} />
        <KV k="Certainty" v={pct(entry.certainty)} mono />
        {where && <KV k="Place" v={where} />}
        {entry.duration_s != null && <KV k="Sound shown" v={`${entry.duration_s.toFixed(1)} s`} mono />}
      </dl>
    </Card>
  )
}
