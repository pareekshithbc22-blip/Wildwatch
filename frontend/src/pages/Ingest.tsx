import { useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, ArrowRight, CheckCircle2, CopyMinus, Download, FileSpreadsheet, FolderUp, Play, Sparkles, Tags, Wand2, XCircle } from 'lucide-react'
import { api, type IngestProfile, type IngestRow, type Observation } from '../lib/api'
import { refreshObservations } from '../lib/data'
import { useSpecies } from '../lib/useSpecies'
import { useToast } from '../lib/toast'
import { labelName, pct } from '../lib/format'
import { BucketBadge, Button, Card, ErrorNote, PageHeader, Pill, Stat, cx } from '../components/ui'

const DEMO_MEDIA: Record<string, string> = {
  'tahr_001.jpg': '/samples/known_tahr.jpg', 'frog_call_07.wav': '/samples/unknown_trill.wav', 'rain_0091.wav': '/samples/noise_rain.wav',
  'blank_0332.jpg': '/samples/noise_empty.jpg', 'trill_x.wav': '/samples/unknown_trill.wav', 'leopard_cam4.jpg': '/samples/conflict_leopard.jpg',
}
const isImg = (n: string) => /\.(jpe?g|png|webp|bmp)$/i.test(n)
const isAud = (n: string) => /\.(wav|mp3|flac|ogg|m4a)$/i.test(n)
interface Job { key: string; row?: IngestRow; image?: File; audio?: File; status: 'queued' | 'running' | 'done' | 'error' | 'skipped'; result?: Observation; error?: string }

export default function Ingest({ embedded = false }: { embedded?: boolean }) {
  const { names } = useSpecies()
  const toast = useToast()
  const [profile, setProfile] = useState<IngestProfile | null>(null)
  const [csvName, setCsvName] = useState<string | null>(null)
  const [files, setFiles] = useState<File[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const csvRef = useRef<HTMLInputElement>(null)
  const mediaRef = useRef<HTMLInputElement>(null)

  const loadCsv = async (f: File) => {
    setBusy('csv'); setErr(null); setJobs([])
    try { setProfile(await api.ingestProfile(f)); setCsvName(f.name) } catch (e) { setErr((e as Error).message) } finally { setBusy(null) }
  }
  const loadSample = async () => {
    setBusy('sample')
    try {
      const blob = await (await fetch(api.ingestSampleUrl())).blob()
      await loadCsv(new File([blob], 'wildwatch_messy_field_sheet.csv', { type: 'text/csv' }))
      const media = await Promise.all(Object.entries(DEMO_MEDIA).map(async ([name, url]) => new File([await (await fetch(url)).blob()], name)))
      setFiles(media)
      toast('Loaded a messy demo field sheet and 6 media files')
    } catch (e) { setErr((e as Error).message) } finally { setBusy(null) }
  }

  const plan = useMemo<Job[]>(() => {
    const byName = new Map(files.map((f) => [f.name.toLowerCase(), f]))
    const used = new Set<string>()
    const out: Job[] = []
    profile?.rows.forEach((r) => {
      const im = r.image_file ? byName.get(r.image_file.toLowerCase()) : undefined
      const au = r.audio_file ? byName.get(r.audio_file.toLowerCase()) : undefined
      if (im) used.add(im.name.toLowerCase())
      if (au) used.add(au.name.toLowerCase())
      out.push({ key: `row${r.row}`, row: r, image: im, audio: au, status: im || au ? 'queued' : 'skipped' })
    })
    // media without a table row: pair image + audio sharing a file stem
    const stems = new Map<string, Job>()
    files.filter((f) => !used.has(f.name.toLowerCase())).forEach((f) => {
      const stem = f.name.replace(/\.[^.]+$/, '').toLowerCase()
      const j = stems.get(stem) ?? { key: `file-${stem}`, status: 'queued' as const }
      if (isImg(f.name)) j.image = f
      else if (isAud(f.name)) j.audio = f
      stems.set(stem, j)
    })
    return [...out, ...[...stems.values()].filter((j) => j.image || j.audio)]
  }, [profile, files])
  const list = jobs.length ? jobs : plan
  const runnable = plan.filter((j) => j.status === 'queued').length

  const run = async () => {
    const js = plan.map((j) => ({ ...j }))
    setJobs(js); setBusy('run')
    for (let i = 0; i < js.length; i++) {
      const j = js[i]
      if (j.status !== 'queued') continue
      js[i] = { ...j, status: 'running' }; setJobs([...js])
      const f = new FormData()
      if (j.image) f.append('image', j.image)
      if (j.audio) f.append('audio', j.audio)
      const r = j.row
      if (r) for (const k of ['lat', 'lon', 'elevation', 'habitat', 'time_of_day', 'site'] as const) if (r[k] != null && r[k] !== '') f.append(k, String(r[k]))
      if (r?.annotation) f.append('annotation', r.annotation)
      if (r?.notes) f.append('notes', r.notes)
      f.append('source', 'ingest')
      try { js[i] = { ...j, status: 'done', result: await api.analyze(f) } } catch (e) { js[i] = { ...j, status: 'error', error: (e as Error).message } }
      setJobs([...js])
    }
    setBusy(null)
    refreshObservations().catch(() => undefined)
    const done = js.filter((j) => j.status === 'done')
    toast(`Batch complete · ${done.length} observations analysed`)
  }

  const done = jobs.filter((j) => j.status === 'done' && j.result)
  const scored = done.filter((j) => j.row?.annotation)
  const agree = scored.filter((j) => j.row!.annotation === 'unknown' ? j.result!.bucket === 'unknown' : j.result!.label === j.row!.annotation || (j.result!.bucket !== 'known' && j.result!.bucket !== 'noise'))

  return (
    <>
      {embedded ? (
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <p className="max-w-xl text-sm text-slate-600">Upload a metadata CSV with any column names plus the media files. Duplicates are removed, gaps are filled from a site gazetteer, species annotations are normalised, then every row is identified.</p>
          <div className="flex gap-2">
          <a href={api.ingestSampleUrl()}><Button><Download className="h-3.5 w-3.5" />Messy sample CSV</Button></a>
          <Button variant="primary" onClick={loadSample} loading={busy === 'sample'}><Sparkles className="h-3.5 w-3.5" />Run the demo dataset</Button>
        </div>
        </div>
      ) : (
      <PageHeader eyebrow="Ingest" title="Data ingest & integration"
        description="Bring in heterogeneous field data: a metadata table from camera traps, recorders or field sheets, plus the media files. WildWatch removes duplicates, fills gaps from other sources, normalises messy species annotations, then analyses every observation."
        actions={<>
          <a href={api.ingestSampleUrl()}><Button><Download className="h-3.5 w-3.5" />Messy sample CSV</Button></a>
          <Button variant="primary" onClick={loadSample} loading={busy === 'sample'}><Sparkles className="h-3.5 w-3.5" />Run the demo dataset</Button>
        </>} />
      )}
      <ErrorNote error={err} />

      <div className="grid gap-5 lg:grid-cols-2">
        <DropZone icon={<FileSpreadsheet className="h-6 w-6" />} title="1 · Metadata table" text={csvName ?? 'CSV with any column names: file, station, lat/lon, altitude, vegetation, date time, species…'}
          button="Choose CSV" onClick={() => csvRef.current?.click()} loading={busy === 'csv'} done={!!profile}
          onDrop={(fl) => fl[0] && loadCsv(fl[0])} />
        <DropZone icon={<FolderUp className="h-6 w-6" />} title="2 · Media files" text={files.length ? `${files.length} files · ${files.filter((f) => isImg(f.name)).length} images · ${files.filter((f) => isAud(f.name)).length} audio` : 'Images and audio clips. Matched to table rows by file name; unmatched image+audio pairs with the same name are fused.'}
          button="Choose files" onClick={() => mediaRef.current?.click()} done={files.length > 0}
          onDrop={(fl) => setFiles((x) => [...x, ...fl.filter((f) => isImg(f.name) || isAud(f.name))])} />
        <input ref={csvRef} type="file" accept=".csv,.tsv,.txt" className="hidden" onChange={(e) => e.target.files?.[0] && loadCsv(e.target.files[0])} />
        <input ref={mediaRef} type="file" multiple accept="image/*,audio/*,.wav,.mp3,.flac,.ogg" className="hidden" onChange={(e) => setFiles((x) => [...x, ...Array.from(e.target.files ?? [])])} />
      </div>

      {profile && (
        <div className="mt-6 space-y-5 animate-rise">
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
            <Stat label="Rows in → clean" value={`${profile.rows_in} → ${profile.rows_out}`} sub={`${profile.columns.length} columns mapped to schema`} icon={<FileSpreadsheet className="h-3.5 w-3.5" />} />
            <Stat label="Duplicates removed" value={profile.duplicates.rows + profile.duplicates.media} sub={`${profile.duplicates.rows} rows · ${profile.duplicates.media} media`} icon={<CopyMinus className="h-3.5 w-3.5" />} tone="slate" />
            <Stat label="Completeness" value={<span>{pct(profile.completeness_before)} <span className="text-slate-300">→</span> <span className="text-forest-600">{pct(profile.completeness_after)}</span></span>} sub="7 key ecological fields" icon={<Wand2 className="h-3.5 w-3.5" />} />
            <Stat label="Labels normalised" value={(profile.label_matching.alias ?? 0) + (profile.label_matching.fuzzy ?? 0)} sub={`${profile.label_matching.fuzzy ?? 0} fuzzy · ${profile.label_matching.unknown ?? 0} marked unknown`} icon={<Tags className="h-3.5 w-3.5" />} tone="indigo" />
            <Stat label="Issues found" value={profile.issue_count} sub="format, range, annotation" icon={<AlertTriangle className="h-3.5 w-3.5" />} tone="amber" />
          </div>

          <div className="grid gap-5 xl:grid-cols-3">
            <Card title="Column mapping" subtitle="Inconsistent headers matched to the canonical schema">
              <ul className="space-y-1.5 text-sm">
                {profile.columns.map((c) => (
                  <li key={c} className="flex items-center gap-2">
                    <span className="flex-1 truncate font-mono text-xs text-slate-600">{c}</span><ArrowRight className="h-3 w-3 text-slate-300" />
                    {profile.column_map[c] ? <Pill tone="forest">{profile.column_map[c]}</Pill> : <Pill>ignored</Pill>}
                  </li>
                ))}
              </ul>
            </Card>
            <Card title="Automatic repairs" subtitle="Missing values imputed by integrating other sources">
              <ul className="space-y-2">
                {Object.entries(profile.fixes).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                  <li key={k} className="flex items-center gap-2 text-sm"><CheckCircle2 className="h-4 w-4 shrink-0 text-forest-500" /><span className="flex-1">{k}</span><span className="font-mono text-xs tabular text-slate-500">×{v}</span></li>
                ))}
                {Object.keys(profile.fixes).length === 0 && <li className="text-sm text-slate-500">Nothing needed fixing.</li>}
              </ul>
              <div className="mt-4 border-t border-line pt-3">
                <p className="mb-2 text-[11px] font-medium uppercase tracking-wide text-slate-400">Missing values per field · before → after</p>
                {['lat', 'lon', 'elevation', 'habitat', 'time_of_day', 'site', 'annotation'].map((k) => (
                  <div key={k} className="flex items-center gap-2 py-0.5 text-xs">
                    <span className="w-24 text-slate-600">{k}</span>
                    <div className="relative h-1.5 flex-1 rounded-full bg-slate-100"><div className="absolute inset-y-0 left-0 rounded-full bg-amber-400" style={{ width: `${((profile.missing_before[k] ?? 0) / Math.max(1, profile.rows_in)) * 100}%` }} /></div>
                    <span className="w-14 text-right font-mono tabular text-slate-500">{profile.missing_before[k] ?? 0} → <span className={(profile.missing_after[k] ?? 0) ? 'text-amber-700' : 'text-forest-600'}>{profile.missing_after[k] ?? 0}</span></span>
                  </div>
                ))}
              </div>
            </Card>
            <Card title="Class balance" subtitle="Imbalanced distributions are flagged before training or evaluation">
              <ul className="space-y-1.5">
                {Object.entries(profile.class_balance).map(([k, v]) => {
                  const max = Math.max(...Object.values(profile.class_balance))
                  return (
                    <li key={k} className="flex items-center gap-2 text-xs">
                      <span className="w-40 truncate text-slate-700">{k === 'unknown' ? 'Unknown / unidentified' : k}</span>
                      <div className="h-2 flex-1 rounded-full bg-slate-100"><div className={cx('h-full rounded-full', k === 'unknown' ? 'bg-indigo-500' : 'bg-forest-500')} style={{ width: `${(v / max) * 100}%` }} /></div>
                      <span className="w-6 text-right font-mono tabular">{v}</span>
                    </li>
                  )
                })}
              </ul>
            </Card>
          </div>

          {profile.issues.length > 0 && (
            <Card title="Data-quality log" subtitle="Every change is traceable to a spreadsheet row">
              <div className="-m-5 max-h-64 overflow-y-auto">
                <table className="w-full text-sm"><tbody className="divide-y divide-line">
                  {profile.issues.map((i, k) => (
                    <tr key={k}><td className="w-20 px-5 py-2 font-mono text-xs text-slate-400">row {i.row}</td>
                      <td className="w-28 py-2"><Pill tone={i.type === 'duplicate' ? 'slate' : i.type === 'annotation' ? 'indigo' : 'amber'}>{i.type}</Pill></td>
                      <td className="py-2 pr-5 text-slate-700">{i.detail}</td></tr>
                  ))}
                </tbody></table>
              </div>
            </Card>
          )}
        </div>
      )}

      {(profile || files.length > 0) && (
        <Card className="mt-6" title="3 · Batch analysis" subtitle={`${list.length} observations planned · ${runnable} have media · rows without media stay as metadata only`}
          action={<Button variant="primary" onClick={run} loading={busy === 'run'} disabled={!runnable}><Play className="h-3.5 w-3.5" />Identify {runnable} observations</Button>}>
          {done.length > 0 && (
            <div className="mb-4 flex flex-wrap items-center gap-3 rounded-xl bg-forest-50 px-4 py-3 text-sm">
              <CheckCircle2 className="h-4 w-4 text-forest-600" />
              <span><b>{done.length}</b> analysed{scored.length > 0 && <> · <b>{agree.length}/{scored.length}</b> consistent with the field annotation (uncertain routes count as safe)</>}</span>
              <Link to="/discovery" className="ml-auto flex items-center gap-1 text-xs font-medium text-forest-700 hover:underline">View on Discovery Map<ArrowRight className="h-3 w-3" /></Link>
            </div>
          )}
          <div className="-mx-5 -mb-5 overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="border-y border-line bg-slate-50/70 text-left text-xs text-slate-500">
                <tr><th className="px-5 py-2 font-medium">Source</th><th className="px-3 py-2 font-medium">Media</th><th className="px-3 py-2 font-medium">Site · habitat</th><th className="px-3 py-2 font-medium">Field annotation</th><th className="px-3 py-2 font-medium">WildWatch verdict</th><th className="px-3 py-2 font-medium">Status</th></tr>
              </thead>
              <tbody className="divide-y divide-line">
                {list.map((j) => {
                  const ok = j.result && j.row?.annotation ? (j.row.annotation === 'unknown' ? j.result.bucket === 'unknown' : j.result.label === j.row.annotation) : null
                  return (
                    <tr key={j.key} className={cx(j.status === 'running' && 'bg-forest-50/50')}>
                      <td className="px-5 py-2.5 font-mono text-xs text-slate-500">{j.row ? `row ${j.row.row}` : 'file pair'}</td>
                      <td className="px-3 py-2.5 text-xs">{[j.image?.name, j.audio?.name].filter(Boolean).join(' + ') || <span className="text-slate-400">{j.row?.file ?? '—'} (not supplied)</span>}</td>
                      <td className="px-3 py-2.5 text-xs text-slate-600">{j.row?.site ?? '—'}<div className="text-slate-400">{j.row?.habitat}{j.row?.elevation ? ` · ${Math.round(j.row.elevation)} m` : ''}{j.row?.time_of_day ? ` · ${j.row.time_of_day}` : ''}</div></td>
                      <td className="px-3 py-2.5 text-xs">{j.row?.annotation ? (j.row.annotation === 'unknown' ? <Pill tone="indigo">unknown</Pill> : labelName(j.row.annotation, names)) : <span className="text-slate-400">—</span>}
                        {j.row?.annotation_raw && j.row.annotation && j.row.annotation_raw.toLowerCase() !== labelName(j.row.annotation, names).toLowerCase() && j.row.annotation_raw !== j.row.annotation && <div className="text-[11px] text-slate-400">was “{j.row.annotation_raw}”</div>}</td>
                      <td className="px-3 py-2.5">{j.result ? <Link to={`/obs/${j.result.id}`} className="flex items-center gap-2 hover:underline"><BucketBadge bucket={j.result.bucket} /><span className="text-xs">{j.result.species?.common ?? j.result.label_display ?? (j.result.cluster?.name ?? '')}</span></Link> : <span className="text-xs text-slate-400">—</span>}</td>
                      <td className="px-3 py-2.5 text-xs">
                        {j.status === 'done' ? (ok === false ? <span className="flex items-center gap-1 text-amber-700"><XCircle className="h-3.5 w-3.5" />differs</span> : <span className="flex items-center gap-1 text-forest-600"><CheckCircle2 className="h-3.5 w-3.5" />done</span>)
                          : j.status === 'running' ? <span className="text-forest-600">analysing…</span> : j.status === 'error' ? <span className="text-red-600" title={j.error}>error</span> : j.status === 'skipped' ? <span className="text-slate-400">no media</span> : <span className="text-slate-500">queued</span>}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  )
}

function DropZone({ icon, title, text, button, onClick, onDrop, loading, done }: { icon: React.ReactNode; title: string; text: string; button: string; onClick: () => void; onDrop: (f: File[]) => void; loading?: boolean; done?: boolean }) {
  const [over, setOver] = useState(false)
  return (
    <div onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); setOver(false); onDrop(Array.from(e.dataTransfer.files)) }}
      className={cx('card-shadow flex items-center gap-5 rounded-2xl border-2 border-dashed bg-white p-6 transition-colors', over ? 'border-forest-500 bg-forest-50' : done ? 'border-forest-200' : 'border-line')}>
      <div className={cx('flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl', done ? 'bg-forest-700 text-mint' : 'bg-forest-50 text-forest-600')}>{done ? <CheckCircle2 className="h-6 w-6" /> : icon}</div>
      <div className="min-w-0 flex-1">
        <div className="font-semibold">{title}</div>
        <div className="mt-0.5 text-sm text-slate-500">{text}</div>
      </div>
      <Button onClick={onClick} loading={loading}>{button}</Button>
    </div>
  )
}
