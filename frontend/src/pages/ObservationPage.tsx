import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ArrowLeft, FileText } from 'lucide-react'
import { api, type Observation } from '../lib/api'
import { refreshObservations } from '../lib/data'
import { ObservationView } from '../components/ObservationView'
import { Button, Card, ErrorNote, Spinner } from '../components/ui'

export default function ObservationPage() {
  const { id } = useParams()
  const nav = useNavigate()
  const [obs, setObs] = useState<Observation | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { setObs(null); if (id) api.observation(id).then(setObs).catch((e) => setErr(e.message)) }, [id])
  const onChange = useCallback((o: Observation) => { setObs(o); refreshObservations().catch(() => undefined) }, [])
  return (
    <>
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <button onClick={() => nav(-1)} className="flex items-center gap-1.5 text-sm text-slate-500 hover:text-ink"><ArrowLeft className="h-4 w-4" />Back</button>
        {obs && <Link to={`/report/${obs.id}`} target="_blank"><Button><FileText className="h-3.5 w-3.5" />Field report (PDF)</Button></Link>}
      </div>
      <ErrorNote error={err} />
      {obs ? <ObservationView obs={obs} onChange={onChange} onOpen={(n) => nav(`/obs/${n}`)} /> : !err && <Card><Spinner label="Loading observation…" /></Card>}
    </>
  )
}
