import { createContext, useCallback, useContext, useState, type ReactNode } from 'react'
import { CheckCircle2, Info, XCircle } from 'lucide-react'

type Tone = 'ok' | 'info' | 'error'
interface Toast { id: number; text: ReactNode; tone: Tone }
const Ctx = createContext<(text: ReactNode, tone?: Tone) => void>(() => undefined)

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([])
  const push = useCallback((text: ReactNode, tone: Tone = 'ok') => {
    const id = Date.now() + Math.random()
    setItems((x) => [...x.slice(-3), { id, text, tone }])
    setTimeout(() => setItems((x) => x.filter((t) => t.id !== id)), 4200)
  }, [])
  return (
    <Ctx.Provider value={push}>
      {children}
      <div className="no-print pointer-events-none fixed bottom-5 right-5 z-[60] flex w-80 flex-col gap-2">
        {items.map((t) => (
          <div key={t.id} className="pointer-events-auto flex items-start gap-2.5 rounded-xl border border-white/10 bg-forest-900 px-4 py-3 text-sm text-white shadow-2xl animate-rise">
            {t.tone === 'ok' ? <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-mint" /> : t.tone === 'error' ? <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-300" /> : <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-300" />}
            <div className="min-w-0">{t.text}</div>
          </div>
        ))}
      </div>
    </Ctx.Provider>
  )
}
export const useToast = () => useContext(Ctx)
