import { useEffect, useState } from 'react'
import { BrowserRouter, Link, Navigate, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { Command, Menu, Search, X } from 'lucide-react'
import { api } from './lib/api'
import { NAV, SETTINGS, type NavItem } from './nav'
import { ToastProvider } from './lib/toast'
import { CommandPalette } from './components/CommandPalette'
import Identify from './pages/Identify'
import Discovery from './pages/Discovery'
import Taxonomy from './pages/Taxonomy'
import Species from './pages/Species'
import Spectrogram from './pages/Spectrogram'
import GhostPopulation from './pages/GhostPopulation'
import Landing from './pages/Landing'
import { Wordmark } from './components/Logo'
import System from './pages/System'
import ObservationPage from './pages/ObservationPage'
import Report from './pages/Report'
import { cx } from './components/ui'

const EDITION = { sub: 'Wildlife intelligence' }

function Brand() {
  return <Link to="/" className="block px-5 pb-6 pt-6"><Wordmark sub={EDITION.sub} /></Link>
}

function NavRow({ item: { to, label, icon: Icon }, onNavigate }: { item: NavItem; onNavigate?: () => void }) {
  return (
    <NavLink to={to} onClick={onNavigate}
      className={({ isActive }) => cx('group relative flex items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-all',
        isActive ? 'bg-white/[.08] text-white' : 'text-white/60 hover:bg-white/[.04] hover:text-white')}>
      {({ isActive }) => (
        <>
          {isActive && <span className="absolute bottom-2.5 left-0 top-2.5 w-[3px] rounded-r bg-mint" />}
          <Icon className={cx('h-[18px] w-[18px] shrink-0', isActive ? 'text-mint' : 'text-white/45 group-hover:text-white/80')} />
          <span className="flex-1">{label}</span>
        </>
      )}
    </NavLink>
  )
}

function NavList({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <>
      <nav className="flex-1 space-y-1 overflow-y-auto px-3 pb-6">
        {NAV.map((n) => <NavRow key={n.to} item={n} onNavigate={onNavigate} />)}
      </nav>
      <div className="border-t border-white/[.07] px-3 py-3">
        <NavRow item={SETTINGS} onNavigate={onNavigate} />
      </div>
    </>
  )
}

function Sidebar() {
  return (
    <aside className="no-print forest-surface sticky top-0 hidden h-screen w-64 shrink-0 flex-col self-start lg:flex">
      <Brand />
      <NavList />
    </aside>
  )
}

function Topbar({ onSearch, onMenu }: { onSearch: () => void; onMenu: () => void }) {
  const loc = useLocation()
  const cur = [...NAV, SETTINGS].find((n) => loc.pathname.startsWith(n.to))
  return (
    <header className="no-print sticky top-0 z-30 border-b border-line bg-canvas/80 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-[1480px] items-center gap-3 px-5 lg:px-10">
        <button className="rounded-lg p-1.5 text-slate-600 hover:bg-white lg:hidden" onClick={onMenu} aria-label="Menu"><Menu className="h-5 w-5" /></button>
        <div className="hidden min-w-0 items-center gap-2 text-sm sm:flex">
          <span className="text-slate-400">WildWatch</span>
          <span className="text-slate-300">/</span>
          <span className="font-medium text-ink">{cur?.label ?? 'Observation'}</span>
        </div>
        <div className="flex-1" />
        <button onClick={onSearch} className="flex h-9 w-full max-w-xs items-center gap-2 rounded-xl border border-line bg-white px-3 text-sm text-slate-400 transition-colors hover:border-forest-200">
          <Search className="h-4 w-4" /><span className="flex-1 text-left">Search or jump to…</span>
          <span className="kbd"><Command className="h-2.5 w-2.5" /></span><span className="kbd">K</span>
        </button>
      </div>
    </header>
  )
}

function Shell() {
  const [palette, setPalette] = useState(false)
  const [menu, setMenu] = useState(false)
  const loc = useLocation()
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setPalette((p) => !p) }
      if (e.key === '/' && !(e.target as HTMLElement).closest('input,textarea,select')) { e.preventDefault(); setPalette(true) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  if (loc.pathname.startsWith('/report/')) return <Routes><Route path="/report/:id" element={<Report />} /></Routes>
  if (loc.pathname === '/') return <Landing />
  return (
    <div className="flex min-h-full">
      <Sidebar />
      {menu && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="forest-surface flex w-72 flex-col">
            <div className="flex items-start justify-between"><Brand /><button className="m-4 text-white/70" onClick={() => setMenu(false)}><X className="h-5 w-5" /></button></div>
            <NavList onNavigate={() => setMenu(false)} />
          </div>
          <div className="flex-1 bg-black/40" onClick={() => setMenu(false)} />
        </div>
      )}
      <div className="min-w-0 flex-1">
        <Topbar onSearch={() => setPalette(true)} onMenu={() => setMenu(true)} />
        <main key={loc.pathname} className="mx-auto max-w-[1480px] px-5 py-8 lg:px-10">
          <Routes>
            <Route path="/identify" element={<Identify />} />
            <Route path="/overview" element={<Navigate to="/" replace />} />
            <Route path="/discovery" element={<Discovery />} />
            <Route path="/taxonomy" element={<Taxonomy />} />
            <Route path="/queue" element={<Navigate to="/taxonomy" replace />} />
            <Route path="/species" element={<Species />} />
            <Route path="/spectrogram" element={<Spectrogram />} />
            <Route path="/ghost-population" element={<GhostPopulation />} />
            <Route path="/settings" element={<System />} />
            <Route path="/analyze" element={<Navigate to="/identify" replace />} />
            <Route path="/system" element={<Navigate to="/settings" replace />} />
            <Route path="*" element={<Navigate to="/identify" replace />} />
            <Route path="/obs/:id" element={<ObservationPage />} />
          </Routes>
        </main>
      </div>
      <CommandPalette open={palette} onClose={() => setPalette(false)} nav={[...NAV, SETTINGS]} />
    </div>
  )
}

export default function App() {
  useEffect(() => { api.species().catch(() => undefined) }, [])
  return (
    <ToastProvider>
        <BrowserRouter>
          <Shell />
        </BrowserRouter>
    </ToastProvider>
  )
}