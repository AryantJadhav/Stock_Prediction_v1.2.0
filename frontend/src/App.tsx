import { Suspense, lazy, useEffect, useRef, useState, type RefObject } from 'react'
import { BrowserRouter, Navigate, Outlet, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { ErrorBoundary } from './components/ErrorBoundary'
import { Header } from './components/Header'
import { OfflineBanner } from './components/OfflineBanner'
import { Spinner } from './components/ui'
import { ApiError, api } from './lib/api'
import { BrokerProvider } from './lib/broker'
import { MarketProvider } from './lib/market'
import { getToken, onSessionLost, sessionLost } from './lib/session'
import { Dashboard } from './pages/Dashboard'

// Clerk is only needed to sign in, so its code is a separate download. The secondary screens load on
// first visit too: the dashboard is what most people open, and it should not wait for the rest.
const LoginPage = lazy(() => import('./pages/LoginPage'))
const WatchlistPage = lazy(() => import('./pages/WatchlistPage').then((m) => ({ default: m.WatchlistPage })))
const HoldingsPage = lazy(() => import('./pages/HoldingsPage').then((m) => ({ default: m.HoldingsPage })))
const PositionsPage = lazy(() => import('./pages/PositionsPage').then((m) => ({ default: m.PositionsPage })))
const DataPage = lazy(() => import('./pages/DataPage').then((m) => ({ default: m.DataPage })))
const BrokerPage = lazy(() => import('./pages/BrokerPage').then((m) => ({ default: m.BrokerPage })))
const LivePnlPage = lazy(() => import('./pages/LivePnlPage').then((m) => ({ default: m.LivePnlPage })))

/** One place that reacts to "the session is gone", whoever noticed first (API call, socket, guard). */
function SessionWatcher() {
  const navigate = useNavigate()
  useEffect(
    () =>
      onSessionLost((reason) => {
        navigate(reason === 'signed-out' ? '/login' : `/login?reason=${reason}`, { replace: true })
      }),
    [navigate],
  )
  return null
}

const TITLES: Record<string, string> = {
  '/': 'Dashboard',
  '/watchlist': 'Watchlist',
  '/holdings': 'Holdings',
  '/positions': 'Positions',
  '/pnl': 'Live P&L',
  '/data': 'Data',
  '/broker': 'Broker connection',
}

/** Each page names itself in the tab title, and focus follows the user to the new page's content. */
function PageAnnouncer({ main }: { main: RefObject<HTMLElement | null> }) {
  const { pathname } = useLocation()
  const first = useRef(true)
  useEffect(() => {
    const page = TITLES[pathname]
    document.title = page ? `${page} · StockPulse` : 'StockPulse'
    if (first.current) {
      first.current = false                 // a fresh load keeps its natural focus
      return
    }
    main.current?.focus({ preventScroll: true })
  }, [pathname, main])
  return null
}

/**
 * Nothing in the app renders for a signed-out user. The token is checked against the backend, not
 * merely looked for in sessionStorage (which the user controls), before any screen is shown.
 */
function RequireAuth() {
  const navigate = useNavigate()
  const [ok, setOk] = useState(false)
  const main = useRef<HTMLElement | null>(null)

  useEffect(() => {
    if (!getToken()) {
      navigate('/login', { replace: true })
      return
    }
    let alive = true
    api('/api/auth/me')
      .then(() => alive && setOk(true))
      .catch((error: unknown) => {
        if (!alive) return
        // 401 has already been reported by api(). Say WHY for the rest: an unreachable backend is a
        // different problem from a dead session, and each needs a different response from the user.
        if (error instanceof ApiError && error.status === 401) return
        sessionLost(error instanceof ApiError && error.status === 0 ? 'backend-unreachable' : 'server-error')
      })
    return () => {
      alive = false
    }
  }, [navigate])

  if (!ok) {
    return (
      <div className="boot">
        <Spinner label="Checking your session…" />
      </div>
    )
  }
  return (
    <MarketProvider>
      <BrokerProvider>
        <div className="app">
          <a className="skip-link" href="#main">Skip to content</a>
          <PageAnnouncer main={main} />
          <Header />
          <OfflineBanner />
          <main className="content" id="main" tabIndex={-1} ref={main}>
            <ErrorBoundary>
              {/* Its own boundary: opening a page must not blank the header and tabs while it loads. */}
              <Suspense fallback={<Spinner />}>
                <Outlet />
              </Suspense>
            </ErrorBoundary>
          </main>
        </div>
      </BrokerProvider>
    </MarketProvider>
  )
}

export function App() {
  return (
    <BrowserRouter>
      <SessionWatcher />
      <Suspense fallback={<div className="boot"><Spinner /></div>}>
        <Routes>
          <Route path="/login/*" element={<LoginPage />} />
          <Route element={<RequireAuth />}>
            <Route index element={<Dashboard />} />
            <Route path="watchlist" element={<WatchlistPage />} />
            <Route path="holdings" element={<HoldingsPage />} />
            <Route path="positions" element={<PositionsPage />} />
            <Route path="pnl" element={<LivePnlPage />} />
            <Route path="data" element={<DataPage />} />
            <Route path="broker" element={<BrokerPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </BrowserRouter>
  )
}
