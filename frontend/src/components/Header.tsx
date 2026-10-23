import { NavLink, useNavigate } from 'react-router-dom'
import { api } from '../lib/api'
import { useBroker } from '../lib/broker'
import { getUserName, sessionLost } from '../lib/session'
import { IndexTicker } from './IndexTicker'
import { FeedPill, MarketPill } from './StatusPills'

const TABS = [
  { to: '/', label: 'Dashboard', end: true },
  { to: '/watchlist', label: 'Watchlist', end: false },
  { to: '/holdings', label: 'Holdings', end: false },
  { to: '/positions', label: 'Positions', end: false },
  { to: '/pnl', label: 'Live P&L', end: false },
  { to: '/data', label: 'Data', end: false },
] as const

export async function signOut(): Promise<void> {
  // Tell the backend first so the token is invalidated server-side, not merely forgotten by this
  // tab. The redirect happens either way: a failed call must not strand someone in a session they
  // asked to end.
  await api('/api/auth/logout', { method: 'POST' }).catch(() => undefined)
  sessionLost('signed-out')
}

export function Header() {
  const navigate = useNavigate()
  const { session, connected, loading } = useBroker()
  const name = getUserName() || 'Analyst'

  return (
    <header className="topbar">
      <div className="brand">
        <span className="logo" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
            <path d="M2 13 L6 8 L9 11 L16 3" stroke="#8fd7ff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M12 3 H16 V7" stroke="#8fd7ff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </span>
        <div>
          <b>StockPulse</b>
          <small>Market intelligence</small>
        </div>
      </div>

      <IndexTicker />

      <nav className="tabs" aria-label="Sections">
        {TABS.map((tab) => (
          <NavLink key={tab.to} to={tab.to} end={tab.end} className={({ isActive }) => (isActive ? 'tab active' : 'tab')}>
            {tab.label}
          </NavLink>
        ))}
      </nav>

      <div className="topbar-right">
        <MarketPill />
        <FeedPill />
        <button
          type="button"
          className={connected ? 'btn demat connected' : 'btn demat'}
          onClick={() => navigate('/broker')}
          title={session?.detail ?? (loading ? 'Checking the broker session…' : '')}
        >
          {connected ? 'Demat connected' : 'Connect Demat'}
        </button>
        <div className="user">
          <span className="avatar" aria-hidden="true">
            {name.charAt(0).toUpperCase()}
          </span>
          <span className="user-name">{name}</span>
          <button type="button" className="btn ghost" onClick={() => void signOut()}>
            Sign out
          </button>
        </div>
      </div>
    </header>
  )
}
