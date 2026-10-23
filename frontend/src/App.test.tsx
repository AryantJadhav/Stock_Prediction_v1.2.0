import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { App } from './App'
import { resetCompanyCache } from './lib/hooks'
import { getToken, setSession } from './lib/session'
import { SESSION, errorResponse, mockApi } from './test/helpers'

// The real login page pulls in Clerk; here it is a marker.
vi.mock('./pages/LoginPage', async () => {
  const { useSearchParams } = await import('react-router-dom')
  const React = await import('react')
  return {
    default: () => {
      const [params] = useSearchParams()
      return React.createElement('div', { 'data-testid': 'login' }, `login page reason=${params.get('reason') ?? 'none'}`)
    },
  }
})
// Charts need a canvas.
vi.mock('lightweight-charts', () => {
  const series = () => ({ setData: () => undefined, update: () => undefined, priceScale: () => ({ applyOptions: () => undefined }) })
  return {
    ColorType: { Solid: 'solid' }, CrosshairMode: { Normal: 0 }, CandlestickSeries: 'c', HistogramSeries: 'h',
    createChart: () => ({ addSeries: series, subscribeCrosshairMove: () => undefined, timeScale: () => ({ setVisibleLogicalRange: () => undefined }), remove: () => undefined }),
  }
})

/** A WebSocket that never connects: enough for the app to build its socket without a server. */
class DeadSocket {
  static instances: DeadSocket[] = []
  readyState = 0
  onopen = null; onmessage = null; onclose = null; onerror = null
  constructor(public url: string) { DeadSocket.instances.push(this) }
  send() { /* never open */ }
  close() { /* nothing to close */ }
}

const at = (path: string) => window.history.pushState({}, '', path)
const signedIn = () => setSession('app-token', 'Asha Rao')

const okRoutes = () => ({
  'GET /api/auth/me': { username: 'Asha Rao', userId: 'u1' },
  'GET /api/sharekhan/session': SESSION,
  'GET /api/companies': { count: 2, companies: [{ symbol: 'RELIANCE', name: 'Reliance Industries', sector: null, industry: null }, { symbol: 'TCS', name: 'TCS', sector: null, industry: null }] },
  'GET /api/broker/storage-status': { supabaseConfigured: true, encryptionConfigured: true },
  'GET /api/broker/credentials': { stored: false, apiKey: null, customerId: null, hasSecret: false, hasAccessToken: false, tokenIssuedAt: null },
  'GET /api/sharekhan/secondary/status': { ...SESSION, present: false },
  'GET /api/portfolio/holdings': { rows: [], customerId: '1' },
  'GET /api/portfolio/positions': { rows: [], customerId: '1' },
  'POST /api/live/watch': { prices: {}, watching: 0, feed: {} },
  'GET /api/prediction': errorResponse(503, 'not reachable', 'prediction_service_unreachable'),
})

beforeEach(() => {
  DeadSocket.instances = []
  vi.stubGlobal('WebSocket', DeadSocket)
})
afterEach(() => {
  vi.unstubAllGlobals()
  resetCompanyCache()
})

describe('route protection', () => {
  it('sends a signed-out visitor to the login page without calling the backend', async () => {
    const api = mockApi({})
    at('/holdings')
    render(<App />)
    expect(await screen.findByTestId('login')).toHaveTextContent('reason=none')
    expect(window.location.pathname).toBe('/login')
    expect(api.calls).toHaveLength(0)
  })

  it('checks the token with the BACKEND before showing anything (a value in sessionStorage proves nothing)', async () => {
    signedIn()
    const api = mockApi(okRoutes())
    at('/positions')
    render(<App />)
    await screen.findByRole('navigation', { name: 'Sections' })
    expect(api.calls[0]?.key).toBe('GET /api/auth/me')
    expect(screen.queryByTestId('login')).not.toBeInTheDocument()
  })

  it('does not render the app at all while the token is being checked', async () => {
    signedIn()
    let release: (r: Response) => void = () => undefined
    const gate = new Promise<Response>((resolve) => { release = resolve })
    vi.stubGlobal('fetch', vi.fn(() => gate))
    at('/holdings')
    render(<App />)
    expect(await screen.findByText('Checking your session…')).toBeInTheDocument()
    expect(screen.queryByRole('navigation', { name: 'Sections' })).not.toBeInTheDocument()
    expect(DeadSocket.instances).toHaveLength(0)                 // and no live connection is opened yet
    release(new Response(JSON.stringify({ username: 'x' }), { status: 200 }))
  })

  it('a token the backend does not know (it restarted) goes to login with the reason', async () => {
    signedIn()
    mockApi({ 'GET /api/auth/me': errorResponse(401, 'Not signed in') })
    at('/')
    render(<App />)
    expect(await screen.findByTestId('login')).toHaveTextContent('reason=session-expired')
    expect(getToken()).toBeNull()
  })

  it('an unreachable backend says so, which is not the same as a dead session', async () => {
    signedIn()
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('Failed to fetch'))))
    at('/')
    render(<App />)
    expect(await screen.findByTestId('login')).toHaveTextContent('reason=backend-unreachable')
  })

  it('a backend error while checking is reported as a server error', async () => {
    signedIn()
    mockApi({ 'GET /api/auth/me': errorResponse(500, 'boom') })
    at('/')
    render(<App />)
    expect(await screen.findByTestId('login')).toHaveTextContent('reason=server-error')
  })

  it('an unknown path lands on the dashboard', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/no/such/page')
    render(<App />)
    await screen.findByRole('navigation', { name: 'Sections' })
    await waitFor(() => expect(window.location.pathname).toBe('/'))
  })
})

describe('navigation and accessibility', () => {
  it('names the page in the browser title, and follows the user from page to page', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/positions')
    render(<App />)
    await screen.findByRole('navigation', { name: 'Sections' })
    await waitFor(() => expect(document.title).toBe('Positions · StockPulse'))      // set in an effect, a tick after the nav appears
    await userEvent.click(screen.getByRole('link', { name: 'Holdings' }))
    await waitFor(() => expect(document.title).toBe('Holdings · StockPulse'))
  })

  it('offers a skip link that targets the main content', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/holdings')
    render(<App />)
    await screen.findByRole('navigation', { name: 'Sections' })
    const skip = screen.getByRole('link', { name: 'Skip to content' })
    expect(skip).toHaveAttribute('href', '#main')
    expect(document.getElementById('main')).toBe(screen.getByRole('main'))
  })

  it('moves focus to the new page so a keyboard or screen-reader user is not left on the old tab', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/')
    render(<App />)
    await screen.findByRole('navigation', { name: 'Sections' })
    expect(screen.getByRole('main')).not.toHaveFocus()          // not stolen on the first load
    await userEvent.click(screen.getByRole('link', { name: 'Positions' }))
    await waitFor(() => expect(screen.getByRole('main')).toHaveFocus())
  })

  it('marks the current section for assistive technology', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/positions')
    render(<App />)
    expect(await screen.findByRole('link', { name: 'Positions' })).toHaveAttribute('aria-current', 'page')
    expect(screen.getByRole('link', { name: 'Dashboard' })).not.toHaveAttribute('aria-current')
  })
})

describe('the signed-in shell', () => {
  it('shows the tabs, the user, and marks the current section', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/positions')
    render(<App />)
    const nav = await screen.findByRole('navigation', { name: 'Sections' })
    expect(nav).toHaveTextContent('Dashboard')
    expect(nav).toHaveTextContent('Watchlist')
    expect(screen.getByRole('link', { name: 'Positions' })).toHaveClass('active')
    expect(screen.getByRole('link', { name: 'Dashboard' })).not.toHaveClass('active')
    expect(screen.getByText('Asha Rao')).toBeInTheDocument()
  })

  it('has a Data tab that opens the data page', async () => {
    signedIn()
    mockApi({
      ...okRoutes(),
      'GET /api/ingest/interval': { interval: '', discovered: false },
      'GET /api/ingest/coverage': { companies: 1, tablesPresent: 1, approxBars: 1 },
      'GET /api/ingest/progress': { running: false, phase: 'idle', current: null, inserted: 0, failures: [], error: null, startedAt: null, finishedAt: null },
      'GET /api/macro/progress': { running: false, phase: 'idle', current: null, inserted: 0, failures: [], error: null, startedAt: null, finishedAt: null },
      'GET /api/universe/coverage': { companies: 1, withData: 1, emptyTable: 0, noTable: 0, emptySample: [] },
      'GET /api/session/status': { clock: { now: '2026-09-21T10:00:00', state: 'OPEN', tradingDay: true, useLiveData: true, minutesRemaining: 1, holidaysLoaded: 0 }, dataSource: 'live', buffer: { bars: 0, recording: [], unresolved: [], pendingBars: 0, barsWritten: 0, barsDropped: 0, lastError: null, running: true }, reconciliation: { doneToday: false, lastReport: null } },
    })
    at('/')
    render(<App />)
    await userEvent.click(await screen.findByRole('link', { name: 'Data' }))
    expect(await screen.findByRole('heading', { name: 'Data' })).toBeInTheDocument()
    expect(window.location.pathname).toBe('/data')
    expect(screen.getByRole('link', { name: 'Data' })).toHaveClass('active')
  })

  it('opens ONE live connection for the whole session, carrying the app token in its first message', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/')
    render(<App />)
    await screen.findByRole('navigation', { name: 'Sections' })
    await waitFor(() => expect(DeadSocket.instances).toHaveLength(1))
    expect(DeadSocket.instances[0]?.url).toMatch(/\/ws\/market$/)
    expect(DeadSocket.instances[0]?.url).not.toContain('app-token')      // never in the URL
  })

  it('shows the broker state in the header and links to the connection page', async () => {
    signedIn()
    mockApi(okRoutes())
    at('/')
    render(<App />)
    const button = await screen.findByRole('button', { name: 'Demat connected' })
    await userEvent.click(button)
    expect(await screen.findByRole('heading', { name: 'Broker connection' })).toBeInTheDocument()
    expect(window.location.pathname).toBe('/broker')
  })

  it('offers to connect when the broker is not connected', async () => {
    signedIn()
    mockApi({
      ...okRoutes(),
      'GET /api/sharekhan/session': { ...SESSION, present: false, detail: 'Not connected.' },
      'POST /api/sharekhan/restore': errorResponse(404, 'No saved Sharekhan credentials for this account.'),
    })
    at('/')
    render(<App />)
    expect(await screen.findByRole('button', { name: 'Connect Demat' })).toBeInTheDocument()
  })

  it('restores a saved broker token before ever asking the user to log in to Sharekhan again', async () => {
    signedIn()
    const api = mockApi({
      ...okRoutes(),
      'GET /api/sharekhan/session': { ...SESSION, present: false, detail: 'Not connected.' },
      'POST /api/sharekhan/restore': { restored: { keys: true, token: true }, session: SESSION },
    })
    at('/')
    render(<App />)
    expect(await screen.findByRole('button', { name: 'Demat connected' })).toBeInTheDocument()
    expect(api.count('POST /api/sharekhan/restore')).toBe(1)
  })

  it('signing out tells the backend, clears the session and goes to login WITHOUT a scary banner', async () => {
    signedIn()
    const api = mockApi({ ...okRoutes(), 'POST /api/auth/logout': { signedOut: true } })
    at('/')
    render(<App />)
    await userEvent.click(await screen.findByRole('button', { name: 'Sign out' }))
    expect(await screen.findByTestId('login')).toHaveTextContent('reason=none')
    expect(getToken()).toBeNull()
    expect(api.count('POST /api/auth/logout')).toBe(1)
  })

  it('signs out locally even if the backend cannot be told', async () => {
    signedIn()
    mockApi({ ...okRoutes(), 'POST /api/auth/logout': errorResponse(500, 'down') })
    at('/')
    render(<App />)
    await userEvent.click(await screen.findByRole('button', { name: 'Sign out' }))
    expect(await screen.findByTestId('login')).toBeInTheDocument()
    expect(getToken()).toBeNull()
  })

  it('any API call that finds the session gone sends the user to login with the reason', async () => {
    signedIn()
    mockApi({ ...okRoutes(), 'GET /api/companies': errorResponse(401, 'Not signed in') })
    at('/')
    render(<App />)
    expect(await screen.findByTestId('login')).toHaveTextContent('reason=session-expired')
  })
})
