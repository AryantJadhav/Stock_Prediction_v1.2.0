import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { resetCompanyCache } from '../lib/hooks'
import { getToken, getUserName, setSession } from '../lib/session'
import { SESSION, errorResponse, mockApi, quote, renderApp } from '../test/helpers'
import { BrokerPage } from './BrokerPage'
import { HoldingsPage } from './HoldingsPage'
import LoginPage from './LoginPage'
import { PositionsPage, prettyKey } from './PositionsPage'

// ---- Clerk, replaced by a controllable stand-in (the real one talks to Clerk's servers)
const clerk = vi.hoisted(() => ({
  isLoaded: true,
  isSignedIn: false,
  user: null as null | Record<string, unknown>,
  session: null as null | { getToken: () => Promise<string> },
  signOut: vi.fn(async () => undefined),
  signInRendered: 0,
}))
vi.mock('@clerk/react', async () => {
  const React = await import('react')
  return {
    ClerkProvider: ({ children }: { children: React.ReactNode }) => children,
    SignIn: () => {
      clerk.signInRendered += 1
      return React.createElement('div', { 'data-testid': 'clerk-signin' }, 'Clerk sign-in form')
    },
    useClerk: () => ({ signOut: clerk.signOut }),
    useUser: () => ({ isLoaded: clerk.isLoaded, isSignedIn: clerk.isSignedIn, user: clerk.user }),
    useSession: () => ({ session: clerk.session }),
  }
})
vi.mock('@clerk/ui', () => ({ ui: {} }))
vi.mock('@clerk/ui/themes', () => ({ dark: {} }))

afterEach(() => {
  vi.unstubAllGlobals()
  resetCompanyCache()
})

const HOLDINGS = {
  customerId: '4321',
  rows: [
    { scripName: 'RELIANCE', exchange: 'NSE', aval: 10, avgPrice: 1000, customerId: 4321, bonusRatio: '1:1' },
    { scripName: 'TCS', exchange: 'BSE', aval: 2, avgPrice: 3000 },
  ],
}

// ================================================================== login

describe('LoginPage', () => {
  const routes = () =>
    render(
      <MemoryRouter initialEntries={['/login']}>
        <Routes>
          <Route path="/login/*" element={<LoginPage />} />
          <Route path="/" element={<div>APP HOME</div>} />
        </Routes>
      </MemoryRouter>,
    )

  beforeEach(() => {
    clerk.isLoaded = true
    clerk.isSignedIn = false
    clerk.user = null
    clerk.session = null
    clerk.signInRendered = 0
    clerk.signOut.mockClear()
  })

  it('shows the Clerk sign-in form once the publishable key has loaded from the backend', async () => {
    mockApi({ 'GET /api/config': { clerkPublishableKey: 'pk_test_x', app: 'StockPulse' } })
    routes()
    expect(await screen.findByTestId('clerk-signin')).toBeInTheDocument()
    expect(screen.getByText('StockPulse')).toBeInTheDocument()
  })

  it('says so when the backend cannot supply the sign-in config', async () => {
    mockApi({ 'GET /api/config': errorResponse(503, 'Config unavailable') })
    routes()
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not start sign-in: Config unavailable')
    expect(screen.queryByTestId('clerk-signin')).not.toBeInTheDocument()
  })

  it('REGRESSION: never renders <SignIn> for someone already signed in (it redirects them out of the app)', async () => {
    clerk.isSignedIn = true
    clerk.user = { fullName: 'Asha Rao', primaryEmailAddress: { emailAddress: 'asha@example.com' } }
    clerk.session = { getToken: async () => 'clerk-jwt' }
    mockApi({ 'GET /api/config': { clerkPublishableKey: 'pk' } })
    routes()
    expect(await screen.findByText('Asha Rao')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Continue' })).toBeInTheDocument()
    expect(clerk.signInRendered).toBe(0)
  })

  it('Continue exchanges the Clerk token for an app session and opens the app', async () => {
    clerk.isSignedIn = true
    clerk.user = { fullName: 'Asha Rao', primaryEmailAddress: { emailAddress: 'asha@example.com' } }
    clerk.session = { getToken: async () => 'clerk-jwt' }
    const api = mockApi({
      'GET /api/config': { clerkPublishableKey: 'pk' },
      'POST /api/auth/clerk': { token: 'app-token', username: 'Asha Rao' },
    })
    routes()
    await userEvent.click(await screen.findByRole('button', { name: 'Continue' }))
    expect(await screen.findByText('APP HOME')).toBeInTheDocument()
    expect(api.calls.find((c) => c.key === 'POST /api/auth/clerk')?.body).toEqual({
      token: 'clerk-jwt', displayName: 'Asha Rao', email: 'asha@example.com',
    })
    expect(getToken()).toBe('app-token')
    expect(getUserName()).toBe('Asha Rao')
    // The exchange must not send the (dead or absent) app token: it is how one is obtained.
    const exchange = api.fetchMock.mock.calls.find((c) => String(c[0]).includes('/auth/clerk'))?.[1] as RequestInit | undefined
    expect(exchange).toBeDefined()
    expect(exchange?.headers).not.toHaveProperty('Authorization')
  })

  it('a failed exchange stays on the page with the backend\'s reason and lets the user retry', async () => {
    clerk.isSignedIn = true
    clerk.user = { fullName: 'Asha' }
    clerk.session = { getToken: async () => 'clerk-jwt' }
    mockApi({ 'GET /api/config': { clerkPublishableKey: 'pk' }, 'POST /api/auth/clerk': errorResponse(401, 'Token issued by a different Clerk instance') })
    routes()
    await userEvent.click(await screen.findByRole('button', { name: 'Continue' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Token issued by a different Clerk instance')
    expect(screen.getByRole('button', { name: 'Continue' })).toBeInTheDocument()
    expect(getToken()).toBeNull()
  })

  it('"Use another account" signs out of Clerk and then offers the sign-in form', async () => {
    clerk.isSignedIn = true
    clerk.user = { fullName: 'Asha' }
    clerk.session = { getToken: async () => 't' }
    mockApi({ 'GET /api/config': { clerkPublishableKey: 'pk' } })
    const view = routes()
    await userEvent.click(await screen.findByRole('button', { name: 'Use another account' }))
    expect(clerk.signOut).toHaveBeenCalled()
    clerk.isSignedIn = false
    clerk.user = null
    view.rerender(
      <MemoryRouter initialEntries={['/login']}>
        <Routes><Route path="/login/*" element={<LoginPage />} /></Routes>
      </MemoryRouter>,
    )
    expect(await screen.findByTestId('clerk-signin')).toBeInTheDocument()
  })

  it('waits while Clerk is still loading', async () => {
    clerk.isLoaded = false
    const api = mockApi({ 'GET /api/config': { clerkPublishableKey: 'pk' } })
    routes()
    await waitFor(() => expect(api.count('GET /api/config')).toBe(1))       // config is in; Clerk itself is not
    await waitFor(() => expect(screen.getByText('Loading sign-in…')).toBeInTheDocument())
    expect(screen.queryByTestId('clerk-signin')).not.toBeInTheDocument()
    expect(clerk.signInRendered).toBe(0)
  })
})

// ================================================================ holdings

describe('HoldingsPage', () => {
  const connectedApi = (holdings: unknown = HOLDINGS) =>
    mockApi({
      'GET /api/sharekhan/session': SESSION,
      'GET /api/portfolio/holdings': holdings,
    })

  it('asks a signed-out broker session to connect', async () => {
    mockApi({
      'GET /api/sharekhan/session': { ...SESSION, present: false, detail: 'Not connected.' },
      'POST /api/sharekhan/restore': errorResponse(404, 'No saved Sharekhan credentials for this account.'),
    })
    renderApp(<HoldingsPage />, { broker: true })
    expect(await screen.findByText('Connect your Sharekhan session to see holdings.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Connect broker' })).toBeInTheDocument()
  })

  it('shows the statement columns, and the static columns compute without any price', async () => {
    connectedApi()
    renderApp(<HoldingsPage />, { broker: true })
    const row = (await screen.findByText('RELIANCE')).closest('tr') as HTMLElement
    expect(row).toHaveTextContent('10,000.00')                    // 10 x 1000 hold value, no live price needed
    expect(screen.getByText('SCRIP NAME')).toBeInTheDocument()
    expect(screen.getByText('TODAYS % CHANGE')).toBeInTheDocument()
    expect(screen.getByText('bonusRatio')).toBeInTheDocument()     // an unlisted broker field is appended, not dropped
    expect(screen.queryByText('customerId')).not.toBeInTheDocument()
  })

  it('shows dashes, not zeros, for live columns until prices arrive', async () => {
    connectedApi()
    renderApp(<HoldingsPage />, { broker: true })
    const row = (await screen.findByText('RELIANCE')).closest('tr') as HTMLElement
    const cells = within(row).getAllByRole('cell').map((c) => c.textContent)
    const labels = ['SCRIP NAME', 'EXCHANGE', 'RECEIVABLE', 'AVAILABLE QTY', 'PLEDGE QTY', 'HOLD PRICE', 'HOLD VALUE', 'BSE LTP', 'NSE PRICE', 'MKT VALUE']
    expect(cells.slice(7, 10)).toEqual(['–', '–', '–'])            // BSE LTP, NSE PRICE, MKT VALUE
    expect(labels.length).toBe(10)
    expect(screen.getByText('Current value').nextSibling).toHaveTextContent('–')
  })

  it('subscribes to both exchanges for the held symbols', async () => {
    connectedApi()
    const { socket } = renderApp(<HoldingsPage />, { broker: true })
    await screen.findByText('RELIANCE')
    await waitFor(() => expect(socket.watches.at(-1)).toEqual({ symbols: ['RELIANCE', 'TCS'], exchanges: ['NC', 'BC'] }), { timeout: 2000 })
  })

  it('goes live: values each holding on the venue it is held on, computes the percentages and totals', async () => {
    connectedApi()
    const { socket } = renderApp(<HoldingsPage />, { broker: true })
    await screen.findByText('RELIANCE')
    act(() =>
      socket.frame({
        type: 'update', serverTime: 1, candles: [],
        quotes: [
          quote('RELIANCE', 1100, { previousClose: 1050 }),
          quote('TCS', 3050, { previousClose: 3000 }),
          quote('TCS', 3100, { previousClose: 3000 }, 'BC'),
        ],
      }),
    )
    const reliance = screen.getByText('RELIANCE').closest('tr') as HTMLElement
    expect(reliance).toHaveTextContent('11,000.00')                // 10 x 1100
    expect(reliance).toHaveTextContent('+500.00')                  // today: (1100-1050) x 10
    expect(reliance).toHaveTextContent('+1,000.00')                // total: (1100-1000) x 10
    expect(reliance).toHaveTextContent('+10.00%')                  // total %, a column the old code could not derive
    const tcs = screen.getByText('TCS').closest('tr') as HTMLElement
    expect(tcs).toHaveTextContent('6,200.00')                      // held on BSE: 2 x 3100, NOT 2 x 3050
    expect(tcs).toHaveTextContent('3,100.00')
    expect(screen.getByText('Total P/L').nextSibling).toHaveTextContent('+1,200.00')       // 1000 + (3100-3000)x2
    expect(screen.getByText('Current value').nextSibling).toHaveTextContent('17,200.00')
    expect(screen.getByText('Total P/L').nextSibling).toHaveClass('up')
  })

  it('a losing day is red', async () => {
    connectedApi()
    const { socket } = renderApp(<HoldingsPage />, { broker: true })
    await screen.findByText('RELIANCE')
    act(() => socket.frame({ type: 'update', serverTime: 1, candles: [], quotes: [quote('RELIANCE', 900, { previousClose: 950 })] }))
    expect(screen.getByText("Today's P/L").nextSibling).toHaveClass('down')
    expect(screen.getByText("Today's P/L").nextSibling).toHaveTextContent('−500.00')
  })

  it('says plainly when the market is closed', async () => {
    connectedApi()
    const { socket } = renderApp(<HoldingsPage />, { broker: true })
    await screen.findByText('RELIANCE')
    act(() => socket.frame({ type: 'status', state: 'market_closed', detail: '', market: { now: '', state: 'CLOSED', tradingDay: true, useLiveData: false, minutesRemaining: 0, holidaysLoaded: 0 } }))
    expect(screen.getByText('Market closed · showing last known prices')).toBeInTheDocument()
  })

  it('shows the backend\'s reason, and offers the fix, when the broker rejects the token', async () => {
    mockApi({
      'GET /api/sharekhan/session': SESSION,
      'GET /api/portfolio/holdings': errorResponse(502, 'Sharekhan rejected the request (the access token is expired). Reconnect the broker session.', 'broker_token_rejected'),
    })
    renderApp(<HoldingsPage />, { broker: true })
    expect(await screen.findByRole('alert')).toHaveTextContent('Sharekhan rejected the request')
    expect(screen.getByRole('button', { name: 'Manage the broker connection' })).toBeInTheDocument()
  })

  it('explains an empty account', async () => {
    connectedApi({ rows: [], customerId: '4321', note: 'The broker returned an empty response, which usually means nothing to show.' })
    renderApp(<HoldingsPage />, { broker: true })
    expect(await screen.findByText(/usually means nothing to show/)).toBeInTheDocument()
  })
})

// =============================================================== positions

describe('PositionsPage', () => {
  it('builds its columns from whatever the broker sends and prettifies the names', async () => {
    mockApi({
      'GET /api/sharekhan/session': SESSION,
      'GET /api/portfolio/positions': { rows: [{ tradingSymbol: 'INFY', net_qty: 5, avgPrice: 1500.5, note: null }], customerId: '4321' },
    })
    renderApp(<PositionsPage />, { broker: true })
    expect(await screen.findByText('Trading Symbol')).toBeInTheDocument()
    expect(screen.getByText('Net qty')).toBeInTheDocument()
    expect(screen.getByText('INFY')).toBeInTheDocument()
    expect(screen.getByText('–')).toBeInTheDocument()              // null -> dash
    expect(screen.getByText('1 row · refreshes every 15 seconds')).toBeInTheDocument()
  })

  it('prettyKey', () => {
    expect(prettyKey('todaysProfitLoss')).toBe('Todays Profit Loss')
    expect(prettyKey('net_qty')).toBe('Net qty')
    expect(prettyKey('a')).toBe('A')
  })

  it('asks to connect when there is no broker session', async () => {
    mockApi({
      'GET /api/sharekhan/session': { ...SESSION, present: false },
      'POST /api/sharekhan/restore': errorResponse(404, 'none'),
    })
    renderApp(<PositionsPage />, { broker: true })
    expect(await screen.findByText('Connect your Sharekhan session to see positions.')).toBeInTheDocument()
  })
})

// ============================================================ broker page

describe('BrokerPage', () => {
  const saved = { stored: true, apiKey: 'SAVED-KEY', customerId: '4321', hasSecret: true, hasAccessToken: true, tokenIssuedAt: null }
  const base = (over: Record<string, unknown> = {}) =>
    mockApi({
      'GET /api/sharekhan/session': SESSION,
      'GET /api/broker/storage-status': { supabaseConfigured: true, encryptionConfigured: true },
      'GET /api/broker/credentials': saved,
      'GET /api/sharekhan/secondary/status': { ...SESSION, present: false, configured: false },
      ...over,
    })

  it('prefills what is on file, but never the secret', async () => {
    base()
    renderApp(<BrokerPage />, { broker: true })
    await waitFor(() => expect(screen.getByLabelText('API key')).toHaveValue('SAVED-KEY'))
    expect(screen.getByLabelText('Customer ID')).toHaveValue('4321')
    const secret = screen.getByLabelText('Secret key')
    expect(secret).toHaveValue('')
    expect(secret).toHaveAttribute('type', 'password')
    expect(secret.getAttribute('placeholder')).toMatch(/saved — leave blank to keep it/)
  })

  it('reports cloud storage state, and warns loudly when it is off', async () => {
    base({ 'GET /api/broker/storage-status': { supabaseConfigured: true, encryptionConfigured: false } })
    renderApp(<BrokerPage />, { broker: true })
    expect(await screen.findByText(/Cloud storage OFF \(database ok, encryption missing\)/)).toBeInTheDocument()
  })

  it('shows the live session detail', async () => {
    base()
    renderApp(<BrokerPage />, { broker: true })
    expect((await screen.findAllByText(/Active until 11:59 PM IST today/)).length).toBeGreaterThan(0)
  })

  it('saves the customer id to the account AND to the running session', async () => {
    const api = base({ 'POST /api/broker/customer-id': saved, 'POST /api/sharekhan/customer-id': { customerId: '999' } })
    renderApp(<BrokerPage />, { broker: true })
    const field = await screen.findByLabelText('Customer ID')
    await userEvent.clear(field)
    await userEvent.type(field, '999')
    await userEvent.click(screen.getByRole('button', { name: 'Save customer ID' }))
    expect(await screen.findByText(/Saved to your account/)).toBeInTheDocument()
    expect(api.calls.filter((c) => c.key.endsWith('customer-id')).map((c) => [c.key, c.body])).toEqual([
      ['POST /api/broker/customer-id', { customerId: '999' }],
      ['POST /api/sharekhan/customer-id', { customerId: '999' }],
    ])
  })

  it('a customer id that could not be saved to the account is still applied, and says so', async () => {
    base({ 'POST /api/broker/customer-id': errorResponse(503, 'Cloud storage is not configured'), 'POST /api/sharekhan/customer-id': { customerId: '1' } })
    renderApp(<BrokerPage />, { broker: true })
    await userEvent.click(await screen.findByRole('button', { name: 'Save customer ID' }))
    expect(await screen.findByText(/Applied for this session, but could not be saved to your account: Cloud storage is not configured/)).toBeInTheDocument()
  })

  it('saves the API key with a NEW secret, then clears the secret from the page', async () => {
    const api = base({ 'POST /api/sharekhan/configure': { configured: true }, 'POST /api/broker/credentials': saved })
    renderApp(<BrokerPage />, { broker: true })
    await waitFor(() => expect(screen.getByLabelText('API key')).toHaveValue('SAVED-KEY'))
    await userEvent.type(screen.getByLabelText('Secret key'), 'S'.repeat(32))
    await userEvent.click(screen.getByRole('button', { name: 'Save credentials' }))
    expect(await screen.findByText('Saved and encrypted on your account.')).toBeInTheDocument()
    expect(api.calls.find((c) => c.key === 'POST /api/sharekhan/configure')?.body).toEqual({ apiKey: 'SAVED-KEY', secretKey: 'S'.repeat(32) })
    expect(screen.getByLabelText('Secret key')).toHaveValue('')
  })

  it('a blank secret is NOT sent, so the stored one is kept', async () => {
    const api = base({ 'POST /api/sharekhan/configure': { configured: true }, 'POST /api/broker/credentials': saved })
    renderApp(<BrokerPage />, { broker: true })
    await waitFor(() => expect(screen.getByLabelText('API key')).toHaveValue('SAVED-KEY'))
    await userEvent.click(screen.getByRole('button', { name: 'Save credentials' }))
    await screen.findByText('Saved and encrypted on your account.')
    const body = api.calls.find((c) => c.key === 'POST /api/broker/credentials')?.body as Record<string, unknown>
    expect(body).not.toHaveProperty('secretKey')
    expect(body).toMatchObject({ apiKey: 'SAVED-KEY', customerId: '4321' })
  })

  it('reports a failed save with the backend\'s instruction, not a false success', async () => {
    base({
      'POST /api/sharekhan/configure': { configured: true },
      'POST /api/broker/credentials': errorResponse(503, 'APP_ENCRYPTION_KEY is not set, so broker credentials cannot be stored.'),
    })
    renderApp(<BrokerPage />, { broker: true })
    await waitFor(() => expect(screen.getByLabelText('API key')).toHaveValue('SAVED-KEY'))
    await userEvent.click(screen.getByRole('button', { name: 'Save credentials' }))
    expect(await screen.findByText(/not saved to your account: APP_ENCRYPTION_KEY is not set/)).toBeInTheDocument()
  })

  it('requires an API key before saving', async () => {
    base({ 'GET /api/broker/credentials': { ...saved, apiKey: null, customerId: null, stored: false, hasSecret: false } })
    const api = base({ 'GET /api/broker/credentials': { ...saved, apiKey: null, customerId: null, stored: false, hasSecret: false } })
    renderApp(<BrokerPage />, { broker: true })
    await screen.findByLabelText('API key')
    await userEvent.click(screen.getByRole('button', { name: 'Save credentials' }))
    expect(await screen.findByText('Enter the API key.')).toBeInTheDocument()
    expect(api.count('POST /api/sharekhan/configure')).toBe(0)
  })

  it('opens Sharekhan\'s login in a new tab without giving it access to this page', async () => {
    base({ 'GET /api/sharekhan/login-url': { url: 'https://api.sharekhan.com/skapi/auth/login.html?api_key=K' } })
    const open = vi.fn()
    vi.stubGlobal('open', open)
    renderApp(<BrokerPage />, { broker: true })
    await userEvent.click(await screen.findByRole('button', { name: 'Open Sharekhan login' }))
    await waitFor(() => expect(open).toHaveBeenCalled())
    expect(open).toHaveBeenCalledWith('https://api.sharekhan.com/skapi/auth/login.html?api_key=K', '_blank', 'noopener,noreferrer')
  })

  it('connects with the pasted redirect URL in a JSON body, exactly as pasted (a "+" must survive)', async () => {
    const api = base({ 'POST /api/sharekhan/connect': { connected: true, tokenSaved: true } })
    renderApp(<BrokerPage />, { broker: true })
    const pasted = 'http://127.0.0.1/?RequestToken=abc+def%3D&state=12345'
    fireEvent.change(await screen.findByLabelText('Request token (or the full redirect URL)', { selector: '#token' }), { target: { value: pasted } })
    await userEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByText(/Connected\. The token is saved to your account/)).toBeInTheDocument()
    expect(api.calls.find((c) => c.key === 'POST /api/sharekhan/connect')?.body).toEqual({ requestToken: pasted })
    expect(document.querySelector('#token')).toHaveValue('')
  })

  it('says when the login worked but the token could not be saved for the next restart', async () => {
    base({ 'POST /api/sharekhan/connect': { connected: true, tokenSaved: false } })
    renderApp(<BrokerPage />, { broker: true })
    fireEvent.change(await screen.findByLabelText('Request token (or the full redirect URL)', { selector: '#token' }), { target: { value: 'tok' } })
    await userEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByText(/could not be saved to your account, so a restart will need a new login/)).toBeInTheDocument()
  })

  it('shows why a connection failed', async () => {
    base({ 'POST /api/sharekhan/connect': errorResponse(400, 'Could not decrypt the request token with this secret key.') })
    renderApp(<BrokerPage />, { broker: true })
    fireEvent.change(await screen.findByLabelText('Request token (or the full redirect URL)', { selector: '#token' }), { target: { value: 'garbage' } })
    await userEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not decrypt the request token with this secret key.')
    expect(document.querySelector('#token')).toHaveValue('garbage')                 // kept, so it can be corrected
  })

  it('refuses to connect with nothing pasted', async () => {
    const api = base()
    renderApp(<BrokerPage />, { broker: true })
    await userEvent.click(await screen.findByRole('button', { name: 'Connect' }))
    expect(await screen.findByText('Paste the redirect URL (or just the RequestToken) first.')).toBeInTheDocument()
    expect(api.count('POST /api/sharekhan/connect')).toBe(0)
  })

  it('the second key uses the secondary endpoints only', async () => {
    const api = base({
      'POST /api/sharekhan/secondary/configure': { configured: true },
      'POST /api/broker/secondary': saved,
      'POST /api/sharekhan/secondary/connect': { connected: true, tokenSaved: true },
    })
    renderApp(<BrokerPage />, { broker: true })
    fireEvent.change(await screen.findByLabelText('API key (secondary)'), { target: { value: 'KEY2' } })
    fireEvent.change(screen.getByLabelText('Secret key (secondary)'), { target: { value: 'SECRET2' } })
    await userEvent.click(screen.getByRole('button', { name: 'Save second credentials' }))
    expect(await screen.findByText('Second credentials saved and encrypted.')).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Request token (or the full redirect URL)', { selector: '#token2' }), { target: { value: 'tok2' } })
    await userEvent.click(screen.getByRole('button', { name: 'Connect second session' }))
    await waitFor(() => expect(api.count('POST /api/sharekhan/secondary/connect')).toBe(1))
    expect(api.count('POST /api/sharekhan/configure')).toBe(0)
    expect(api.count('POST /api/sharekhan/connect')).toBe(0)
  })
})

void setSession
