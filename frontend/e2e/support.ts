import type { Page } from '@playwright/test'

/** Fixtures + a stand-in backend. Everything the app asks for is answered here, in the shapes lib/types.ts declares. */

export const TOKEN = 'e2e-token'

const MARKET = { now: '2026-10-22T10:30:00', state: 'OPEN', tradingDay: true, useLiveData: true, minutesRemaining: 285, holidaysLoaded: 0 }

export const SESSION = {
  present: true, issuedAt: '2026-10-22T09:00:00+05:30', expiredLikely: false, minutesRemaining: 300,
  detail: 'Active until 11:59 PM IST today - about 5h 0m left.', configured: true, hasSecret: true, customerId: '4321',
}

const COMPANIES = ['RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ITC'].map((symbol) => ({ symbol, name: `${symbol} Ltd`, sector: null, industry: null }))

export const HOLDINGS = [
  { scripName: 'RELIANCE', exchange: 'NSE', aval: 10, avgPrice: 2400, ltp: 2500, pnl: 1000 },
  { scripName: 'TCS', exchange: 'NSE', aval: 5, avgPrice: 3500, ltp: 3400, pnl: -500 },
]
export const POSITIONS = [{ symbol: 'INFY', product: 'MIS', netQty: 20, avgPrice: 1500, pnl: 340 }]
export const PNL = {
  horizon: '5m', fund: 100000, day: '2026-10-23', today: true, updated: '2026-10-23T10:21:40', last_bar: '10:15',
  session_closed: false, decisions_traded: 9, first_decision: '10:05', started: '2026-10-23',
  accounts: {
    no_cost: {
      label: 'Without costs', cost_round_trip: 0, start_value: 100000, value: 100350, today_pnl: 350, today_return: 0.0035, total_pnl: 350,
      total_return: 0.0035, cash: 91000, invested: 9000, realised_pnl: 400, unrealised_pnl: -50, costs_paid: 0, trades: 2,
      winning_trades: 1, win_rate: 0.5, max_drawdown: -0.001, exits: { time: 1, target: 1 },
      equity: [{ time: '10:05', value: 100000 }, { time: '10:10', value: 100200 }, { time: '10:15', value: 100350 }],
      open_positions: [{ symbol: 'INFY', side: 'long', shares: 6, entry_time: '10:15', entry_price: 1500, last_price: 1491.67, stop_price: 1480,
        target_price: 1530, invested: 9000, pnl: -50 }],
      closed_trades: [
        { symbol: 'TCS', side: 'long', shares: 3, entry_time: '10:10', exit_time: '10:15', entry_price: 3000, exit_price: 3200, exit_reason: 'target', pnl: 600 },
        { symbol: 'SBIN', side: 'short', shares: 20, entry_time: '10:05', exit_time: '10:10', entry_price: 800, exit_price: 810, exit_reason: 'time', pnl: -200 },
      ],
    },
  },
  days: [{ day: '2026-10-23', no_cost: { start_value: 100000, value: 100350, today_pnl: 350, trades: 2, win_rate: 0.5 } }],
}

/** 60 one-minute candles from the open, as IST wall-clock encoded as UTC (what the chart expects). */
function candles() {
  const start = Date.UTC(2026, 9, 22, 9, 15) / 1000
  return Array.from({ length: 60 }, (_, i) => {
    const close = 2500 + Math.sin(i / 6) * 12 + i * 0.4
    return {
      time: start + i * 60,
      iso: new Date((start + i * 60) * 1000).toISOString().slice(0, 16),
      open: close - 1, high: close + 3, low: close - 3, close, volume: 1000 + i, ticks: 5,
    }
  })
}

const json = (body: unknown, status = 200) => ({ status, contentType: 'application/json', body: JSON.stringify(body) })
const fail = (status: number, message: string, code?: string) => json({ message, status, ...(code ? { code } : {}) }, status)

export const DRIVER = `(2003, "Can't connect to MySQL server on '127.0.0.1' ([WinError 10061] No connection could be made because the target machine actively refused it)")`

export interface Options {
  brokerConnected?: boolean
  databaseDown?: boolean
}

export async function signIn(page: Page): Promise<void> {
  await page.addInitScript((token) => {
    sessionStorage.setItem('authToken', token)
    sessionStorage.setItem('authUser', 'Asha Rao')
  }, TOKEN)
}

export async function mockBackend(page: Page, options: Options = {}): Promise<void> {
  const connected = options.brokerConnected ?? true
  const session = connected
    ? SESSION
    : { ...SESSION, present: false, detail: 'Not connected. Generate a token and paste the redirect URL to connect.' }

  await page.route('**/api/**', async (route) => {
    const path = new URL(route.request().url()).pathname
    const key = `${route.request().method()} ${path}`
    switch (key) {
      case 'GET /api/config': return route.fulfill(json({ clerkPublishableKey: 'pk_test_x' }))
      case 'GET /api/auth/me': return route.fulfill(json({ username: 'Asha Rao', userId: 'u1' }))
      case 'POST /api/auth/logout': return route.fulfill(json({ ok: true }))
      case 'GET /api/sharekhan/session': return route.fulfill(json(session))
      case 'POST /api/sharekhan/restore':
        return connected ? route.fulfill(json({ session })) : route.fulfill(fail(404, 'No saved Sharekhan credentials for this account.'))
      case 'GET /api/sharekhan/secondary/status': return route.fulfill(json({ ...SESSION, present: false }))
      case 'GET /api/broker/storage-status': return route.fulfill(json({ supabaseConfigured: true, encryptionConfigured: true }))
      case 'GET /api/broker/credentials':
        return route.fulfill(json({ stored: false, apiKey: null, customerId: null, hasSecret: false, hasAccessToken: false, tokenIssuedAt: null }))
      case 'GET /api/companies':
        return options.databaseDown
          ? route.fulfill(fail(503, `Could not read the company table: Market database unreachable (retrying shortly): ${DRIVER}`, 'database_unavailable'))
          : route.fulfill(json({ count: COMPANIES.length, companies: COMPANIES }))
      case 'POST /api/live/watch': return route.fulfill(json({ prices: {}, watching: 0, feed: {} }))
      case 'GET /api/portfolio/holdings': return route.fulfill(json({ rows: HOLDINGS, customerId: '4321' }))
      case 'GET /api/portfolio/positions': return route.fulfill(json({ rows: POSITIONS, customerId: '4321' }))
      case 'GET /api/prediction/symbols': return route.fulfill(json({ symbols: [] }))
      case 'GET /api/prediction/pnl': return route.fulfill(json(PNL))
      case 'GET /api/universe/coverage': return route.fulfill(json({ companies: 2038, withData: 2038, emptyTable: 0, noTable: 0, emptySample: [] }))
      case 'GET /api/ingest/interval': return route.fulfill(json({ interval: '1minute', discovered: true }))
      case 'GET /api/ingest/coverage': return route.fulfill(json({ companies: 2038, tablesPresent: 2115, approxBars: 10_007_560 }))
      case 'GET /api/ingest/progress':
      case 'GET /api/macro/progress':
        return route.fulfill(json({ running: false, phase: 'idle', current: null, inserted: 0, failures: [], error: null, startedAt: null, finishedAt: null }))
      case 'GET /api/session/status':
        return route.fulfill(json({
          clock: MARKET, dataSource: 'live',
          buffer: { bars: 0, recording: [], unresolved: [], pendingBars: 0, barsWritten: 0, barsDropped: 0, lastError: null, running: true },
          reconciliation: { doneToday: false, lastReport: null },
        }))
      default:
        if (path.startsWith('/api/prediction')) return route.fulfill(fail(503, 'The prediction service is not reachable.', 'prediction_service_unreachable'))
        return route.fulfill(fail(404, `e2e: no fixture for ${key}`))
    }
  })

  // The live socket: authenticate, answer subscriptions with a morning of candles, acknowledge watches.
  await page.routeWebSocket('**/ws/market', (ws) => {
    ws.onMessage((raw) => {
      const message = JSON.parse(String(raw)) as { type: string; id?: number; symbol?: string; exchange?: string; timeframe?: string; symbols?: string[] }
      if (message.type === 'auth') {
        ws.send(JSON.stringify({
          type: 'ready', user: 'Asha Rao', market: MARKET, timeframes: ['1m', '3m', '5m', '15m', '30m', '45m', '1h', '1d'],
          limits: { candleSubscriptions: 6, watch: 500, history: 1500 },
        }))
      } else if (message.type === 'subscribe') {
        ws.send(JSON.stringify({
          type: 'snapshot', id: message.id, symbol: message.symbol, exchange: message.exchange, timeframe: message.timeframe,
          candles: candles(), sources: { database: 0, live: 60 }, note: null, quote: null, market: MARKET,
        }))
      } else if (message.type === 'watch') {
        ws.send(JSON.stringify({ type: 'watching', id: message.id, count: message.symbols?.length ?? 0, unresolved: [] }))
      } else if (message.type === 'ping') {
        ws.send(JSON.stringify({ type: 'pong', id: message.id }))
      }
    })
  })
}
