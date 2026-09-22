import { render } from '@testing-library/react'
import type { ReactElement } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { vi } from 'vitest'
import { BrokerProvider } from '../lib/broker'
import { MarketProvider } from '../lib/market'
import type { MarketSocket, SocketEvent } from '../lib/marketSocket'
import type { ConnectionState } from '../lib/marketStore'
import type { Candle, CandleUpdate, Exchange, MarketState, Quote, ServerFrame, SnapshotFrame, Timeframe } from '../lib/types'

/** A stand-in for MarketSocket that records what the UI asks for and lets a test push frames. */
export class FakeSocket {
  state: ConnectionState = 'open'
  listeners = new Set<(event: SocketEvent) => void>()
  subscribed: Array<{ symbol: string; exchange: Exchange; timeframe: Timeframe; limit: number }> = []
  unsubscribed: Array<{ symbol: string; exchange: Exchange; timeframe: Timeframe }> = []
  watches: Array<{ symbols: readonly string[]; exchanges: readonly Exchange[] }> = []
  subscribeError: (Error & { code?: string }) | null = null
  connected = 0
  closed = 0

  connect() {
    this.connected += 1
  }
  close() {
    this.closed += 1
  }
  on(listener: (event: SocketEvent) => void) {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }
  subscribeCandles(symbol: string, exchange: Exchange, timeframe: Timeframe, limit = 300) {
    this.subscribed.push({ symbol, exchange, timeframe, limit })
    return this.subscribeError ? Promise.reject(this.subscribeError) : new Promise<SnapshotFrame>(() => undefined)
  }
  unsubscribeCandles(symbol: string, exchange: Exchange, timeframe: Timeframe) {
    this.unsubscribed.push({ symbol, exchange, timeframe })
  }
  watch(symbols: readonly string[], exchanges: readonly Exchange[] = ['NC']) {
    this.watches.push({ symbols: [...symbols], exchanges: [...exchanges] })
    return Promise.resolve({ type: 'watching' as const, count: symbols.length, unresolved: [] })
  }
  // ---- test controls
  emit(event: SocketEvent) {
    for (const listener of [...this.listeners]) listener(event)
  }
  frame(frame: ServerFrame) {
    this.emit({ kind: 'frame', frame })
  }
  setState(state: ConnectionState) {
    this.state = state
    this.emit({ kind: 'state', state })
  }
  asSocket(): MarketSocket {
    return this as unknown as MarketSocket
  }
}

export const MARKET: MarketState = {
  now: '2026-09-21T10:00:00', state: 'OPEN', tradingDay: true, useLiveData: true, minutesRemaining: 330, holidaysLoaded: 0,
}

export const candle = (time: number, close = 100, extra: Partial<Candle> = {}): Candle => ({
  time, iso: `2026-09-21T09:${String(15 + (time % 40)).padStart(2, '0')}`, open: close, high: close + 1, low: close - 1, close, volume: 10, ticks: 1, ...extra,
})

export const candleUpdate = (time: number, close: number, symbol = 'RELIANCE', timeframe: Timeframe = '5m'): CandleUpdate => ({
  ...candle(time, close), symbol, exchange: 'NC', timeframe,
})

export const snapshot = (candles: Candle[], symbol = 'RELIANCE', timeframe: Timeframe = '5m', note: string | null = null): SnapshotFrame => ({
  type: 'snapshot', symbol, exchange: 'NC', timeframe, candles, sources: { database: candles.length, live: 0 }, note, quote: null, market: MARKET,
})

export const quote = (symbol: string, ltp: number, extra: Partial<Quote> = {}, exchange: Exchange = 'NC'): Quote => ({
  symbol, exchange, ltp, previousClose: 100, change: ltp - 100, changePct: ltp - 100, open: 99, high: 105, low: 98, volume: 12345,
  asOf: '21/09/2026 10:00:05', receivedAt: null, ...extra,
})

/** Route-based fetch mock: keys are "METHOD /path" (query string ignored). Unlisted calls fail loudly. */
export function mockApi(routes: Record<string, unknown | ((body: unknown) => unknown)>) {
  const calls: Array<{ key: string; body: unknown }> = []
  const fetchMock = vi.fn(async (input: string, init?: RequestInit) => {
    const key = `${init?.method ?? 'GET'} ${String(input).split('?')[0]}`
    const body = init?.body ? JSON.parse(String(init.body)) : undefined
    calls.push({ key, body })
    if (!(key in routes)) throw new Error(`unmocked request: ${key}`)
    const handler = routes[key]
    const result = typeof handler === 'function' ? (handler as (b: unknown) => unknown)(body) : handler
    if (result instanceof Response) return result
    return new Response(JSON.stringify(result), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })
  vi.stubGlobal('fetch', fetchMock)
  return { calls, fetchMock, count: (key: string) => calls.filter((c) => c.key === key).length }
}

export const errorResponse = (status: number, message: string, code?: string) =>
  new Response(JSON.stringify({ message, status, ...(code ? { code } : {}) }), { status, headers: { 'Content-Type': 'application/json' } })

export const SESSION = {
  present: true, issuedAt: '2026-09-21T09:00:00+05:30', expiredLikely: false, minutesRemaining: 300,
  detail: 'Active until 11:59 PM IST today — about 5h 0m left.', configured: true, hasSecret: true, customerId: '4321',
}

export function renderApp(ui: ReactElement, opts: { socket?: FakeSocket; route?: string; broker?: boolean } = {}) {
  const socket = opts.socket ?? new FakeSocket()
  const wrap = (node: ReactElement) => (
    <MemoryRouter initialEntries={[opts.route ?? '/']}>
      <MarketProvider socket={socket.asSocket()}>{opts.broker ? <BrokerProvider>{node}</BrokerProvider> : node}</MarketProvider>
    </MemoryRouter>
  )
  const result = render(wrap(ui))
  // rerender must keep the providers, or the new tree would have no market context.
  return { ...result, socket, rerender: (next: ReactElement) => result.rerender(wrap(next)) }
}
