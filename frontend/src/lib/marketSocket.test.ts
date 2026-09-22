import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MarketSocket, SocketError, type SocketEvent, type WebSocketLike } from './marketSocket'
import type { Candle, MarketState, ServerFrame } from './types'

class FakeWS implements WebSocketLike {
  static all: FakeWS[] = []
  readyState = 0
  onopen: ((e: unknown) => void) | null = null
  onmessage: ((e: { data: unknown }) => void) | null = null
  onclose: ((e: { code: number; reason?: string }) => void) | null = null
  onerror: ((e: unknown) => void) | null = null
  sent: Array<Record<string, unknown>> = []
  closedWith: number | null = null

  constructor(public url: string) {
    FakeWS.all.push(this)
  }
  static get last(): FakeWS {
    const ws = FakeWS.all[FakeWS.all.length - 1]
    if (!ws) throw new Error('no socket created')
    return ws
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data) as Record<string, unknown>)
  }
  close(code = 1000): void {
    this.closedWith = code
    this.readyState = 3
    // like a real socket: the close event fires after close() is called by the client
    queueMicrotask(() => this.onclose?.({ code }))
  }
  // ---- test-side controls
  open(): void {
    this.readyState = 1
    this.onopen?.({})
  }
  server(frame: unknown): void {
    this.onmessage?.({ data: typeof frame === 'string' ? frame : JSON.stringify(frame) })
  }
  serverClose(code: number): void {
    this.readyState = 3
    this.onclose?.({ code })
  }
  ofType(type: string): Array<Record<string, unknown>> {
    return this.sent.filter((m) => m.type === type)
  }
}

const market: MarketState = {
  now: '2026-09-21T10:00:00', state: 'OPEN', tradingDay: true, useLiveData: true, minutesRemaining: 330, holidaysLoaded: 0,
}
const ready = { type: 'ready', user: 'Asha', market, timeframes: ['1m'], limits: { candleSubscriptions: 20, watch: 1000, history: 1500 } }
const candle: Candle = { time: 1, iso: '2026-09-21T09:15', open: 1, high: 1, low: 1, close: 1, volume: 0, ticks: 1 }
const snapshot = (symbol = 'RELIANCE', timeframe = '1m', id?: string) => ({
  type: 'snapshot', id, symbol, exchange: 'NC', timeframe, candles: [candle], sources: { database: 1, live: 0 }, note: null, quote: null, market,
})

let token: string | null
let events: SocketEvent[]
let onUnauthorised: ReturnType<typeof vi.fn>

function make(extra: Partial<ConstructorParameters<typeof MarketSocket>[0]> = {}) {
  const socket = new MarketSocket({
    url: 'ws://test/ws/market',
    getToken: () => token,
    createSocket: (url) => new FakeWS(url),
    onUnauthorised: onUnauthorised as unknown as () => void,
    backoffMs: [100, 200, 400],
    pingIntervalMs: 1000,
    silenceMs: 500,
    readyTimeoutMs: 800,
    requestTimeoutMs: 2000,
    ...extra,
  })
  socket.on((e) => events.push(e))
  return socket
}

/** Connect and complete the handshake. */
function establish(socket: MarketSocket): FakeWS {
  socket.connect()
  const ws = FakeWS.last
  ws.open()
  ws.server(ready)
  return ws
}

beforeEach(() => {
  vi.useFakeTimers()
  FakeWS.all = []
  token = 'tok-abc'
  events = []
  onUnauthorised = vi.fn()
})
afterEach(() => {
  vi.useRealTimers()
})

const states = () => events.filter((e): e is Extract<SocketEvent, { kind: 'state' }> => e.kind === 'state').map((e) => e.state)
const frames = (type: string) =>
  events.filter((e): e is Extract<SocketEvent, { kind: 'frame' }> => e.kind === 'frame' && e.frame.type === type)

describe('connecting and authenticating', () => {
  it('sends the token in the first message, never in the URL', () => {
    const socket = make()
    socket.connect()
    const ws = FakeWS.last
    expect(ws.url).toBe('ws://test/ws/market')
    expect(ws.url).not.toContain('tok-abc')
    ws.open()
    expect(ws.sent).toEqual([{ type: 'auth', token: 'tok-abc' }])
  })

  it('is connecting until the server says ready, then open', () => {
    const socket = make()
    socket.connect()
    FakeWS.last.open()
    expect(socket.state).toBe('connecting')
    FakeWS.last.server(ready)
    expect(socket.state).toBe('open')
    expect(states()).toEqual(['connecting', 'open'])
  })

  it('with no session token gives up at once instead of retrying', () => {
    token = null
    const socket = make()
    socket.connect()
    FakeWS.last.open()
    expect(socket.state).toBe('unauthorised')
    expect(onUnauthorised).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(60_000)
    expect(FakeWS.all).toHaveLength(1)
  })

  it('a server that accepts the connection but never says ready is replaced', () => {
    const socket = make()
    socket.connect()
    FakeWS.last.open()
    vi.advanceTimersByTime(800)
    expect(FakeWS.last.closedWith).toBe(4000)
  })

  it('ignores malformed and unknown frames', () => {
    const socket = make()
    const ws = establish(socket)
    ws.server('not json')
    ws.server('[1,2]')
    ws.server({ no: 'type' })
    ws.server(42)
    expect(socket.state).toBe('open')
    expect(frames('update')).toHaveLength(0)
  })
})

describe('reconnecting', () => {
  it('reconnects with growing backoff and reports reconnecting', async () => {
    const socket = make()
    const first = establish(socket)
    first.serverClose(1006)
    expect(socket.state).toBe('reconnecting')
    vi.advanceTimersByTime(99)
    expect(FakeWS.all).toHaveLength(1)
    vi.advanceTimersByTime(1)
    expect(FakeWS.all).toHaveLength(2)            // after 100 ms

    FakeWS.last.serverClose(1006)                 // fails before ready: next delay is longer
    vi.advanceTimersByTime(199)
    expect(FakeWS.all).toHaveLength(2)
    vi.advanceTimersByTime(1)
    expect(FakeWS.all).toHaveLength(3)            // after 200 ms

    FakeWS.last.serverClose(1006)
    vi.advanceTimersByTime(399)
    expect(FakeWS.all).toHaveLength(3)
    vi.advanceTimersByTime(1)
    expect(FakeWS.all).toHaveLength(4)            // after 400 ms
    FakeWS.last.serverClose(1006)
    vi.advanceTimersByTime(400)                   // the last delay repeats; it does not grow without bound
    expect(FakeWS.all).toHaveLength(5)
  })

  it('resets the backoff once a connection is established', () => {
    const socket = make()
    establish(socket).serverClose(1006)
    vi.advanceTimersByTime(100)
    FakeWS.last.serverClose(1006)                 // second failure -> 200 next
    vi.advanceTimersByTime(200)
    FakeWS.last.open()
    FakeWS.last.server(ready)                     // success
    FakeWS.last.serverClose(1006)
    vi.advanceTimersByTime(100)                   // back to the shortest delay
    expect(FakeWS.all).toHaveLength(4)
  })

  it('re-sends the token on every new connection', () => {
    const socket = make()
    establish(socket).serverClose(1006)
    vi.advanceTimersByTime(100)
    FakeWS.last.open()
    expect(FakeWS.last.sent[0]).toEqual({ type: 'auth', token: 'tok-abc' })
  })

  it('stops for good when the session is gone (4401) and says so', () => {
    const socket = make()
    establish(socket).serverClose(4401)
    expect(socket.state).toBe('unauthorised')
    expect(onUnauthorised).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(60_000)
    expect(FakeWS.all).toHaveLength(1)
  })

  it('does not hammer the server after a foreign-origin refusal (4403)', () => {
    const socket = make()
    socket.connect()
    FakeWS.last.serverClose(4403)
    vi.advanceTimersByTime(60_000)
    expect(FakeWS.all).toHaveLength(1)
    expect(socket.state).toBe('closed')
  })

  it('events from a replaced socket cannot trigger a second reconnect or corrupt state', () => {
    const socket = make()
    const old = establish(socket)
    socket.reconnectNow()
    const fresh = FakeWS.last
    expect(fresh).not.toBe(old)
    old.serverClose(1006)                         // a late close from the abandoned connection
    old.server({ type: 'update', serverTime: 1, quotes: [], candles: [] })
    vi.advanceTimersByTime(10_000)
    expect(FakeWS.all).toHaveLength(2)
    expect(frames('update')).toHaveLength(0)
  })

  it('reconnectNow() opens a new connection immediately with the current token', () => {
    const socket = make()
    establish(socket)
    token = 'tok-new'
    socket.reconnectNow()
    FakeWS.last.open()
    expect(FakeWS.last.sent[0]).toEqual({ type: 'auth', token: 'tok-new' })
  })
})

describe('subscriptions', () => {
  it('sends a chart subscription and resolves with the snapshot', async () => {
    const socket = make()
    const ws = establish(socket)
    const pending = socket.subscribeCandles('RELIANCE', 'NC', '5m', 120)
    const sent = ws.ofType('subscribe')[0]!
    expect(sent).toMatchObject({ symbol: 'RELIANCE', exchange: 'NC', timeframe: '5m', limit: 120 })
    ws.server(snapshot('RELIANCE', '5m', sent.id as string))
    await expect(pending).resolves.toMatchObject({ symbol: 'RELIANCE', timeframe: '5m' })
    expect(frames('snapshot')).toHaveLength(1)
  })

  it('asking while disconnected is remembered and sent once connected', async () => {
    const socket = make()
    socket.connect()
    const pending = socket.subscribeCandles('TCS', 'NC', '1m')
    const ws = FakeWS.last
    ws.open()
    expect(ws.ofType('subscribe')).toHaveLength(0)         // not authenticated yet: nothing sent
    ws.server(ready)
    expect(ws.ofType('subscribe')).toHaveLength(1)
    ws.server(snapshot('TCS'))
    await expect(pending).resolves.toBeTruthy()
  })

  it('RESENDS every subscription and the watch list after a reconnect', async () => {
    const socket = make()
    const ws = establish(socket)
    void socket.subscribeCandles('RELIANCE', 'NC', '1m')
    void socket.subscribeCandles('RELIANCE', 'NC', '15m')
    void socket.watch(['TCS', 'INFY'], ['NC', 'BC'])
    ws.serverClose(1006)
    vi.advanceTimersByTime(100)
    const again = FakeWS.last
    again.open()
    again.server(ready)
    expect(again.ofType('watch')).toEqual([expect.objectContaining({ symbols: ['TCS', 'INFY'], exchanges: ['NC', 'BC'] })])
    expect(again.ofType('subscribe').map((m) => m.timeframe).sort()).toEqual(['15m', '1m'])
  })

  it('does not resend a subscription that was cancelled', () => {
    const socket = make()
    const ws = establish(socket)
    const pending = socket.subscribeCandles('RELIANCE', 'NC', '1m')
    pending.catch(() => undefined)
    socket.unsubscribeCandles('RELIANCE', 'NC', '1m')
    expect(ws.ofType('unsubscribe')).toHaveLength(1)
    ws.serverClose(1006)
    vi.advanceTimersByTime(100)
    FakeWS.last.open()
    FakeWS.last.server(ready)
    expect(FakeWS.last.ofType('subscribe')).toHaveLength(0)
  })

  it('cancelling rejects the waiter with a recognisable cancelled error', async () => {
    const socket = make()
    establish(socket)
    const pending = socket.subscribeCandles('RELIANCE', 'NC', '1m')
    socket.unsubscribeCandles('RELIANCE', 'NC', '1m')
    await expect(pending).rejects.toMatchObject({ code: 'cancelled' })
  })

  it('a refused subscription rejects with the server message and is NOT replayed', async () => {
    const socket = make()
    const ws = establish(socket)
    const pending = socket.subscribeCandles('NOPE', 'NC', '1m')
    const id = ws.ofType('subscribe')[0]!.id
    ws.server({ type: 'error', id, message: 'Unknown symbol NOPE on NC.' })
    await expect(pending).rejects.toThrow('Unknown symbol NOPE on NC.')
    ws.serverClose(1006)
    vi.advanceTimersByTime(100)
    FakeWS.last.open()
    FakeWS.last.server(ready)
    expect(FakeWS.last.ofType('subscribe')).toHaveLength(0)
  })

  it('a replayed snapshot after reconnect reaches listeners even though nobody is waiting', () => {
    const socket = make()
    const ws = establish(socket)
    void socket.subscribeCandles('RELIANCE', 'NC', '1m')
    ws.server(snapshot())
    ws.serverClose(1006)
    vi.advanceTimersByTime(100)
    FakeWS.last.open()
    FakeWS.last.server(ready)
    FakeWS.last.server(snapshot())
    expect(frames('snapshot')).toHaveLength(2)
  })

  it('watch() uses the latest list and resolves on the watching reply', async () => {
    const socket = make()
    const ws = establish(socket)
    const pending = socket.watch(['A', 'B', 'A'])
    const sent = ws.ofType('watch')[0]!
    expect(sent.symbols).toEqual(['A', 'B'])                 // de-duplicated
    expect(sent.exchanges).toEqual(['NC'])
    ws.server({ type: 'watching', id: sent.id, count: 2, unresolved: [] })
    await expect(pending).resolves.toMatchObject({ count: 2 })
  })

  it('an over-limit watch is rejected with the reason', async () => {
    const socket = make()
    const ws = establish(socket)
    const pending = socket.watch(['A'])
    ws.server({ type: 'error', id: ws.ofType('watch')[0]!.id, message: 'At most 3 symbols per watch.' })
    await expect(pending).rejects.toThrow('At most 3 symbols')
  })
})

describe('requests', () => {
  it('matches a reply to its request by id', async () => {
    const socket = make()
    const ws = establish(socket)
    const pending = socket.request({ type: 'ping' })
    const id = ws.ofType('ping')[0]!.id
    ws.server({ type: 'pong', id })
    await expect(pending).resolves.toMatchObject({ type: 'pong' })
  })

  it('rejects with the server error and its code', async () => {
    const socket = make()
    const ws = establish(socket)
    const pending = socket.request({ type: 'teleport' })
    ws.server({ type: 'error', id: ws.ofType('teleport')[0]!.id, message: 'Unknown message type', code: 'x' })
    await expect(pending).rejects.toMatchObject({ message: 'Unknown message type', code: 'x' })
  })

  it('times out instead of waiting for ever', async () => {
    const socket = make()
    establish(socket)
    const pending = socket.request({ type: 'ping' })
    const assertion = expect(pending).rejects.toMatchObject({ code: 'timeout' })
    vi.advanceTimersByTime(2000)
    await assertion
  })

  it('refuses when not connected, and fails in-flight requests when the connection drops', async () => {
    const socket = make()
    await expect(socket.request({ type: 'ping' })).rejects.toMatchObject({ code: 'not_connected' })
    const ws = establish(socket)
    const pending = socket.request({ type: 'ping' })
    ws.serverClose(1006)
    await expect(pending).rejects.toBeInstanceOf(SocketError)
  })
})

describe('keeping the connection honest', () => {
  it('pings at the interval', () => {
    const socket = make()
    const ws = establish(socket)
    vi.advanceTimersByTime(1000)
    expect(ws.ofType('ping')).toHaveLength(1)
    ws.server({ type: 'pong' })
    vi.advanceTimersByTime(1000)
    expect(ws.ofType('ping')).toHaveLength(2)
  })

  it('replaces a connection that is open but has gone silent', () => {
    const socket = make()
    const ws = establish(socket)
    vi.advanceTimersByTime(1000)                 // ping 1, no reply
    vi.advanceTimersByTime(1000)                 // ping 2, still nothing (1500ms tolerated)
    vi.advanceTimersByTime(1000)
    expect(ws.closedWith).toBe(4000)
  })

  it('any traffic counts as alive, not just pongs', () => {
    const socket = make()
    const ws = establish(socket)
    for (let i = 0; i < 6; i++) {
      vi.advanceTimersByTime(1000)
      ws.server({ type: 'update', serverTime: i, quotes: [], candles: [] })
    }
    expect(ws.closedWith).toBeNull()
  })

  it('stops pinging once closed', () => {
    const socket = make()
    const ws = establish(socket)
    socket.close()
    const before = ws.sent.length
    vi.advanceTimersByTime(10_000)
    expect(ws.sent.length).toBe(before)
  })
})

describe('closing', () => {
  it('close() stops reconnecting and rejects everything outstanding', async () => {
    const socket = make()
    const ws = establish(socket)
    const chart = socket.subscribeCandles('RELIANCE', 'NC', '1m')
    const request = socket.request({ type: 'ping' })
    void ws
    socket.close()
    await expect(chart).rejects.toMatchObject({ code: 'closed' })
    await expect(request).rejects.toMatchObject({ code: 'closed' })
    vi.advanceTimersByTime(60_000)
    expect(FakeWS.all).toHaveLength(1)
    expect(socket.state).toBe('closed')
  })

  it('a socket that cannot even be created retries rather than crashing', () => {
    let attempts = 0
    const socket = make({
      createSocket: (url) => {
        attempts += 1
        if (attempts === 1) throw new Error('blocked')
        return new FakeWS(url)
      },
    })
    socket.connect()
    expect(socket.state).toBe('reconnecting')
    vi.advanceTimersByTime(100)
    expect(attempts).toBe(2)
  })

  it('a throwing listener does not break the others or the connection', () => {
    const socket = make()
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    socket.on(() => {
      throw new Error('bad listener')
    })
    const seen: ServerFrame[] = []
    socket.on((e) => e.kind === 'frame' && seen.push(e.frame))
    const ws = establish(socket)
    ws.server({ type: 'update', serverTime: 1, quotes: [], candles: [] })
    expect(seen.some((f) => f.type === 'update')).toBe(true)
    expect(socket.state).toBe('open')
    expect(error).toHaveBeenCalled()
  })
})
