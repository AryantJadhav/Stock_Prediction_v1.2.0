import type { ConnectionState } from './marketStore'
import type {
  Exchange,
  ServerFrame,
  SnapshotFrame,
  Timeframe,
  WatchingFrame,
} from './types'

/**
 * The live connection to /ws/market.
 *
 * - Authenticates with the session token in its FIRST message (never the URL, which ends up in logs).
 * - Reconnects on its own with backoff, and RESENDS every subscription afterwards. The screen asks
 *   for what it wants once; it does not have to notice the connection dropped.
 * - Detects a connection that is open but dead (no frames for too long) by pinging, and replaces it.
 * - Gives up quietly on 4401 (the session is gone): retrying with a dead token would loop for ever.
 */

export class SocketError extends Error {
  readonly code: string | undefined
  constructor(message: string, code?: string) {
    super(message)
    this.name = 'SocketError'
    this.code = code
  }
}

/** The subset of WebSocket this class uses, so tests can substitute a fake. */
export interface WebSocketLike {
  readyState: number
  onopen: ((event: unknown) => void) | null
  onmessage: ((event: { data: unknown }) => void) | null
  onclose: ((event: { code: number; reason?: string }) => void) | null
  onerror: ((event: unknown) => void) | null
  send(data: string): void
  close(code?: number, reason?: string): void
}

export type SocketEvent =
  | { kind: 'state'; state: ConnectionState }
  | { kind: 'frame'; frame: ServerFrame }

export interface MarketSocketOptions {
  url?: string
  getToken: () => string | null
  createSocket?: (url: string) => WebSocketLike
  /** Called when the server says the session is gone (close 4401). */
  onUnauthorised?: () => void
  backoffMs?: readonly number[]
  pingIntervalMs?: number
  /** How long after a ping the connection may stay silent before it is declared dead. */
  silenceMs?: number
  readyTimeoutMs?: number
  requestTimeoutMs?: number
  now?: () => number
}

const OPEN = 1
const CLOSE_UNAUTHORISED = 4401
const CLOSE_FOREIGN_ORIGIN = 4403

interface Pending {
  resolve: (frame: ServerFrame) => void
  reject: (error: Error) => void
  timer: ReturnType<typeof setTimeout>
}

interface Waiter {
  resolve: (frame: SnapshotFrame) => void
  reject: (error: Error) => void
}

interface DesiredCandles {
  symbol: string
  exchange: Exchange
  timeframe: Timeframe
  limit: number
  waiters: Waiter[]
}

const candleKey = (symbol: string, exchange: Exchange, timeframe: Timeframe) => `${exchange}:${symbol}:${timeframe}`

export function defaultSocketUrl(): string {
  const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${scheme}//${location.host}/ws/market`
}

export class MarketSocket {
  private opts: Required<Omit<MarketSocketOptions, 'onUnauthorised' | 'createSocket' | 'url'>> &
    Pick<MarketSocketOptions, 'onUnauthorised' | 'createSocket' | 'url'>
  private ws: WebSocketLike | null = null
  private _state: ConnectionState = 'closed'
  private attempt = 0
  private nextId = 1
  private stopped = true
  private authenticated = false
  private lastFrameAt = 0
  private timers = new Set<ReturnType<typeof setTimeout>>()
  private pingTimer: ReturnType<typeof setInterval> | null = null
  private pending = new Map<string, Pending>()
  private idToCandleKey = new Map<string, string>()
  private desiredCandles = new Map<string, DesiredCandles>()
  private desiredWatch: { symbols: string[]; exchanges: Exchange[] } | null = null
  private watchWaiters: Array<{ resolve: (f: WatchingFrame) => void; reject: (e: Error) => void }> = []
  private listeners = new Set<(event: SocketEvent) => void>()

  constructor(options: MarketSocketOptions) {
    this.opts = {
      getToken: options.getToken,
      backoffMs: options.backoffMs ?? [500, 1000, 2000, 5000, 10000, 15000],
      pingIntervalMs: options.pingIntervalMs ?? 20000,
      silenceMs: options.silenceMs ?? 10000,
      readyTimeoutMs: options.readyTimeoutMs ?? 10000,
      requestTimeoutMs: options.requestTimeoutMs ?? 15000,
      now: options.now ?? (() => Date.now()),
      ...(options.onUnauthorised ? { onUnauthorised: options.onUnauthorised } : {}),
      ...(options.createSocket ? { createSocket: options.createSocket } : {}),
      ...(options.url ? { url: options.url } : {}),
    }
  }

  get state(): ConnectionState {
    return this._state
  }

  on(listener: (event: SocketEvent) => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  // ------------------------------------------------------------ lifecycle

  connect(): void {
    this.stopped = false
    this.open()
  }

  /** Stop for good (sign-out, unmount). Pending requests are rejected; nothing reconnects. */
  close(): void {
    this.stopped = true
    this.clearTimers()
    this.teardownSocket(1000, 'client closing')
    this.rejectAll(new SocketError('The connection was closed.', 'closed'))
    this.setState('closed')
  }

  /** Replace the connection now (e.g. after signing in again with a new token). */
  reconnectNow(): void {
    if (this.stopped) return
    this.clearTimers()
    this.teardownSocket(1000, 'reconnecting')
    this.attempt = 0
    this.open()
  }

  private open(): void {
    this.setState(this.attempt === 0 ? 'connecting' : 'reconnecting')
    this.authenticated = false
    const url = this.opts.url ?? defaultSocketUrl()
    let socket: WebSocketLike
    try {
      socket = this.opts.createSocket ? this.opts.createSocket(url) : (new WebSocket(url) as unknown as WebSocketLike)
    } catch {
      this.scheduleReconnect()
      return
    }
    this.ws = socket
    socket.onopen = () => {
      if (this.ws !== socket) return
      this.lastFrameAt = this.opts.now()
      const token = this.opts.getToken()
      if (!token) {
        this.giveUp()
        return
      }
      this.rawSend({ type: 'auth', token })
      this.later(() => {
        // Open but never said "ready": treat as dead and start over.
        if (this.ws === socket && !this.authenticated) socket.close(4000, 'no ready')
      }, this.opts.readyTimeoutMs)
    }
    socket.onmessage = (event) => {
      if (this.ws === socket) this.onMessage(event.data)
    }
    socket.onerror = () => {
      /* the close event that follows carries the outcome */
    }
    socket.onclose = (event) => {
      if (this.ws !== socket) return
      this.ws = null
      this.authenticated = false
      this.stopPing()
      this.rejectAll(new SocketError('The connection was lost.', 'connection_lost'), true)
      if (this.stopped) return
      if (event.code === CLOSE_UNAUTHORISED) return this.giveUp()
      if (event.code === CLOSE_FOREIGN_ORIGIN) {
        this.setState('closed')
        return
      }
      this.scheduleReconnect()
    }
  }

  private giveUp(): void {
    this.stopped = true
    this.clearTimers()
    this.setState('unauthorised')
    this.opts.onUnauthorised?.()
  }

  private scheduleReconnect(): void {
    if (this.stopped) return
    const delays = this.opts.backoffMs
    const delay = delays[Math.min(this.attempt, delays.length - 1)] ?? 1000
    this.attempt += 1
    this.setState('reconnecting')
    this.later(() => {
      if (!this.stopped) this.open()
    }, delay)
  }

  // ------------------------------------------------------------- incoming

  private onMessage(data: unknown): void {
    this.lastFrameAt = this.opts.now()
    let frame: ServerFrame
    try {
      frame = JSON.parse(String(data)) as ServerFrame
    } catch {
      return
    }
    if (!frame || typeof frame !== 'object' || typeof frame.type !== 'string') return

    if (frame.type === 'ready') {
      this.authenticated = true
      this.attempt = 0
      this.setState('open')
      this.startPing()
      this.replay()
    } else if (frame.type === 'error' && frame.code === 'unauthorised') {
      // The close (4401) follows immediately; nothing more to do here.
    }

    const id = frame.type !== 'ready' && 'id' in frame && frame.id != null ? String(frame.id) : null
    if (id !== null) this.settle(id, frame)
    if (frame.type === 'snapshot') this.resolveSnapshot(frame)
    if (frame.type === 'watching') this.resolveWatching(frame)

    this.emit({ kind: 'frame', frame })
  }

  private settle(id: string, frame: ServerFrame): void {
    const request = this.pending.get(id)
    if (request) {
      clearTimeout(request.timer)
      this.pending.delete(id)
      if (frame.type === 'error') request.reject(new SocketError(frame.message, frame.code))
      else request.resolve(frame)
    }
    if (frame.type === 'error') {
      const key = this.idToCandleKey.get(id)
      if (key) {
        // A refused subscription (unknown symbol, over the limit) must not be replayed forever.
        const desired = this.desiredCandles.get(key)
        this.desiredCandles.delete(key)
        desired?.waiters.forEach((w) => w.reject(new SocketError(frame.message, frame.code)))
      } else if (this.watchIds.has(id)) {
        this.watchWaiters.splice(0).forEach((w) => w.reject(new SocketError(frame.message, frame.code)))
      }
    }
    this.idToCandleKey.delete(id)
    this.watchIds.delete(id)
  }

  private watchIds = new Set<string>()

  private resolveSnapshot(frame: SnapshotFrame): void {
    const desired = this.desiredCandles.get(candleKey(frame.symbol, frame.exchange, frame.timeframe))
    if (!desired) return
    desired.waiters.splice(0).forEach((w) => w.resolve(frame))
  }

  private resolveWatching(frame: WatchingFrame): void {
    this.watchWaiters.splice(0).forEach((w) => w.resolve(frame))
  }

  // ------------------------------------------------------------- outgoing

  private rawSend(message: Record<string, unknown>): boolean {
    const socket = this.ws
    if (!socket || socket.readyState !== OPEN) return false
    try {
      socket.send(JSON.stringify(message))
      return true
    } catch {
      return false
    }
  }

  private send(message: Record<string, unknown>): string | null {
    const id = `r${this.nextId++}`
    return this.rawSend({ ...message, id }) ? id : null
  }

  /** Send a message and resolve with the reply carrying the same id. */
  request(message: Record<string, unknown>): Promise<ServerFrame> {
    return new Promise((resolve, reject) => {
      if (this._state !== 'open') {
        reject(new SocketError('Not connected.', 'not_connected'))
        return
      }
      const id = `r${this.nextId++}`
      const timer = setTimeout(() => {
        this.pending.delete(id)
        reject(new SocketError('The server did not answer in time.', 'timeout'))
      }, this.opts.requestTimeoutMs)
      this.pending.set(id, { resolve, reject, timer })
      if (!this.rawSend({ ...message, id })) {
        clearTimeout(timer)
        this.pending.delete(id)
        reject(new SocketError('Not connected.', 'not_connected'))
      }
    })
  }

  /**
   * Ask for a chart's candles. Resolves with the snapshot; live `update` frames then arrive as
   * events. Safe to call while disconnected: it is sent when the connection is (re)established.
   */
  subscribeCandles(symbol: string, exchange: Exchange, timeframe: Timeframe, limit = 300): Promise<SnapshotFrame> {
    const key = candleKey(symbol, exchange, timeframe)
    return new Promise((resolve, reject) => {
      let desired = this.desiredCandles.get(key)
      if (!desired) {
        desired = { symbol, exchange, timeframe, limit, waiters: [] }
        this.desiredCandles.set(key, desired)
      }
      desired.limit = limit
      desired.waiters.push({ resolve, reject })
      if (this._state === 'open') this.sendSubscribe(key)
    })
  }

  private sendSubscribe(key: string): void {
    const desired = this.desiredCandles.get(key)
    if (!desired) return
    const id = this.send({
      type: 'subscribe',
      symbol: desired.symbol,
      exchange: desired.exchange,
      timeframe: desired.timeframe,
      limit: desired.limit,
    })
    if (id) this.idToCandleKey.set(id, key)
  }

  unsubscribeCandles(symbol: string, exchange: Exchange, timeframe: Timeframe): void {
    const key = candleKey(symbol, exchange, timeframe)
    const desired = this.desiredCandles.get(key)
    if (!desired) return
    this.desiredCandles.delete(key)
    desired.waiters.splice(0).forEach((w) => w.reject(new SocketError('Cancelled.', 'cancelled')))
    if (this._state === 'open') this.send({ type: 'unsubscribe', symbol, exchange, timeframe })
  }

  /** Replace the list of symbols whose quotes are streamed. Remembered across reconnects. */
  watch(symbols: readonly string[], exchanges: readonly Exchange[] = ['NC']): Promise<WatchingFrame> {
    const unique = [...new Set(symbols)]
    this.desiredWatch = { symbols: unique, exchanges: [...exchanges] }
    return new Promise((resolve, reject) => {
      this.watchWaiters.push({ resolve, reject })
      if (this._state === 'open') this.sendWatch()
    })
  }

  private sendWatch(): void {
    if (!this.desiredWatch) return
    const id = this.send({ type: 'watch', symbols: this.desiredWatch.symbols, exchanges: this.desiredWatch.exchanges })
    if (id) this.watchIds.add(id)
  }

  private replay(): void {
    // A new connection starts with nothing subscribed server-side; everything wanted is resent.
    if (this.desiredWatch) this.sendWatch()
    for (const key of this.desiredCandles.keys()) this.sendSubscribe(key)
  }

  // ----------------------------------------------------------- keep-alive

  private startPing(): void {
    this.stopPing()
    this.pingTimer = setInterval(() => {
      const silent = this.opts.now() - this.lastFrameAt
      if (silent > this.opts.pingIntervalMs + this.opts.silenceMs) {
        // Open, but nothing has arrived even in reply to our pings: the path is dead.
        this.ws?.close(4000, 'silent')
        return
      }
      this.rawSend({ type: 'ping' })
    }, this.opts.pingIntervalMs)
  }

  private stopPing(): void {
    if (this.pingTimer !== null) clearInterval(this.pingTimer)
    this.pingTimer = null
  }

  // ------------------------------------------------------------- plumbing

  private setState(state: ConnectionState): void {
    if (this._state === state) return
    this._state = state
    this.emit({ kind: 'state', state })
  }

  private emit(event: SocketEvent): void {
    for (const listener of [...this.listeners]) {
      try {
        listener(event)
      } catch (error) {
        console.error('socket listener failed', error)
      }
    }
  }

  private later(fn: () => void, ms: number): void {
    const timer = setTimeout(() => {
      this.timers.delete(timer)
      fn()
    }, ms)
    this.timers.add(timer)
  }

  private clearTimers(): void {
    this.timers.forEach((t) => clearTimeout(t))
    this.timers.clear()
    this.stopPing()
  }

  private teardownSocket(code: number, reason: string): void {
    const socket = this.ws
    this.ws = null
    this.authenticated = false
    if (socket) {
      socket.onopen = socket.onmessage = socket.onclose = socket.onerror = null
      try {
        socket.close(code, reason)
      } catch {
        /* already closed */
      }
    }
  }

  /** Reject in-flight requests. Wanted subscriptions survive (`keepDesired`) and are replayed. */
  private rejectAll(error: Error, keepDesired = false): void {
    for (const request of this.pending.values()) {
      clearTimeout(request.timer)
      request.reject(error)
    }
    this.pending.clear()
    this.idToCandleKey.clear()
    this.watchIds.clear()
    if (!keepDesired) {
      this.desiredCandles.forEach((d) => d.waiters.splice(0).forEach((w) => w.reject(error)))
      this.desiredCandles.clear()
      this.watchWaiters.splice(0).forEach((w) => w.reject(error))
      this.desiredWatch = null
    }
  }
}
