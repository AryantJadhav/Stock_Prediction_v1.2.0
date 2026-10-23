import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, api, messageOf } from './api'
import { CandleBuffer } from './candleBuffer'
import { DASH, clockTime, duration, integer, isNum, percent, price, signed, toNumber, tone, volume } from './format'
import { MarketStore, quoteKey } from './marketStore'
import { clearSession, getToken, getUserName, onSessionLost, setSession } from './session'
import type { Candle, MarketState, Quote } from './types'

const candle = (time: number, close = 100, extra: Partial<Candle> = {}): Candle => ({
  time,
  iso: `t${time}`,
  open: close,
  high: close,
  low: close,
  close,
  volume: 0,
  ticks: 1,
  ...extra,
})

const quote = (symbol: string, ltp: number, exchange: 'NC' | 'BC' = 'NC'): Quote => ({
  symbol,
  exchange,
  ltp,
  previousClose: 100,
  change: ltp - 100,
  changePct: ltp - 100,
  open: null,
  high: null,
  low: null,
  volume: null,
  asOf: null,
  receivedAt: null,
})

// ================================================================= format

describe('format', () => {
  it('uses Indian digit grouping', () => {
    expect(price(1234567.891)).toBe('12,34,567.89')
    expect(integer(1234567)).toBe('12,34,567')
  })

  it('never turns a missing value into a zero', () => {
    for (const fn of [price, integer, volume, percent, signed]) {
      expect(fn(null)).toBe(DASH)
      expect(fn(undefined)).toBe(DASH)
      expect(fn(Number.NaN)).toBe(DASH)
      expect(fn(Number.POSITIVE_INFINITY)).toBe(DASH)
    }
    expect(price(0)).toBe('0.00')
  })

  it('signs changes explicitly, with a real minus sign', () => {
    expect(signed(1.5)).toBe('+1.50')
    expect(signed(-1.5)).toBe('−1.50')
    expect(signed(0)).toBe('0.00')
    expect(percent(-0.456)).toBe('−0.46%')
    expect(percent(2)).toBe('+2.00%')
  })

  it('colours by direction and leaves unknown and zero neutral', () => {
    expect(tone(1)).toBe('up')
    expect(tone(-0.01)).toBe('down')
    expect(tone(0)).toBe('flat')
    expect(tone(null)).toBe('flat')
    expect(tone(Number.NaN)).toBe('flat')
  })

  it('abbreviates large volumes in lakhs and crores but keeps small ones exact', () => {
    expect(volume(9999)).toBe('9,999')
    expect(volume(250000)).toMatch(/2\.5L/)
    expect(volume(12000000)).toMatch(/1\.2Cr/)
  })

  it('formats durations', () => {
    expect(duration(205)).toBe('3h 25m')
    expect(duration(45)).toBe('45m')
    expect(duration(0)).toBe('0m')
    expect(duration(-5)).toBe('0m')
  })

  it("extracts the clock from Sharekhan's day-first timestamps", () => {
    expect(clockTime('09/09/2026 14:05:12')).toBe('14:05:12')
    expect(clockTime(null)).toBe(DASH)
    expect(clockTime('no time here')).toBe('no time here')
  })

  it('parses the numbers the broker sends as numbers or as strings', () => {
    expect(toNumber(12.5)).toBe(12.5)
    expect(toNumber('1,234.50')).toBe(1234.5)
    expect(toNumber(' 7 ')).toBe(7)
    for (const bad of ['', '  ', 'n/a', null, undefined, {}, [], Number.NaN, true]) expect(toNumber(bad)).toBeNull()
    expect(isNum('5')).toBe(false)
  })
})

// =========================================================== candle buffer

describe('CandleBuffer', () => {
  it('sorts and de-duplicates a snapshot, the later duplicate winning', () => {
    const buffer = new CandleBuffer()
    buffer.setAll([candle(3), candle(1), candle(2), candle(2, 999)])
    expect(buffer.all().map((c) => c.time)).toEqual([1, 2, 3])
    expect(buffer.all()[1]?.close).toBe(999)
  })

  it('appends a newer bar and updates the one still forming', () => {
    const buffer = new CandleBuffer()
    buffer.setAll([candle(1), candle(2)])
    expect(buffer.apply(candle(3))).toBe('append')
    expect(buffer.apply(candle(3, 105))).toBe('update-last')
    expect(buffer.last?.close).toBe(105)
    expect(buffer.size).toBe(3)
  })

  it('needs a rewrite for an older bar, because chart.update() refuses to go back', () => {
    const buffer = new CandleBuffer()
    buffer.setAll([candle(1), candle(2), candle(3)])
    expect(buffer.apply(candle(2, 50))).toBe('rewrite')
    expect(buffer.all().map((c) => c.close)).toEqual([100, 50, 100])
  })

  it('slots a missing older bar in order', () => {
    const buffer = new CandleBuffer()
    buffer.setAll([candle(1), candle(3), candle(5)])
    expect(buffer.apply(candle(2))).toBe('rewrite')
    expect(buffer.apply(candle(4))).toBe('rewrite')
    expect(buffer.all().map((c) => c.time)).toEqual([1, 2, 3, 4, 5])
  })

  it('starts empty and handles the first bar', () => {
    const buffer = new CandleBuffer()
    expect(buffer.last).toBeUndefined()
    expect(buffer.apply(candle(10))).toBe('append')
    buffer.clear()
    expect(buffer.size).toBe(0)
  })

  it('stays sorted and unique under any arrival order', () => {
    const buffer = new CandleBuffer()
    const times = [5, 1, 9, 3, 7, 2, 8, 4, 6, 3, 9, 1]
    times.forEach((t) => buffer.apply(candle(t, t)))
    const seen = buffer.all().map((c) => c.time)
    expect(seen).toEqual([...new Set(times)].sort((a, b) => a - b))
  })
})

// ================================================================= store

describe('MarketStore', () => {
  it('notifies only the subscribers of the key that ticked', () => {
    const store = new MarketStore()
    const reliance = vi.fn()
    const tcs = vi.fn()
    store.subscribeQuote(quoteKey('RELIANCE'), reliance)
    store.subscribeQuote(quoteKey('TCS'), tcs)
    store.applyQuotes([quote('RELIANCE', 101)])
    expect(reliance).toHaveBeenCalledTimes(1)
    expect(tcs).not.toHaveBeenCalled()
    expect(store.getQuote('NC:RELIANCE')?.ltp).toBe(101)
  })

  it('keeps NSE and BSE quotes of the same symbol apart', () => {
    const store = new MarketStore()
    store.applyQuotes([quote('TCS', 1, 'NC'), quote('TCS', 2, 'BC')])
    expect(store.getQuote(quoteKey('TCS', 'NC'))?.ltp).toBe(1)
    expect(store.getQuote(quoteKey('TCS', 'BC'))?.ltp).toBe(2)
  })

  it('stops notifying after unsubscribe and cleans up its bookkeeping', () => {
    const store = new MarketStore()
    const listener = vi.fn()
    const stop = store.subscribeQuote('NC:A', listener)
    stop()
    store.applyQuotes([quote('A', 1)])
    expect(listener).not.toHaveBeenCalled()
  })

  it('hands React a NEW snapshot object only when something visible changed', () => {
    const store = new MarketStore()
    const listener = vi.fn()
    store.subscribe(listener)
    const first = store.getSnapshot()
    store.setConnection('connecting')                     // unchanged
    store.setFeed('live', 'Live market data.')
    const second = store.getSnapshot()
    expect(second).not.toBe(first)
    store.setFeed('live', 'Live market data.')            // identical: no churn
    expect(store.getSnapshot()).toBe(second)
    expect(listener).toHaveBeenCalledTimes(1)
  })

  it('ignores market updates that only advance the clock', () => {
    const store = new MarketStore()
    const market: MarketState = {
      now: '2026-09-21T10:00:00', state: 'OPEN', tradingDay: true, useLiveData: true, minutesRemaining: 330, holidaysLoaded: 0,
    }
    store.setMarket(market)
    const held = store.getSnapshot()
    store.setMarket({ ...market, now: '2026-09-21T10:00:01' })
    expect(store.getSnapshot()).toBe(held)
    store.setMarket({ ...market, minutesRemaining: 329 })
    expect(store.getSnapshot()).not.toBe(held)
  })

  it('clears everything on sign-out', () => {
    const store = new MarketStore()
    store.applyQuotes([quote('A', 1)])
    store.setConnection('open')
    store.clear()
    expect(store.getQuote('NC:A')).toBeUndefined()
    expect(store.getSnapshot().connection).toBe('connecting')
  })
})

// ================================================================ session

describe('session', () => {
  it('stores and clears the token and name', () => {
    expect(getToken()).toBeNull()
    setSession('tok', 'Asha')
    expect(getToken()).toBe('tok')
    expect(getUserName()).toBe('Asha')
    clearSession()
    expect(getToken()).toBeNull()
  })
})

// ==================================================================== api

describe('api', () => {
  const fetchMock = vi.fn()
  beforeEach(() => {
    vi.stubGlobal('fetch', fetchMock)
    fetchMock.mockReset()
  })
  afterEach(() => vi.unstubAllGlobals())

  const json = (status: number, body: unknown) =>
    new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

  it('sends the bearer token and a JSON body', async () => {
    setSession('tok-1', 'A')
    fetchMock.mockResolvedValue(json(200, { ok: true }))
    await api('/api/x', { method: 'POST', body: { a: 1 } })
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('/api/x')
    expect(init.headers).toMatchObject({ Authorization: 'Bearer tok-1', 'Content-Type': 'application/json' })
    expect(init.body).toBe('{"a":1}')
  })

  it("passes the backend's own message and code through untouched", async () => {
    fetchMock.mockResolvedValue(json(428, { message: 'Save the API key first.', status: 428, code: 'broker_not_configured' }))
    const error = await api('/api/x').catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ status: 428, message: 'Save the API key first.', code: 'broker_not_configured' })
  })

  it('a 401 means the session is gone: it clears it and tells the app why', async () => {
    setSession('tok', 'A')
    const lost = vi.fn()
    const stop = onSessionLost(lost)
    fetchMock.mockResolvedValue(json(401, { message: 'Not signed in', status: 401 }))
    await expect(api('/api/x')).rejects.toBeInstanceOf(ApiError)
    expect(lost).toHaveBeenCalledWith('session-expired')
    expect(getToken()).toBeNull()
    stop()
  })

  it('but the sign-in exchange itself may fail with 401 without ending a session', async () => {
    setSession('tok', 'A')
    const lost = vi.fn()
    const stop = onSessionLost(lost)
    fetchMock.mockResolvedValue(json(401, { message: 'Session token expired', status: 401 }))
    await expect(api('/api/auth/clerk', { method: 'POST', body: {}, anonymous: true })).rejects.toThrow('Session token expired')
    expect(lost).not.toHaveBeenCalled()
    expect(getToken()).toBe('tok')
    const init = fetchMock.mock.calls[0]?.[1] as RequestInit | undefined
    expect(init).toBeDefined()
    expect(init?.headers).not.toHaveProperty('Authorization')
    stop()
  })

  it('does not treat a broker rejection (502 + code) as a lost app session', async () => {
    setSession('tok', 'A')
    const lost = vi.fn()
    const stop = onSessionLost(lost)
    fetchMock.mockResolvedValue(json(502, { message: 'Sharekhan rejected the request', code: 'broker_token_rejected' }))
    await expect(api('/api/portfolio/holdings')).rejects.toMatchObject({ code: 'broker_token_rejected' })
    expect(lost).not.toHaveBeenCalled()
    stop()
  })

  it('explains an unreachable backend', async () => {
    fetchMock.mockRejectedValue(new TypeError('Failed to fetch'))
    await expect(api('/api/x')).rejects.toMatchObject({ code: 'backend_unreachable', status: 0 })
  })

  it('summarises an HTML error page instead of dumping it', async () => {
    fetchMock.mockResolvedValue(new Response('<html><body><h1>Bad gateway</h1></body></html>', { status: 502 }))
    const error = (await api('/api/x').catch((e: unknown) => e)) as ApiError
    expect(error.message).toBe('Bad gateway')
    expect(error.message).not.toContain('<')
  })

  it('falls back to a status line when the body is empty', async () => {
    fetchMock.mockResolvedValue(new Response('', { status: 500 }))
    await expect(api('/api/x')).rejects.toThrow('Request failed (HTTP 500).')
  })

  it('lets an abort through as an abort, not as a backend outage', async () => {
    fetchMock.mockRejectedValue(new DOMException('aborted', 'AbortError'))
    await expect(api('/api/x')).rejects.toMatchObject({ name: 'AbortError' })
  })

  it('messageOf always returns a string', () => {
    expect(messageOf(new ApiError(500, 'boom'))).toBe('boom')
    expect(messageOf(new Error('e'))).toBe('e')
    expect(messageOf('plain')).toBe('plain')
  })
})
