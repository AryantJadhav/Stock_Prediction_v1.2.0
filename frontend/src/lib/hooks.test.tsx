import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { FakeSocket, quote } from '../test/helpers'
import { loadCompanies, resetCompanyCache, usePolled, useStars, useStored } from './hooks'
import { MarketProvider, bindSocketToStore, useHeldQuotes, useQuote, useWatch } from './market'
import { MarketStore } from './marketStore'
import { setSession } from './session'
import type { Exchange } from './types'

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  resetCompanyCache()
})

function visibility(state: 'visible' | 'hidden') {
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => state === 'hidden' })
  document.dispatchEvent(new Event('visibilitychange'))
}
afterEach(() => visibility('visible'))

// ================================================================== usePolled

describe('usePolled', () => {
  beforeEach(() => vi.useFakeTimers())

  it('loads at once, then on the interval', async () => {
    const load = vi.fn(async () => Math.random())
    const { result } = renderHook(() => usePolled(load, 1000))
    expect(result.current.loading).toBe(true)
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(result.current.loading).toBe(false)
    expect(result.current.data).not.toBeNull()
    expect(load).toHaveBeenCalledTimes(1)
    await act(async () => { await vi.advanceTimersByTimeAsync(3000) })
    expect(load).toHaveBeenCalledTimes(4)
    expect(result.current.updatedAt).toBeInstanceOf(Date)
  })

  it('keeps the previous numbers on screen when a refresh fails, and shows the error beside them', async () => {
    let n = 0
    const load = vi.fn(async () => {
      n += 1
      if (n === 2) throw new Error('Sharekhan rejected the request')
      return { n }
    })
    const { result } = renderHook(() => usePolled(load, 1000))
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(result.current.data).toEqual({ n: 1 })
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(result.current.error).toBe('Sharekhan rejected the request')
    expect(result.current.data).toEqual({ n: 1 })
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(result.current.error).toBeNull()
    expect(result.current.data).toEqual({ n: 3 })
  })

  it('only the FIRST load shows a loading state; later refreshes replace values in place', async () => {
    const load = vi.fn(async () => 1)
    const { result } = renderHook(() => usePolled(load, 1000))
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    const seen: boolean[] = []
    for (let i = 0; i < 3; i++) {
      await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
      seen.push(result.current.loading)
    }
    expect(seen).toEqual([false, false, false])
  })

  it('does nothing while disabled, and starts when enabled', async () => {
    const load = vi.fn(async () => 1)
    const { result, rerender } = renderHook(({ on }) => usePolled(load, 1000, on), { initialProps: { on: false } })
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(load).not.toHaveBeenCalled()
    expect(result.current.loading).toBe(false)
    rerender({ on: true })
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(load).toHaveBeenCalledTimes(1)
  })

  it('does not poll a hidden tab, and resumes when it becomes visible', async () => {
    const load = vi.fn(async () => 1)
    renderHook(() => usePolled(load, 1000))
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    act(() => visibility('hidden'))
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    const whileHidden = load.mock.calls.length
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
    expect(load.mock.calls.length).toBe(whileHidden)
    act(() => visibility('visible'))
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(load.mock.calls.length).toBeGreaterThan(whileHidden)
  })

  it('stops for good on unmount, aborting the request in flight', async () => {
    const signals: AbortSignal[] = []
    const load = vi.fn(async (signal: AbortSignal) => { signals.push(signal); return 1 })
    const { unmount } = renderHook(() => usePolled(load, 1000))
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    unmount()
    expect(signals.at(-1)?.aborted).toBe(true)
    const calls = load.mock.calls.length
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
    expect(load.mock.calls.length).toBe(calls)
  })

  it('reload() fetches again on demand', async () => {
    const load = vi.fn(async () => 1)
    const { result } = renderHook(() => usePolled(load, 60_000))
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    act(() => result.current.reload())
    await act(async () => { await vi.advanceTimersByTimeAsync(0) })
    expect(load).toHaveBeenCalledTimes(2)
  })
})

// ================================================================== the universe

describe('companies', () => {
  it('is fetched once and shared, and a failure is not cached', async () => {
    let calls = 0
    vi.stubGlobal('fetch', vi.fn(async () => {
      calls += 1
      if (calls === 1) return new Response(JSON.stringify({ message: 'down' }), { status: 503 })
      return new Response(JSON.stringify({ companies: [{ symbol: 'A', name: null, sector: null, industry: null }] }), { status: 200 })
    }))
    await expect(loadCompanies()).rejects.toThrow('down')
    const [one, two] = await Promise.all([loadCompanies(), loadCompanies()])
    expect(one).toBe(two)
    expect(calls).toBe(2)
    await loadCompanies()
    expect(calls).toBe(2)
  })
})

// ================================================================ stars & prefs

describe('useStars', () => {
  it('toggles, persists per user, and survives a reload', () => {
    setSession('t', 'asha')
    const { result, unmount } = renderHook(() => useStars())
    act(() => result.current.toggle('TCS'))
    act(() => result.current.toggle('INFY'))
    act(() => result.current.toggle('TCS'))
    expect([...result.current.stars]).toEqual(['INFY'])
    unmount()
    expect([...renderHook(() => useStars()).result.current.stars]).toEqual(['INFY'])
    setSession('t', 'someone-else')
    expect([...renderHook(() => useStars()).result.current.stars]).toEqual([])
  })

  it('tolerates corrupt storage and blocked storage', () => {
    localStorage.setItem('stockpulse.stars.anon', '{not json')
    expect([...renderHook(() => useStars()).result.current.stars]).toEqual([])
    localStorage.setItem('stockpulse.stars.anon', JSON.stringify(['A', 5, null, 'B']))
    expect([...renderHook(() => useStars()).result.current.stars]).toEqual(['A', 'B'])
    const set = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('quota') })
    const { result } = renderHook(() => useStars())
    act(() => result.current.toggle('Z'))
    expect(result.current.stars.has('Z')).toBe(true)
    set.mockRestore()
  })
})

describe('useStored', () => {
  it('remembers a valid choice and ignores an invalid saved one', () => {
    localStorage.setItem('k', '15m')
    expect(renderHook(() => useStored('k', '5m', ['1m', '5m', '15m'])).result.current[0]).toBe('15m')
    localStorage.setItem('k', 'bogus')
    expect(renderHook(() => useStored('k', '5m', ['1m', '5m', '15m'])).result.current[0]).toBe('5m')
    const { result } = renderHook(() => useStored('j', '5m', ['1m', '5m']))
    act(() => result.current[1]('1m'))
    expect(result.current[0]).toBe('1m')
    expect(localStorage.getItem('j')).toBe('1m')
  })
})

// ======================================================= market hooks + store

function wrapper(socket: FakeSocket) {
  return ({ children }: { children: ReactNode }) => (
    <MemoryRouter>
      <MarketProvider socket={socket.asSocket()}>{children}</MarketProvider>
    </MemoryRouter>
  )
}

describe('useWatch', () => {
  beforeEach(() => vi.useFakeTimers())

  it('debounces a burst of changes into one subscription with the latest list', async () => {
    const socket = new FakeSocket()
    const { rerender } = renderHook(({ symbols }) => useWatch(symbols), { wrapper: wrapper(socket), initialProps: { symbols: ['A'] } })
    rerender({ symbols: ['A', 'B'] })
    rerender({ symbols: ['A', 'B', 'C'] })
    await act(async () => { await vi.advanceTimersByTimeAsync(199) })
    expect(socket.watches).toHaveLength(0)
    await act(async () => { await vi.advanceTimersByTimeAsync(1) })
    expect(socket.watches).toEqual([{ symbols: ['A', 'B', 'C'], exchanges: ['NC'] }])
  })

  it('does not resubscribe when the same symbols come back in a different order or a new array', async () => {
    const socket = new FakeSocket()
    const { rerender } = renderHook(({ symbols }) => useWatch(symbols), { wrapper: wrapper(socket), initialProps: { symbols: ['A', 'B'] } })
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    rerender({ symbols: ['B', 'A'] })
    rerender({ symbols: ['A', 'B'] })
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    expect(socket.watches).toHaveLength(1)
  })

  it('takes the exchanges it is given', async () => {
    const socket = new FakeSocket()
    renderHook(() => useWatch(['A'], ['NC', 'BC'] as Exchange[]), { wrapper: wrapper(socket) })
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    expect(socket.watches[0]?.exchanges).toEqual(['NC', 'BC'])
  })

  it('does nothing while disabled', async () => {
    const socket = new FakeSocket()
    renderHook(() => useWatch(['A'], ['NC'], false), { wrapper: wrapper(socket) })
    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    expect(socket.watches).toHaveLength(0)
  })

  it('releases the list when the screen goes away, so the feed stops paying for it', async () => {
    const socket = new FakeSocket()
    const { unmount } = renderHook(() => useWatch(['A', 'B']), { wrapper: wrapper(socket) })
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    unmount()
    expect(socket.watches.at(-1)).toEqual({ symbols: [], exchanges: ['NC'] })
  })
})

describe('useQuote / useHeldQuotes', () => {
  it('useQuote follows the store for one symbol on one exchange', () => {
    const socket = new FakeSocket()
    const { result } = renderHook(() => ({ nse: useQuote('TCS'), bse: useQuote('TCS', 'BC') }), { wrapper: wrapper(socket) })
    expect(result.current).toEqual({ nse: undefined, bse: undefined })
    act(() => socket.frame({ type: 'update', serverTime: 1, candles: [], quotes: [quote('TCS', 10), quote('TCS', 11, {}, 'BC')] }))
    expect(result.current.nse?.ltp).toBe(10)
    expect(result.current.bse?.ltp).toBe(11)
  })

  it('useHeldQuotes shapes NSE + BSE prices for the holdings maths and is stable across identical renders', () => {
    const socket = new FakeSocket()
    const { result, rerender } = renderHook(({ s }) => useHeldQuotes(s), { wrapper: wrapper(socket), initialProps: { s: ['TCS', 'INFY'] } })
    expect(result.current.size).toBe(0)
    act(() =>
      socket.frame({ type: 'update', serverTime: 1, candles: [], quotes: [quote('TCS', 3050, { previousClose: 3000 }), quote('TCS', 3060, { previousClose: 3001 }, 'BC')] }),
    )
    expect(result.current.get('TCS')).toEqual({ ltp: 3050, bseLtp: 3060, previousClose: 3000 })
    expect(result.current.has('INFY')).toBe(false)
    const held = result.current
    rerender({ s: ['TCS', 'INFY'] })                                    // a NEW array with the same content
    expect(result.current).toBe(held)
  })

  it('falls back to the BSE previous close when NSE has none', () => {
    const socket = new FakeSocket()
    const { result } = renderHook(() => useHeldQuotes(['TCS']), { wrapper: wrapper(socket) })
    act(() => socket.frame({ type: 'update', serverTime: 1, candles: [], quotes: [quote('TCS', 3060, { previousClose: 3001 }, 'BC')] }))
    expect(result.current.get('TCS')).toEqual({ ltp: null, bseLtp: 3060, previousClose: 3001 })
  })
})

describe('bindSocketToStore', () => {
  it('routes every frame type to the right place', () => {
    const socket = new FakeSocket()
    const store = new MarketStore()
    const off = bindSocketToStore(socket.asSocket(), store)
    const market = { now: '', state: 'OPEN' as const, tradingDay: true, useLiveData: true, minutesRemaining: 10, holidaysLoaded: 0 }
    socket.setState('reconnecting')
    expect(store.getSnapshot().connection).toBe('reconnecting')
    socket.frame({ type: 'ready', user: 'a', market, timeframes: [], limits: { candleSubscriptions: 1, watch: 1, history: 1 } })
    expect(store.getSnapshot().market?.minutesRemaining).toBe(10)
    socket.frame({ type: 'status', state: 'live', detail: 'ok', market: { ...market, minutesRemaining: 9 } })
    expect(store.getSnapshot().feed).toEqual({ state: 'live', detail: 'ok' })
    expect(store.getSnapshot().market?.minutesRemaining).toBe(9)
    socket.frame({ type: 'update', serverTime: 1, quotes: [quote('A', 5)], candles: [] })
    expect(store.getQuote('NC:A')?.ltp).toBe(5)
    socket.frame({ type: 'snapshot', symbol: 'B', exchange: 'NC', timeframe: '1m', candles: [], sources: { database: 0, live: 0 }, note: null, quote: quote('B', 7), market })
    expect(store.getQuote('NC:B')?.ltp).toBe(7)
    socket.frame({ type: 'pong' })
    off()
    socket.frame({ type: 'update', serverTime: 2, quotes: [quote('A', 99)], candles: [] })
    expect(store.getQuote('NC:A')?.ltp).toBe(5)                          // unbound: no longer listening
  })
})

describe('MarketProvider', () => {
  it('connects once on mount and closes and clears on unmount', async () => {
    const socket = new FakeSocket()
    const { unmount } = renderHook(() => null, { wrapper: wrapper(socket) })
    await waitFor(() => expect(socket.connected).toBe(1))
    unmount()
    expect(socket.closed).toBeGreaterThanOrEqual(1)
  })

  it('refuses to be used outside a provider', () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    expect(() => renderHook(() => useQuote('A'))).toThrow('useMarket must be used inside <MarketProvider>')
    error.mockRestore()
  })
})
