import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useSyncExternalStore, type ReactNode } from 'react'
import type { HeldQuote } from './holdings'
import { MarketSocket, type SocketEvent } from './marketSocket'
import { MarketStore, quoteKey, type MarketSnapshot } from './marketStore'
import { getToken, sessionLost } from './session'
import type { Exchange, Quote } from './types'

/**
 * One socket and one store for the whole signed-in app. Pages ask for what they need (watch a list,
 * subscribe a chart) and never manage the connection themselves.
 */

interface MarketContext {
  socket: MarketSocket
  store: MarketStore
}

const Context = createContext<MarketContext | null>(null)

/** Route socket events into the store. Kept as a function so it can be tested without React. */
export function bindSocketToStore(socket: MarketSocket, store: MarketStore): () => void {
  return socket.on((event: SocketEvent) => {
    if (event.kind === 'state') {
      store.setConnection(event.state)
      return
    }
    const frame = event.frame
    switch (frame.type) {
      case 'ready':
        store.setMarket(frame.market)
        break
      case 'status':
        store.setFeed(frame.state, frame.detail)
        store.setMarket(frame.market)
        break
      case 'update':
        store.applyQuotes(frame.quotes)
        break
      case 'snapshot':
        if (frame.quote) store.applyQuotes([frame.quote])
        store.setMarket(frame.market)
        break
      default:
        break
    }
  })
}

export function MarketProvider({ children, socket: injected }: { children: ReactNode; socket?: MarketSocket }) {
  const value = useMemo<MarketContext>(() => {
    const store = new MarketStore()
    const socket =
      injected ??
      new MarketSocket({
        getToken,
        // 4401 means the backend no longer knows this session (it restarted, or it expired).
        onUnauthorised: () => sessionLost('session-expired'),
      })
    return { socket, store }
  }, [injected])

  const started = useRef(false)
  useEffect(() => {
    const { socket, store } = value
    const unbind = bindSocketToStore(socket, store)
    store.setConnection(socket.state === 'closed' ? 'connecting' : socket.state)
    // React StrictMode mounts effects twice in development; connecting once is enough.
    if (!started.current) {
      started.current = true
      socket.connect()
    }
    return () => {
      unbind()
      socket.close()
      store.clear()
      started.current = false
    }
  }, [value])

  return <Context.Provider value={value}>{children}</Context.Provider>
}

export function useMarket(): MarketContext {
  const context = useContext(Context)
  if (!context) throw new Error('useMarket must be used inside <MarketProvider>')
  return context
}

/** Connection state, feed status and market state. Changes rarely, so it is safe to use widely. */
export function useMarketState(): MarketSnapshot {
  const { store } = useMarket()
  return useSyncExternalStore(store.subscribe, store.getSnapshot)
}

/** One live quote. Re-renders only when THIS symbol ticks. */
export function useQuote(symbol: string | undefined, exchange: Exchange = 'NC'): Quote | undefined {
  const { store } = useMarket()
  const key = symbol ? quoteKey(symbol, exchange) : ''
  const subscribe = useCallback((listener: () => void) => store.subscribeQuote(key, listener), [store, key])
  const getSnapshot = useCallback(() => (key ? store.getQuote(key) : undefined), [store, key])
  return useSyncExternalStore(subscribe, getSnapshot)
}

/**
 * Stream quotes for these symbols while this component is mounted. Debounced, because a list being
 * scrolled or filtered changes on every keystroke and each change is a round trip. The list REPLACES
 * the previous one; leaving releases it.
 */
export function useWatch(symbols: readonly string[], exchanges: readonly Exchange[] = ['NC'], enabled = true): void {
  const { socket } = useMarket()
  const key = useMemo(() => `${[...symbols].sort().join(',')}|${exchanges.join(',')}`, [symbols, exchanges])
  const latest = useRef({ symbols, exchanges })
  latest.current = { symbols, exchanges }

  useEffect(() => {
    if (!enabled) return
    const timer = setTimeout(() => {
      socket.watch(latest.current.symbols, latest.current.exchanges).catch(() => undefined)
    }, 200)
    return () => clearTimeout(timer)
  }, [socket, key, enabled])

  useEffect(
    () => () => {
      socket.watch([], ['NC']).catch(() => undefined)
    },
    [socket],
  )
}

/**
 * Live NSE + BSE prices for a set of symbols, shaped for the holdings maths. Re-renders when any of
 * THESE keys ticks, and not otherwise.
 */
export function useHeldQuotes(symbols: readonly string[]): ReadonlyMap<string, HeldQuote> {
  const { store } = useMarket()
  // Keyed by content, so a caller passing a fresh array each render does not resubscribe each render.
  const joined = symbols.join(',')
  const list = useMemo(() => (joined ? joined.split(',') : []), [joined])
  const version = useRef(0)
  const subscribe = useCallback(
    (listener: () => void) => {
      const bump = () => {
        version.current += 1
        listener()
      }
      const offs = list.flatMap((symbol) => [
        store.subscribeQuote(quoteKey(symbol, 'NC'), bump),
        store.subscribeQuote(quoteKey(symbol, 'BC'), bump),
      ])
      return () => offs.forEach((off) => off())
    },
    [store, list],
  )
  const seen = useSyncExternalStore(subscribe, () => version.current)
  return useMemo(() => {
    void seen
    const out = new Map<string, HeldQuote>()
    for (const symbol of list) {
      const nse = store.getQuote(quoteKey(symbol, 'NC'))
      const bse = store.getQuote(quoteKey(symbol, 'BC'))
      if (!nse && !bse) continue
      out.set(symbol, {
        ltp: nse?.ltp ?? null,
        bseLtp: bse?.ltp ?? null,
        // Each venue's own previous close is the right base for that venue's change, but the row is
        // valued on one venue at a time, so prefer NSE's and fall back to BSE's.
        previousClose: nse?.previousClose ?? bse?.previousClose ?? null,
      })
    }
    return out
  }, [seen, list, store])
}
