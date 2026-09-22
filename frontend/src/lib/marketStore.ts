import type { Exchange, FeedStateName, MarketState, Quote } from './types'

/**
 * Live quotes, held outside React.
 *
 * A tick storm must not re-render the page. Quotes live here, and each component subscribes to
 * ONLY the keys it shows (useQuote), so a tick for RELIANCE re-renders the RELIANCE row and
 * nothing else. The server already conflates ticks into one frame per ~100 ms; this keeps that
 * saving from being lost on the React side.
 */

export type ConnectionState = 'connecting' | 'open' | 'reconnecting' | 'closed' | 'unauthorised'

export interface FeedStatus {
  state: FeedStateName
  detail: string
}

export interface MarketSnapshot {
  connection: ConnectionState
  feed: FeedStatus | null
  market: MarketState | null
}

export const quoteKey = (symbol: string, exchange: Exchange = 'NC'): string => `${exchange}:${symbol}`

export class MarketStore {
  private quotes = new Map<string, Quote>()
  private keyListeners = new Map<string, Set<() => void>>()
  private listeners = new Set<() => void>()
  private snapshot: MarketSnapshot = { connection: 'connecting', feed: null, market: null }

  // ---- quotes, per key

  getQuote = (key: string): Quote | undefined => this.quotes.get(key)

  subscribeQuote = (key: string, listener: () => void): (() => void) => {
    let set = this.keyListeners.get(key)
    if (!set) {
      set = new Set()
      this.keyListeners.set(key, set)
    }
    set.add(listener)
    return () => {
      set.delete(listener)
      if (set.size === 0) this.keyListeners.delete(key)
    }
  }

  applyQuotes(quotes: readonly Quote[]): void {
    for (const quote of quotes) {
      const key = quoteKey(quote.symbol, quote.exchange)
      this.quotes.set(key, quote)
      this.keyListeners.get(key)?.forEach((listener) => listener())
    }
  }

  // ---- connection, feed status and market state (rarely change)

  getSnapshot = (): MarketSnapshot => this.snapshot

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private update(patch: Partial<MarketSnapshot>): void {
    const next = { ...this.snapshot, ...patch }
    // A new object only when something actually changed: useSyncExternalStore compares by identity.
    const same =
      next.connection === this.snapshot.connection &&
      next.feed === this.snapshot.feed &&
      next.market === this.snapshot.market
    if (same) return
    this.snapshot = next
    this.listeners.forEach((listener) => listener())
  }

  setConnection(connection: ConnectionState): void {
    this.update({ connection })
  }

  setFeed(state: FeedStateName, detail: string): void {
    const current = this.snapshot.feed
    if (current && current.state === state && current.detail === detail) return
    this.update({ feed: { state, detail } })
  }

  setMarket(market: MarketState): void {
    const current = this.snapshot.market
    // `now` changes on every frame; only re-render when something a person can see changed.
    if (
      current &&
      current.state === market.state &&
      current.minutesRemaining === market.minutesRemaining &&
      current.useLiveData === market.useLiveData &&
      current.tradingDay === market.tradingDay
    ) {
      return
    }
    this.update({ market })
  }

  clear(): void {
    this.quotes.clear()
    this.snapshot = { connection: 'connecting', feed: null, market: null }
    this.listeners.forEach((listener) => listener())
  }
}
