import { useCallback } from 'react'
import { api } from '../lib/api'
import { DASH, percent, price, signed, tone } from '../lib/format'
import { usePolled } from '../lib/hooks'
import type { Exchange } from '../lib/types'

/**
 * The header's index strip (Nifty 50 / Nifty Bank / Sensex), the way Market Maya's header shows
 * SENSEX / Nifty 50 / Nifty Bank. Polled over plain REST rather than the shared live socket: the
 * socket carries ONE watch list for the whole connection (whichever page is open replaces it), and a
 * header that is mounted on every page would otherwise fight each page's own watch list. Indices also
 * do not need sub-second updates, so a slow, independent poll is the simpler and safer choice.
 *
 * Symbols and exchanges are the real Sharekhan trading symbols (checked against the live instrument
 * master): NIFTY and NIFTYBANK are NSE cash rows, SENSEX is a BSE cash row -- indices sit in the same
 * per-exchange master as equities, not a separate segment.
 */
interface IndexTile {
  symbol: string
  exchange: Exchange
  label: string
}

const INDICES: readonly IndexTile[] = [
  { symbol: 'NIFTY', exchange: 'NC', label: 'Nifty 50' },
  { symbol: 'NIFTYBANK', exchange: 'NC', label: 'Nifty Bank' },
  { symbol: 'SENSEX', exchange: 'BC', label: 'Sensex' },
]

const EXCHANGES: Exchange[] = ['NC', 'BC']
const POLL_MS = 5000

interface RawPrice {
  ltp?: number
  previousClose?: number
}
interface WatchResponse {
  prices: Record<string, Partial<Record<Exchange, RawPrice>>>
}

interface Reading {
  ltp: number | null
  change: number | null
  changePct: number | null
}

function readingOf(raw: RawPrice | undefined): Reading {
  const ltp = typeof raw?.ltp === 'number' ? raw.ltp : null
  const previous = typeof raw?.previousClose === 'number' ? raw.previousClose : null
  if (ltp === null || previous === null || previous === 0) return { ltp, change: null, changePct: null }
  const change = ltp - previous
  return { ltp, change, changePct: (change / previous) * 100 }
}

export function IndexTicker() {
  const load = useCallback(
    (signal: AbortSignal) =>
      api<WatchResponse>('/api/live/watch', {
        method: 'POST',
        body: { symbols: INDICES.map((index) => index.symbol), exchanges: EXCHANGES },
        signal,
      }),
    [],
  )
  const { data } = usePolled(load, POLL_MS)

  return (
    <div className="index-ticker" aria-label="Market indices">
      {INDICES.map((index) => {
        const { ltp, change, changePct } = readingOf(data?.prices[index.symbol]?.[index.exchange])
        const direction = tone(change)
        return (
          <div key={index.symbol} className="index-tile">
            <div className="index-row">
              <b>{index.label}</b>
              <span className={direction}>{percent(changePct)}</span>
            </div>
            <div className="index-row">
              <span className={`index-value ${direction}`}>
                {direction === 'up' ? '▲' : direction === 'down' ? '▼' : ''} {price(ltp)}
              </span>
              <span className={direction}>{change === null ? DASH : signed(change)}</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}
