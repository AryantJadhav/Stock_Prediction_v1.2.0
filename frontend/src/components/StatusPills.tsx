import { duration } from '../lib/format'
import { useMarketState } from '../lib/market'
import type { ConnectionState } from '../lib/marketStore'
import type { FeedStateName, MarketStateName } from '../lib/types'

const FEED_TEXT: Record<FeedStateName, { text: string; tone: 'ok' | 'warn' | 'bad' | 'muted' }> = {
  live: { text: 'Live', tone: 'ok' },
  market_closed: { text: 'Market closed', tone: 'muted' },
  waiting: { text: 'Waiting for ticks', tone: 'warn' },
  no_ticks: { text: 'No ticks', tone: 'warn' },
  ticks_unmatched: { text: 'Ticks not matching', tone: 'bad' },
  no_broker_session: { text: 'Broker not connected', tone: 'bad' },
  feed_down: { text: 'Feed down', tone: 'bad' },
  no_instruments: { text: 'Unknown symbols', tone: 'warn' },
  idle: { text: 'Idle', tone: 'muted' },
}

const CONNECTION_TEXT: Record<Exclude<ConnectionState, 'open'>, { text: string; tone: 'warn' | 'bad' }> = {
  connecting: { text: 'Connecting…', tone: 'warn' },
  reconnecting: { text: 'Reconnecting…', tone: 'warn' },
  closed: { text: 'Disconnected', tone: 'bad' },
  unauthorised: { text: 'Signed out', tone: 'bad' },
}

/** Why there is or is not a price, in one glance. The tooltip carries the backend's full explanation. */
export function FeedPill() {
  const { connection, feed } = useMarketState()
  let text: string
  let tone: string
  let detail: string | undefined
  if (connection !== 'open') {
    ;({ text, tone } = CONNECTION_TEXT[connection])
    detail = 'The screen has lost its live connection to the backend and is reconnecting.'
  } else if (feed) {
    ;({ text, tone } = FEED_TEXT[feed.state])
    detail = feed.detail
  } else {
    text = 'Connected'
    tone = 'muted'
  }
  return (
    <span className={`pill ${tone}`} title={detail} data-testid="feed-pill">
      <i className="dot" aria-hidden="true" />
      {text}
    </span>
  )
}

const MARKET_TEXT: Record<MarketStateName, string> = {
  OPEN: 'Market open',
  CLOSING: 'Market closing',
  CLOSED: 'Market closed',
  BEFORE_OPEN: 'Before open',
  HOLIDAY: 'Market holiday',
}

export function MarketPill() {
  const { market } = useMarketState()
  if (!market) return <span className="pill muted">Market –</span>
  const open = market.state === 'OPEN'
  return (
    <span className={`pill ${open ? 'ok' : 'muted'}`} title={`India time ${market.now.replace('T', ' ')}`} data-testid="market-pill">
      {MARKET_TEXT[market.state]}
      {open && market.minutesRemaining > 0 ? ` · ${duration(market.minutesRemaining)} left` : ''}
    </span>
  )
}
