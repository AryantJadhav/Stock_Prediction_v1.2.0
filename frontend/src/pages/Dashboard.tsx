import { useCallback, useMemo, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { CandleChart } from '../components/CandleChart'
import { PredictionPanel } from '../components/PredictionPanel'
import { QuoteHeader } from '../components/QuoteHeader'
import { SymbolList, filterCompanies } from '../components/SymbolList'
import { Empty, Notice, Panel, Spinner } from '../components/ui'
import { useBroker } from '../lib/broker'
import { duration } from '../lib/format'
import { useCompanies, useStars, useStored, useWatchlistCompanies } from '../lib/hooks'
import { useMarketState, useWatch } from '../lib/market'
import { TIMEFRAMES, type Timeframe } from '../lib/types'

const DEFAULT_SYMBOL = 'RELIANCE'

export function Dashboard() {
  const [params, setParams] = useSearchParams()
  const symbol = (params.get('symbol') ?? DEFAULT_SYMBOL).toUpperCase()
  const [timeframe, setTimeframe] = useStored<Timeframe>('stockpulse.timeframe', '5m', TIMEFRAMES)
  const { companies: universe } = useCompanies()            // any symbol can still be opened by URL
  const { companies, loading, error, covered } = useWatchlistCompanies()
  const { stars, toggle } = useStars()
  const [query, setQuery] = useState('')
  const [scope, setScope] = useState<'all' | 'starred'>('all')
  const [visible, setVisible] = useState<string[]>([])

  const company = useMemo(() => universe.find((c) => c.symbol === symbol) ?? null, [universe, symbol])
  const list = useMemo(
    () => filterCompanies(companies, query, scope === 'starred' ? stars : undefined),
    [companies, query, scope, stars],
  )

  // Stream quotes for the rows in view. (The selected symbol's own quote arrives with its chart.)
  useWatch(visible)
  const onVisible = useCallback((symbols: string[]) => setVisible(symbols), [])
  const select = useCallback((next: string) => setParams({ symbol: next }, { replace: true }), [setParams])

  return (
    <>
      <ConnectBanner />
      <div className="dashboard">
        <Panel
          className="side"
          title="Watchlist"
          subtitle={loading ? 'Loading…' : `${list.length.toLocaleString('en-IN')} of ${companies.length.toLocaleString('en-IN')} symbols${covered ? ' with predictions' : ''}`}
          actions={
            <div className="seg" role="group" aria-label="Which symbols">
              <button type="button" className={scope === 'all' ? 'on' : ''} onClick={() => setScope('all')}>All</button>
              <button type="button" className={scope === 'starred' ? 'on' : ''} onClick={() => setScope('starred')}>
                Starred{stars.size > 0 ? ` ${stars.size}` : ''}
              </button>
            </div>
          }
        >
          <label className="search">
            <span className="sr-only">Search symbol or name</span>
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search symbol or name"
            />
          </label>
          {error && <Notice kind="error">{error}</Notice>}
          {loading ? (
            <Spinner label="Loading symbols…" />
          ) : (
            <SymbolList
              companies={list}
              selected={symbol}
              stars={stars}
              onSelect={select}
              onToggleStar={toggle}
              onVisible={onVisible}
              emptyText={scope === 'starred' && stars.size === 0 ? 'Star a symbol (☆) to keep it here.' : 'No symbols match that search.'}
            />
          )}
        </Panel>

        <div className="main">
          <Panel className="chart-panel">
            <QuoteHeader symbol={symbol} name={company?.name ?? null} />
            <div className="chart-tools">
              <div className="seg" role="group" aria-label="Timeframe">
                {TIMEFRAMES.map((tf) => (
                  <button key={tf} type="button" className={tf === timeframe ? 'on' : ''} aria-pressed={tf === timeframe} onClick={() => setTimeframe(tf)}>
                    {tf}
                  </button>
                ))}
              </div>
              <small className="hint">Times are India (IST). Bars start at the 09:15 open.</small>
            </div>
            <CandleChart symbol={symbol} timeframe={timeframe} />
          </Panel>
          <PredictionPanel symbol={symbol} timeframe={timeframe} />
        </div>

        <div className="rail">
          <BrokerCard />
          <MarketCard />
        </div>
      </div>
    </>
  )
}

/** Shown once, above the dashboard, until the broker is linked -- the rail's own BrokerCard stays as
 * the ongoing status widget afterwards. Charts and the watchlist work without a broker session (they
 * are market data, not the account), so this never blocks the rest of the page. */
function ConnectBanner() {
  const navigate = useNavigate()
  const { connected, loading } = useBroker()
  if (loading || connected) return null
  return (
    <div className="connect-banner">
      <div className="connect-banner-icon" aria-hidden="true">
        <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
          <circle cx="20" cy="20" r="19" stroke="currentColor" strokeOpacity="0.35" />
          <path d="M12 22l5-6 4 4 7-9" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      <div>
        <h2>Connect your trading account</h2>
        <p className="hint">
          Link your Sharekhan account to see holdings, positions, and quotes priced by your broker alongside the market data below.
        </p>
      </div>
      <button type="button" className="btn primary" onClick={() => navigate('/broker')}>
        Connect trading account
      </button>
    </div>
  )
}

function BrokerCard() {
  const navigate = useNavigate()
  const { session, connected, loading } = useBroker()
  return (
    <Panel title="Broker session" subtitle="Sharekhan">
      {loading && !session ? (
        <Spinner label="Checking…" />
      ) : (
        <Notice kind={connected ? 'ok' : 'warn'}>{session?.detail ?? 'Could not read the broker session.'}</Notice>
      )}
      {/* Disconnected: the banner above is the one call to action. */}
      {connected && (
        <button type="button" className="btn wide" onClick={() => navigate('/broker')}>
          Manage connection
        </button>
      )}
    </Panel>
  )
}

function MarketCard() {
  const { market, feed, connection } = useMarketState()
  return (
    <Panel title="Market" subtitle="NSE / BSE cash">
      {!market ? (
        <Empty>Waiting for the backend…</Empty>
      ) : (
        <dl className="kv">
          <div><dt>State</dt><dd>{market.state.replace('_', ' ').toLowerCase()}</dd></div>
          <div><dt>India time</dt><dd>{market.now.slice(11, 19)}</dd></div>
          {market.state === 'OPEN' && <div><dt>Closes in</dt><dd>{duration(market.minutesRemaining)}</dd></div>}
          <div><dt>Feed</dt><dd>{connection === 'open' ? (feed?.state.replace(/_/g, ' ') ?? 'connected') : connection}</dd></div>
        </dl>
      )}
      {feed && feed.state !== 'live' && feed.state !== 'idle' && <small className="hint">{feed.detail}</small>}
    </Panel>
  )
}
