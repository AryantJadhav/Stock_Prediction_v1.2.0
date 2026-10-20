import { useCallback, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { SymbolList, filterCompanies } from '../components/SymbolList'
import { Notice, Panel, Spinner } from '../components/ui'
import { useStars, useWatchlistCompanies } from '../lib/hooks'
import { useWatch } from '../lib/market'

/**
 * The stocks the models make predictions for (the whole universe if the prediction service cannot
 * say), searchable, with live prices for the rows in view. Streaming every symbol is
 * neither possible (the feed subscribes a bounded number of instruments) nor useful, so only what
 * is on screen is streamed -- scroll and the stream follows.
 */
export function WatchlistPage() {
  const navigate = useNavigate()
  const { companies, loading, error, covered } = useWatchlistCompanies()
  const { stars, toggle } = useStars()
  const [query, setQuery] = useState('')
  const [scope, setScope] = useState<'all' | 'starred'>('all')
  const [visible, setVisible] = useState<string[]>([])

  const list = useMemo(
    () => filterCompanies(companies, query, scope === 'starred' ? stars : undefined),
    [companies, query, scope, stars],
  )
  useWatch(visible)
  const onVisible = useCallback((symbols: string[]) => setVisible(symbols), [])

  return (
    <Panel
      className="page-panel"
      title="Watchlist"
      subtitle={loading ? 'Loading…' : `${list.length.toLocaleString('en-IN')} symbols${covered ? ' with predictions' : ''} · prices stream for the rows in view`}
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
        <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search symbol or name" />
      </label>
      {error && <Notice kind="error">{error}</Notice>}
      {loading ? (
        <Spinner label="Loading symbols…" />
      ) : (
        <>
          <div className="srow table head" aria-hidden="true">
            <span />
            <span>Symbol</span>
            <span className="num">Last</span>
            <span className="num">Change</span>
            <span className="num hide-sm">Open</span>
            <span className="num hide-sm">High</span>
            <span className="num hide-sm">Low</span>
            <span className="num hide-sm">Volume</span>
          </div>
          <SymbolList
            variant="table"
            companies={list}
            stars={stars}
            onSelect={(symbol) => navigate(`/?symbol=${encodeURIComponent(symbol)}`)}
            onToggleStar={toggle}
            onVisible={onVisible}
            emptyText={scope === 'starred' && stars.size === 0 ? 'Star a symbol (☆) to keep it here.' : 'No symbols match that search.'}
          />
        </>
      )}
    </Panel>
  )
}
