import { useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { Empty, Metric, Notice, Panel, Spinner } from '../components/ui'
import { api } from '../lib/api'
import { useBroker } from '../lib/broker'
import { DASH, integer, percent, price, signed, toNumber, tone } from '../lib/format'
import {
  HOLDING_COLUMNS,
  extraColumns,
  heldSymbols,
  pick,
  quoteFor,
  summarise,
  type Column,
} from '../lib/holdings'
import { usePolled } from '../lib/hooks'
import { useHeldQuotes, useMarketState, useWatch } from '../lib/market'
import type { PortfolioRow, PortfolioResponse } from '../lib/types'

const NO_ROWS: PortfolioRow[] = []

function cell(value: unknown, column: Column): { text: string; tone: 'up' | 'down' | 'flat' } {
  if (value === undefined || value === null || value === '') return { text: DASH, tone: 'flat' }
  if (column.kind === 'text') return { text: String(value), tone: 'flat' }
  const n = toNumber(value)
  if (n === null) return { text: String(value), tone: 'flat' }
  switch (column.kind) {
    case 'int':
      return { text: integer(n), tone: 'flat' }
    case 'pct':
      return { text: percent(n), tone: tone(n) }
    case 'signed':
      return { text: signed(n), tone: tone(n) }
    default:
      return { text: price(n), tone: 'flat' }
  }
}

export function HoldingsPage() {
  const navigate = useNavigate()
  const { connected, loading: brokerLoading } = useBroker()
  const { data, error, loading, updatedAt } = usePolled(
    (signal) => api<PortfolioResponse>('/api/portfolio/holdings', { signal }),
    60_000,
    connected,
  )
  const rows = data?.rows ?? NO_ROWS
  const symbols = useMemo(() => heldSymbols(rows), [rows])
  // Both venues: a holding is valued on the exchange it is held on, and the BSE LTP column needs BSE.
  useWatch(symbols, ['NC', 'BC'], symbols.length > 0)
  const quotes = useHeldQuotes(symbols)
  const { feed, connection } = useMarketState()

  const connect = (
    <button type="button" className="btn" onClick={() => navigate('/broker')}>
      Connect broker
    </button>
  )

  if (!connected) {
    return (
      <Panel className="page-panel" title="Holdings" subtitle="Demat holdings">
        {brokerLoading ? <Spinner label="Checking the broker session…" /> : (
          <>
            <Empty>Connect your Sharekhan session to see holdings.</Empty>
            {connect}
          </>
        )}
      </Panel>
    )
  }

  const summary = summarise(rows, quotes)
  const extras = extraColumns(rows)
  const closed = feed?.state === 'market_closed'
  const status =
    connection !== 'open'
      ? { text: 'Live prices reconnecting…', cls: 'connection-error' }
      : closed
        ? { text: 'Market closed · showing last known prices', cls: 'ingest-note' }
        : feed?.state === 'live'
          ? { text: `● LIVE · ${quotes.size} streaming${updatedAt ? ' · holdings ' + updatedAt.toLocaleTimeString('en-IN') : ''}`, cls: 'live-stamp' }
          : { text: feed?.detail ?? 'Feed connecting…', cls: 'connection-error' }

  return (
    <Panel
      className="page-panel"
      title="Holdings"
      subtitle="Demat holdings · refreshed every minute"
      actions={<small className={status.cls}>{status.text}</small>}
    >
      {error && (
        <Notice kind="error">
          {error}
          {error && /token|connect|expired/i.test(error) && (
            <>
              {' '}
              <button type="button" className="link" onClick={() => navigate('/broker')}>Manage the broker connection</button>
            </>
          )}
        </Notice>
      )}
      {loading && !data ? (
        <Spinner label="Loading holdings…" />
      ) : rows.length === 0 ? (
        <Empty>{data?.note ?? 'No holdings to show.'}</Empty>
      ) : (
        <>
          <div className="metrics">
            <Metric label="Holdings" value={String(summary.count)} />
            <Metric label="Invested" value={price(summary.invested)} />
            <Metric label="Current value" value={quotes.size ? price(summary.marketValue) : DASH} />
            <Metric label="Today's P/L" value={quotes.size ? signed(summary.dayPl) : DASH} tone={tone(summary.dayPl)} />
            <Metric label="Total P/L" value={quotes.size ? signed(summary.totalPl) : DASH} tone={tone(summary.totalPl)} />
            <Metric label="Total % change" value={quotes.size ? percent(summary.totalPct) : DASH} tone={tone(summary.totalPct)} />
          </div>
          <div className="table-scroll" role="region" aria-label="Holdings table" tabIndex={0}>
            <table className="grid">
              <thead>
                <tr>
                  {HOLDING_COLUMNS.map((c) => (
                    <th key={c.id} className={c.kind === 'text' ? '' : 'num'}>{c.label}</th>
                  ))}
                  {extras.map((key) => (
                    <th key={key} className="num">{key}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, index) => {
                  const quote = quoteFor(row, quotes)
                  return (
                    <tr key={index}>
                      {HOLDING_COLUMNS.map((column) => {
                        const { text, tone: direction } = cell(pick(row, column, quote), column)
                        const classes = [column.kind === 'text' ? '' : 'num', column.kind === 'signed' || column.kind === 'pct' ? direction : '']
                        return <td key={column.id} className={classes.join(' ').trim()}>{text}</td>
                      })}
                      {extras.map((key) => (
                        <td key={key} className="num">{row[key] == null ? DASH : String(row[key])}</td>
                      ))}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </Panel>
  )
}

