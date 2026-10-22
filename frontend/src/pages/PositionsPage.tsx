import { useNavigate } from 'react-router-dom'
import { Empty, Notice, Panel, Spinner } from '../components/ui'
import { api } from '../lib/api'
import { useBroker } from '../lib/broker'
import { DASH } from '../lib/format'
import { usePolled } from '../lib/hooks'
import type { PortfolioResponse } from '../lib/types'

/** "todaysProfitLoss" / "todays_profit_loss" -> "Todays Profit Loss". */
export function prettyKey(key: string): string {
  return key
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/_+/g, ' ')
    .replace(/^./, (c) => c.toUpperCase())
}

/**
 * Positions. The broker's field names are not confirmed, so the columns are whatever the first row
 * carries rather than a guessed layout that would render an empty table over real data.
 */
export function PositionsPage() {
  const navigate = useNavigate()
  const { connected, loading: brokerLoading } = useBroker()
  const { data, error, loading, updatedAt } = usePolled(
    (signal) => api<PortfolioResponse>('/api/portfolio/positions', { signal }),
    15_000,
    connected,
  )

  if (!connected) {
    return (
      <Panel className="page-panel" title="Positions" subtitle="Refreshes every 15 seconds">
        {brokerLoading ? <Spinner label="Checking the broker session…" /> : (
          <>
            <Empty>Connect your Sharekhan session to see positions.</Empty>
            <button type="button" className="btn" onClick={() => navigate('/broker')}>Connect broker</button>
          </>
        )}
      </Panel>
    )
  }

  const rows = data?.rows ?? []
  const columns = Object.keys(rows[0] ?? {})
  const stamp = updatedAt?.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })

  return (
    <Panel
      className="page-panel"
      title="Positions"
      subtitle={rows.length ? `${rows.length} ${rows.length === 1 ? 'row' : 'rows'} · refreshes every 15 seconds` : 'Refreshes every 15 seconds'}
      actions={stamp ? <small className="live-stamp">Updated {stamp}</small> : undefined}
    >
      {error && <Notice kind="error">{error}</Notice>}
      {loading && !data ? (
        <Spinner label="Loading positions…" />
      ) : rows.length === 0 ? (
        <Empty>{data?.note ?? 'No positions to show.'}</Empty>
      ) : (
        <div className="table-scroll" role="region" aria-label="Positions table" tabIndex={0}>
          <table className="grid">
            <thead>
              <tr>
                {columns.map((key) => (
                  <th key={key} className={typeof rows[0]?.[key] === 'number' ? 'num' : ''}>{prettyKey(key)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, index) => (
                <tr key={index}>
                  {columns.map((key) => (
                    <td key={key} className={typeof row[key] === 'number' ? 'num' : ''}>
                      {row[key] == null ? DASH : String(row[key])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}
