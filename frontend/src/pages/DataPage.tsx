import { useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { Empty, Metric, Notice, Panel } from '../components/ui'
import { ApiError, api, messageOf } from '../lib/api'
import { integer } from '../lib/format'
import { usePolled } from '../lib/hooks'
import type {
  IngestCoverage,
  IntervalInfo,
  JobProgress,
  ProbeResult,
  ReconciliationReport,
  SessionStatus,
  UniverseAdded,
  UniverseCoverage,
  UniverseRemoved,
  UniverseScan,
} from '../lib/types'

/**
 * Data: what fills the database the charts read from.
 *
 *  1. Downloads  - Sharekhan serves only the last ~7-10 trading days of one-minute bars, so history
 *                  builds by running this regularly. Gaps fill themselves (the database ignores bars it
 *                  already has), and re-running never duplicates anything.
 *  2. Universe   - which companies exist. Scan first (writes nothing), then add.
 *  3. Recording  - symbols whose live minute bars are saved all day, then checked against the official
 *                  data after the close.
 */

interface Message {
  kind: 'ok' | 'error' | 'info' | 'warn'
  text: ReactNode
}

/** One-at-a-time action runner: a busy flag plus the backend's own explanation on failure. */
function useAction() {
  const [busy, setBusy] = useState<string | null>(null)
  const [message, setMessage] = useState<Message | null>(null)
  const run = async (name: string, action: () => Promise<ReactNode>) => {
    setBusy(name)
    setMessage(null)
    try {
      setMessage({ kind: 'ok', text: await action() })
    } catch (error) {
      setMessage({ kind: 'error', text: failure(error) })
    } finally {
      setBusy(null)
    }
  }
  return { busy, message, run, setMessage }
}

/** "Not connected" is fixable in one click, so it gets a link rather than only a sentence. */
function failure(error: unknown): ReactNode {
  if (error instanceof ApiError && error.code === 'broker_not_connected') {
    return (
      <>
        {error.message} <Link to="/broker">Open the broker connection page</Link>.
      </>
    )
  }
  return messageOf(error)
}

function Say({ message }: { message: Message | null }) {
  return message ? <Notice kind={message.kind}>{message.text}</Notice> : null
}

function counts(p: JobProgress): { total: number; done: number; failed: number; unit: string } {
  if (p.totalInstruments !== undefined) {
    return { total: p.totalInstruments, done: p.completedInstruments ?? 0, failed: p.failedInstruments ?? 0, unit: 'instruments' }
  }
  return { total: p.totalSymbols ?? 0, done: p.completedSymbols ?? 0, failed: p.failedSymbols ?? 0, unit: 'symbols' }
}

export function ProgressView({ progress, title }: { progress: JobProgress | null; title: string }) {
  if (!progress || (progress.phase === 'idle' && !progress.running)) return null
  const { total, done, failed, unit } = counts(progress)
  return (
    <div className="job" aria-label={`${title} progress`}>
      <div className="job-line">
        <b>{title}</b>
        <span className={progress.running ? 'job-phase running' : progress.error ? 'job-phase failed' : 'job-phase'}>
          {progress.running ? progress.phase : progress.phase === 'done' ? 'Finished' : progress.phase}
        </span>
      </div>
      {total > 0 && (
        <>
          <progress value={done} max={total} aria-label={`${title} ${done} of ${total} ${unit}`} />
          <small>
            {integer(done)} of {integer(total)} {unit}
            {progress.current ? ` · ${progress.current}` : ''} · {integer(progress.inserted)} new bars
            {failed > 0 ? ` · ${integer(failed)} failed` : ''}
          </small>
        </>
      )}
      {progress.error && <Notice kind="error">{progress.error}</Notice>}
      {progress.failures.length > 0 && (
        <details>
          <summary>{progress.failures.length} failure{progress.failures.length === 1 ? '' : 's'} (first ones)</summary>
          <ul className="failures">
            {progress.failures.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

// ================================================================== downloads

function DownloadPanel() {
  const interval = usePolled((signal) => api<IntervalInfo>('/api/ingest/interval', { signal }), 30_000)
  const coverage = usePolled((signal) => api<IngestCoverage>('/api/ingest/coverage', { signal }), 30_000)
  const equity = usePolled((signal) => api<JobProgress>('/api/ingest/progress', { signal }), 2000)
  const macro = usePolled((signal) => api<JobProgress>('/api/macro/progress', { signal }), 2000)
  const [probe, setProbe] = useState<ProbeResult | null>(null)
  const action = useAction()

  const running = Boolean(equity.data?.running || macro.data?.running)
  const refreshAll = () => {
    equity.reload()
    macro.reload()
    interval.reload()
  }

  const start = (path: string, name: string, done: string) =>
    void action.run(name, async () => {
      await api(path, { method: 'POST' })
      refreshAll() // the backend reports "running" before it answers, so the very next poll shows it
      return done
    })

  return (
    <Panel
      title="Historical download"
      subtitle="Minute bars from Sharekhan into the market database. Commodities, currencies and indices come first."
    >
      <div className="metrics three">
        <Metric label="Minute interval" value={interval.data ? interval.data.interval || 'not found yet' : '—'} />
        <Metric label="Companies" value={coverage.data ? integer(coverage.data.companies) : '—'} />
        <Metric label="Stored bars (approx.)" value={coverage.data ? integer(coverage.data.approxBars) : '—'} />
      </div>
      {coverage.error && <Notice kind="warn">Coverage unavailable: {coverage.error}</Notice>}
      <p className="hint">
        Sharekhan keeps only about ten trading days of minute bars, so run this after each session. Bars already stored are skipped,
        so a run that was interrupted simply continues where the gaps are.
      </p>
      <div className="actions">
        <button
          type="button"
          className="btn primary"
          disabled={running || action.busy !== null}
          onClick={() => start('/api/ingest/historical?interval=auto', 'download', 'Download started.')}
        >
          {equity.data?.running ? 'Downloading…' : 'Download historical data'}
        </button>
        <button
          type="button"
          className="btn secondary"
          disabled={running || action.busy !== null}
          onClick={() => start('/api/macro/download', 'macro', 'Macro download started.')}
        >
          Download macro only
        </button>
        <button
          type="button"
          className="btn ghost"
          disabled={action.busy !== null}
          onClick={() =>
            void action.run('probe', async () => {
              const result = await api<ProbeResult>('/api/ingest/probe-interval', { method: 'POST' })
              setProbe(result)
              interval.reload()
              return result.chosen ? `Sharekhan accepts “${result.chosen}”.` : (result.warning ?? 'No interval found.')
            })
          }
        >
          {action.busy === 'probe' ? 'Probing…' : 'Re-check interval'}
        </button>
      </div>
      <Say message={action.message} />
      <ProgressView progress={equity.data} title="Stocks" />
      <ProgressView progress={macro.data} title="Commodities, currencies, indices" />
      {probe && (
        <details>
          <summary>What each interval returned</summary>
          <table className="grid small">
            <thead>
              <tr>
                <th>Interval</th>
                <th className="num">Bars</th>
                <th>Intraday</th>
                <th>Note</th>
              </tr>
            </thead>
            <tbody>
              {probe.attempts.map((a) => (
                <tr key={a.interval}>
                  <td>{a.interval}</td>
                  <td className="num">{a.bars}</td>
                  <td>{a.intraday ? 'yes' : 'no'}</td>
                  <td>{a.error ?? ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </Panel>
  )
}

// ================================================================== universe

function UniversePanel() {
  const coverage = usePolled((signal) => api<UniverseCoverage>('/api/universe/coverage', { signal }), 60_000)
  const [scan, setScan] = useState<UniverseScan | null>(null)
  const [limit, setLimit] = useState('')
  const [added, setAdded] = useState<UniverseAdded | null>(null)
  const [removed, setRemoved] = useState<UniverseRemoved | null>(null)
  const action = useAction()

  const number = Number(limit)
  const validLimit = limit.trim() === '' || (Number.isInteger(number) && number >= 0 && number <= 5000)
  const emptyCount = coverage.data ? coverage.data.emptyTable + coverage.data.noTable : 0

  return (
    <Panel title="Universe" subtitle="Which companies the app tracks. Scan first: it writes nothing.">
      <div className="metrics three">
        <Metric label="Companies" value={coverage.data ? integer(coverage.data.companies) : '—'} />
        <Metric label="With data" value={coverage.data ? integer(coverage.data.withData) : '—'} />
        <Metric label="Empty tables" value={coverage.data ? integer(emptyCount) : '—'} />
      </div>
      {coverage.error && <Notice kind="warn">Coverage unavailable: {coverage.error}</Notice>}
      {emptyCount > 0 && (
        <div className="actions">
          <button
            type="button"
            className="btn danger"
            disabled={action.busy !== null}
            onClick={() => {
              if (!window.confirm(`Remove ${emptyCount} ${emptyCount === 1 ? 'company' : 'companies'} with no stored data? This cannot be undone; a removed symbol becomes a fresh candidate again on the next scan.`)) return
              void action.run('remove-empty', async () => {
                const result = await api<UniverseRemoved>('/api/universe/remove-empty', { method: 'POST' })
                setRemoved(result)
                setAdded(null)
                coverage.reload()
                return `Removed ${integer(result.removed)} ${result.removed === 1 ? 'company' : 'companies'} with no data (${integer(result.companyTotal)} left).`
              })
            }}
          >
            {action.busy === 'remove-empty' ? 'Removing…' : `Remove ${integer(emptyCount)} empty ${emptyCount === 1 ? 'company' : 'companies'}`}
          </button>
        </div>
      )}
      {removed && removed.removedSample.length > 0 && (
        <p className="hint">Removed: {removed.removedSample.join(', ')}{removed.removed > removed.removedSample.length ? ', …' : ''}</p>
      )}
      <div className="actions">
        <button
          type="button"
          className="btn secondary"
          disabled={action.busy !== null}
          onClick={() =>
            void action.run('scan', async () => {
              setAdded(null)
              const found = await api<UniverseScan>('/api/universe/scan', { method: 'POST' })
              setScan(found)
              return `${integer(found.candidates)} new ${found.candidates === 1 ? 'company' : 'companies'} found in ${integer(found.instruments)} listed instruments.`
            })
          }
        >
          {action.busy === 'scan' ? 'Scanning…' : 'Scan the NSE list'}
        </button>
        <label className="inline-field">
          <span>Add at most</span>
          <input
            inputMode="numeric"
            placeholder="all"
            value={limit}
            aria-label="Add at most"
            onChange={(event) => setLimit(event.target.value)}
          />
        </label>
        <button
          type="button"
          className="btn primary"
          disabled={!scan || scan.candidates === 0 || action.busy !== null || !validLimit}
          onClick={() =>
            void action.run('add', async () => {
              const result = await api<UniverseAdded>(`/api/universe/add?limit=${limit.trim() || 0}`, { method: 'POST' })
              setAdded(result)
              setScan(null)
              coverage.reload()
              return `Added ${integer(result.inserted)} ${result.inserted === 1 ? 'company' : 'companies'} (${integer(result.companyTotal)} in total).`
            })
          }
        >
          {action.busy === 'add' ? 'Adding…' : 'Add to universe'}
        </button>
      </div>
      {!validLimit && <Notice kind="warn">Enter a whole number from 0 to 5000, or leave it empty to add everything found.</Notice>}
      <Say message={action.message} />

      {scan && (
        <div className="scan">
          <h3>Why the rest was left out</h3>
          {Object.keys(scan.excludedByReason).length === 0 ? (
            <Empty>Nothing was excluded.</Empty>
          ) : (
            <table className="grid small">
              <tbody>
                {Object.entries(scan.excludedByReason).map(([reason, count]) => (
                  <tr key={reason}>
                    <td>{reason}</td>
                    <td className="num">{integer(count)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {scan.missingIndustry > 0 && (
            <p className="hint">{integer(scan.missingIndustry)} of the new companies have no industry in Sharekhan&apos;s list; it is left empty, not guessed.</p>
          )}
          {scan.sample.length > 0 && (
            <>
              <h3>First {scan.sample.length} to be added</h3>
              <table className="grid small">
                <thead>
                  <tr>
                    <th>Symbol</th>
                    <th>Name</th>
                    <th>Industry</th>
                  </tr>
                </thead>
                <tbody>
                  {scan.sample.map((c) => (
                    <tr key={c.symbol}>
                      <td>{c.symbol}</td>
                      <td>{c.companyName ?? '—'}</td>
                      <td>{c.industry ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      )}
      {added && (
        <>
          <p className="hint">{added.note}</p>
          {added.failures.length > 0 && (
            <details>
              <summary>{added.failures.length} could not be added</summary>
              <ul className="failures">
                {added.failures.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </Panel>
  )
}

// ================================================================= recording

const SYMBOLS = /[\s,;]+/

export function parseSymbols(text: string): string[] {
  return [...new Set(text.split(SYMBOLS).map((s) => s.trim().toUpperCase()).filter(Boolean))]
}

function ReportSummary({ report }: { report: ReconciliationReport }) {
  const kind = report.status === 'ok' || report.status === 'nothing_buffered' ? 'ok' : 'warn'
  return (
    <div className="report" aria-label="Last reconciliation">
      <Notice kind={kind}>
        {report.date}: {describeStatus(report)}
      </Notice>
      {report.barsCompared !== undefined && (
        <div className="metrics three">
          <Metric label="Feed completeness" value={report.feedCompleteness == null ? '—' : `${report.feedCompleteness}%`} />
          <Metric label="Close agreement" value={report.agreementRate == null ? '—' : `${report.agreementRate}%`} />
          <Metric label="Official bars stored" value={integer(report.barsStored ?? 0)} />
        </div>
      )}
      {report.symbolsKept && report.symbolsKept.length > 0 && (
        <p className="hint">Kept for another try (official data missing): {report.symbolsKept.join(', ')}</p>
      )}
    </div>
  )
}

export function describeStatus(report: ReconciliationReport): string {
  switch (report.status) {
    case 'ok':
      return 'official bars stored, live bars compared and cleared.'
    case 'nothing_buffered':
      return 'no live bars were recorded, so there was nothing to compare.'
    case 'no_broker_session':
      return 'no Sharekhan session, so nothing was fetched. The recorded bars are kept: connect the broker and reconcile.'
    case 'no_interval_known':
      return 'the minute interval is not known yet. Run the historical download once.'
    case 'kept_buffer_incomplete_official_data':
      return 'official data was missing for some symbols. Their recorded bars are kept.'
    case 'stopped':
      return `stopped early: ${report.detail ?? 'the broker rejected the request'}. Nothing was cleared.`
    case 'database_unavailable':
      return `the database was unavailable: ${report.detail ?? ''}`
    default:
      return report.status
  }
}

function RecordingPanel() {
  const status = usePolled((signal) => api<SessionStatus>('/api/session/status', { signal }), 5000)
  const [text, setText] = useState('')
  const [loaded, setLoaded] = useState(false)
  const [day, setDay] = useState('')
  const [report, setReport] = useState<ReconciliationReport | null>(null)
  const action = useAction()

  // Start from what is already recorded, once; after that the box belongs to the person typing.
  useEffect(() => {
    if (!loaded && status.data) {
      setText(status.data.buffer.recording.join(', '))
      setLoaded(true)
    }
  }, [status.data, loaded])

  const shown = report ?? status.data?.reconciliation.lastReport ?? null
  const buffer = status.data?.buffer
  const symbols = parseSymbols(text)

  return (
    <Panel
      title="Live recording"
      subtitle="Symbols whose minute bars are saved all day, so a restart does not lose the morning. After the close they are checked against the official data."
    >
      <div className="metrics three">
        <Metric label="Recording" value={buffer ? integer(buffer.recording.length) : '—'} />
        <Metric label="Bars in buffer" value={buffer ? integer(buffer.bars) : '—'} />
        <Metric label="Waiting to save" value={buffer ? integer(buffer.pendingBars) : '—'} />
      </div>
      {status.error && <Notice kind="warn">Status unavailable: {status.error}</Notice>}
      {buffer?.lastError && <Notice kind="warn">Recorder: {buffer.lastError}</Notice>}
      {buffer && buffer.barsDropped > 0 && <Notice kind="error">{integer(buffer.barsDropped)} bars were dropped because the database was down for too long.</Notice>}

      <label className="field" htmlFor="record-symbols">
        <span>Symbols to record (comma or space separated, up to 500)</span>
        <textarea
          id="record-symbols"
          rows={3}
          spellCheck={false}
          value={text}
          placeholder="RELIANCE, TCS, INFY"
          onChange={(event) => setText(event.target.value)}
        />
      </label>
      <div className="actions">
        <button
          type="button"
          className="btn primary"
          disabled={action.busy !== null || symbols.length > 500}
          onClick={() =>
            void action.run('watch', async () => {
              const result = await api<{ recording: string[]; unresolved: string[] }>('/api/session/watch', {
                method: 'POST',
                body: { symbols },
              })
              status.reload()
              const missing = result.unresolved.length ? ` Not found in Sharekhan's list: ${result.unresolved.join(', ')}.` : ''
              return `Recording ${result.recording.length} ${result.recording.length === 1 ? 'symbol' : 'symbols'}.${missing}`
            })
          }
        >
          {action.busy === 'watch' ? 'Saving…' : 'Save list'}
        </button>
        <span className="hint">{symbols.length} in the box</span>
      </div>
      {symbols.length > 500 && <Notice kind="warn">That is more than 500 symbols; one broker key carries 1,000 subscriptions and the screens need some.</Notice>}
      <Say message={action.message} />

      <h3>After the close</h3>
      <p className="hint">
        Runs by itself at 18:00 IST on trading days. The recorded bars are never copied into the database: the official bars are
        stored, and the recording is only compared with them.
      </p>
      <div className="actions">
        <label className="inline-field">
          <span>Day</span>
          <input type="date" aria-label="Day to reconcile" value={day} onChange={(event) => setDay(event.target.value)} />
        </label>
        <button
          type="button"
          className="btn secondary"
          disabled={action.busy !== null}
          onClick={() =>
            void action.run('consolidate', async () => {
              const result = await api<ReconciliationReport>(`/api/session/consolidate${day ? `?date=${day}` : ''}`, { method: 'POST' })
              setReport(result)
              status.reload()
              return `Reconciliation finished: ${result.status}.`
            })
          }
        >
          {action.busy === 'consolidate' ? 'Reconciling…' : 'Reconcile now'}
        </button>
      </div>
      {shown ? <ReportSummary report={shown} /> : <p className="hint">No reconciliation has run since the app started.</p>}
    </Panel>
  )
}

export function DataPage() {
  return (
    <div className="data-page">
      <div className="page-head">
        <div>
          <h1>Data</h1>
          <p className="hint">What fills the database behind the charts. Downloads need a live Sharekhan session.</p>
        </div>
      </div>
      <DownloadPanel />
      <UniversePanel />
      <RecordingPanel />
    </div>
  )
}
