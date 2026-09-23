import { useEffect, useState } from 'react'
import { ApiError, api, messageOf } from '../lib/api'
import { price } from '../lib/format'
import { Notice, Panel, Spinner } from './ui'
import type { Prediction, Timeframe } from '../lib/types'

/**
 * The prediction panel: plumbing only. No model is designated production-ready yet (see the
 * per-branch status docs at the repo root), so most of the time this shows an honest "no service
 * running" -- an everyday state, not an error -- until `PREDICTION_SERVICE_URL` points at a real one.
 *
 * Polled with a plain interval rather than `usePolled`: that hook collapses a failure down to a
 * message string, and telling "the service isn't running" apart from "not enough bars for this
 * symbol yet" needs the error's `code` too.
 */

const POLL_MS = 20_000

interface Failure {
  message: string
  code?: string
}

function usePrediction(symbol: string, timeframe: Timeframe) {
  const [data, setData] = useState<Prediction | null>(null)
  const [failure, setFailure] = useState<Failure | null>(null)
  const [loading, setLoading] = useState(true)

  // `symbol`/`timeframe` are the effect's own dependencies, so a change to either tears this effect
  // down (running the cleanup below, which flips `alive`) before a new one starts. That single flag
  // is therefore enough to drop a response that arrives after the symbol has moved on -- whether it
  // arrives late (a race) or is rejected because of the abort below; a request from a still-current
  // effect is never torn down mid-flight, so there is no case `alive` alone leaves uncovered.
  useEffect(() => {
    let alive = true
    const controller = new AbortController()
    setData(null)
    setFailure(null)
    setLoading(true)

    const run = () => {
      api<Prediction>(`/api/prediction?symbol=${encodeURIComponent(symbol)}&timeframe=${timeframe}`, {
        signal: controller.signal,
      })
        .then((result) => {
          if (!alive) return
          setData(result)
          setFailure(null)
          setLoading(false)
        })
        .catch((error: unknown) => {
          if (!alive) return
          setData(null)
          setFailure({ message: messageOf(error), code: error instanceof ApiError ? error.code : undefined })
          setLoading(false)
        })
    }
    run()
    const timer = setInterval(run, POLL_MS)
    return () => {
      alive = false
      controller.abort()
      clearInterval(timer)
    }
  }, [symbol, timeframe])

  return { data, failure, loading }
}

/** "2026-09-21T15:15:00" -> "21/09/26 15:15". Sliced, not re-parsed into a Date: the model's
 * timestamps are naive IST wall-clock, like every other timestamp in this app, and re-parsing would
 * risk the browser's own time zone silently shifting it. */
function shortStamp(iso: string): string {
  const [date, time] = iso.split('T')
  if (!date || !time) return iso
  const [year, month, day] = date.split('-')
  if (!year || !month || !day) return iso
  return `${day}/${month}/${year.slice(2)} ${time.slice(0, 5)}`
}

/** A plain, unsigned percentage: `signed()`/`percent()` in lib/format are for CHANGES (a "+" or "−"
 * prefix), and a confidence or probability is never negative, so that prefix would be misleading. */
function pct(fraction: number, digits: number): string {
  return `${(fraction * 100).toFixed(digits)}%`
}

/** UP/DOWN/anything-else, without assuming a specific model's class names. */
function directionTone(direction: string): 'up' | 'down' | 'flat' {
  const upper = direction.toUpperCase()
  if (upper.includes('UP') || upper.includes('BUY') || upper.includes('LONG')) return 'up'
  if (upper.includes('DOWN') || upper.includes('SELL') || upper.includes('SHORT')) return 'down'
  return 'flat'
}

function ProbabilityBar({ label, value }: { label: string; value: number }) {
  const tone = directionTone(label)
  return (
    <div className="prob-row">
      <span className="prob-label">{label}</span>
      <div className="prob-track">
        <div className={`prob-fill ${tone}`} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      </div>
      <span className={`prob-value ${tone}`}>{pct(value, 0)}</span>
    </div>
  )
}

function Unavailable({ failure }: { failure: Failure }) {
  if (failure.code === 'prediction_service_unreachable') {
    return (
      <Notice kind="info">
        No prediction service is running yet. This panel fills in on its own once one is connected --
        nothing else needs to change.
      </Notice>
    )
  }
  if (failure.code === 'insufficient_data' || failure.code === 'model_missing') {
    return <Notice kind="warn">{failure.message}</Notice>
  }
  return <Notice kind="error">{failure.message}</Notice>
}

export function PredictionPanel({ symbol, timeframe }: { symbol: string; timeframe: Timeframe }) {
  const { data, failure, loading } = usePrediction(symbol, timeframe)

  return (
    <Panel className="prediction-panel" title="Prediction" subtitle={data ? data.experiment : 'No model connected yet'}>
      {loading && !data && !failure ? (
        <Spinner label="Checking…" />
      ) : failure ? (
        <Unavailable failure={failure} />
      ) : data ? (
        <>
          <div className="prediction-headline">
            <span className={`prediction-direction ${directionTone(data.direction)}`}>{data.direction}</span>
            <span className="prediction-confidence">{pct(data.confidence, 1)} confidence</span>
          </div>
          {!data.confidence_calibrated && (
            <p className="hint">Not calibrated: read this as a ranking, not a true probability.</p>
          )}
          <div className="prob-bars">
            {Object.entries(data.probabilities).map(([label, value]) => (
              <ProbabilityBar key={label} label={label} value={value} />
            ))}
          </div>
          {data.pattern && data.pattern !== 'none' && (
            <p className="hint">
              Pattern: <b>{data.pattern}</b>
              {data.pattern_reason ? ` — ${data.pattern_reason}` : ''}
            </p>
          )}
          <dl className="kv">
            <div><dt>Last close</dt><dd>{price(data.last_close)}</dd></div>
            <div><dt>Window end</dt><dd>{shortStamp(data.window_end)}</dd></div>
            <div><dt>Bars used</dt><dd>{data.bars_used} of {data.bars_available}</dd></div>
            <div><dt>Horizon</dt><dd>{data.horizon_bars} bars ahead</dd></div>
          </dl>
          <small className="hint">Generated {shortStamp(data.generated_at)}</small>
        </>
      ) : null}
    </Panel>
  )
}
