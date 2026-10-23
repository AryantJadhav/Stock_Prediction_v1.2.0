import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, api, messageOf } from '../lib/api'
import { integer, price } from '../lib/format'
import { useStored } from '../lib/hooks'
import { Notice, Panel, Spinner } from './ui'
import { HORIZON_LABELS, INTRADAY_HORIZONS, PERIOD_HINTS, PERIOD_LABELS, PREDICTION_PERIODS, apiPeriod } from '../lib/types'
import type { Decision, IntradayHorizon, Prediction, PredictionPeriod, Timeframe } from '../lib/types'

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

function usePrediction(symbol: string, timeframe: Timeframe, period: string) {
  const [data, setData] = useState<Prediction | null>(null)
  const [failure, setFailure] = useState<Failure | null>(null)
  const [loading, setLoading] = useState(true)
  // The Predict button: re-asks right now, between the automatic polls, keeping what is on screen
  // until the answer arrives. `runRef` always holds the CURRENT effect's request, so a click can
  // never ask about a symbol or period the user has already moved away from.
  const [busy, setBusy] = useState(false)
  const [predictedAt, setPredictedAt] = useState<string | null>(null)
  const runRef = useRef<(() => void) | null>(null)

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
    setPredictedAt(null)

    const run = () => {
      api<Prediction>(`/api/prediction?symbol=${encodeURIComponent(symbol)}&timeframe=${timeframe}&period=${period}`, {
        signal: controller.signal,
      })
        .then((result) => {
          if (!alive) return
          setData(result)
          setFailure(null)
          setLoading(false)
          setBusy(false)
          setPredictedAt(new Date().toLocaleTimeString('en-IN', { hour12: false, timeZone: 'Asia/Kolkata' }))
        })
        .catch((error: unknown) => {
          if (!alive) return
          setData(null)
          setFailure({ message: messageOf(error), code: error instanceof ApiError ? error.code : undefined })
          setLoading(false)
          setBusy(false)
        })
    }
    runRef.current = run
    run()
    const timer = setInterval(run, POLL_MS)
    return () => {
      alive = false
      controller.abort()
      clearInterval(timer)
      runRef.current = null
      setBusy(false)
    }
  }, [symbol, timeframe, period])

  const predict = useCallback(() => {
    if (!runRef.current) return
    setBusy(true)
    runRef.current()
  }, [])

  return { data, failure, loading, busy, predictedAt, predict }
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

const VERDICT: Record<string, string> = { UP: 'Likely to beat the market', DOWN: 'Likely to lag the market', NEUTRAL: 'No clear edge' }

/** "2026-10-15" -> "15/10/26". */
function shortDate(day: string): string {
  const [year, month, date] = day.split('-')
  return year && month && date ? `${date}/${month}/${year.slice(2)}` : day
}

function rupees(value: number | null): string {
  return value == null ? '—' : `₹${integer(value)}`
}

/** The decision layer's trading view: where the stock ranks today and what the fuzzy controller would do. */
function DecisionView({ decision, horizonBars }: { decision: Decision; horizonBars: number }) {
  const better = Math.round(decision.rank_pct * 100)
  const news = decision.news_risk
  const short = decision.side === 'short' && decision.shares > 0
  const none = decision.short_allowed
    ? `None (needs ${pct(decision.buy_threshold, 0)} confidence up to buy, or down to short sell)`
    : `None (confidence below ${pct(decision.buy_threshold, 0)})`
  return (
    <>
      <dl className="kv decision-kv">
        <div><dt>Rank today</dt><dd>Better than {better}% of {decision.universe} stocks</dd></div>
        <div>
          <dt>{short ? 'Suggested short sell' : 'Suggested buy'}</dt>
          <dd>{decision.shares > 0
            ? `${integer(decision.shares)} shares (${rupees(decision.amount)} of ${rupees(decision.fund)})${short ? ', bought back the same day' : ''}`
            : none}</dd>
        </div>
        <div><dt>Stop-loss</dt><dd>{decision.stop_price == null ? '—' : `${price(decision.stop_price)} (${short ? '+' : '−'}${pct(decision.stop_pct ?? 0, 1)})`}</dd></div>
        <div><dt>Target</dt><dd>{decision.target_price == null ? '—' : `${price(decision.target_price)} (${short ? '−' : '+'}${pct(decision.target_pct ?? 0, 1)})`}</dd></div>
        <div><dt>Risk-reward</dt><dd>{decision.risk_reward == null ? '—' : decision.risk_reward.toFixed(2)}</dd></div>
        <div><dt>News risk</dt><dd>{news == null ? 'No recent news' : `${news >= 0.7 ? 'High' : 'Normal'} (${pct(news, 0)})`}</dd></div>
        <div>
          <dt>Decided at</dt>
          <dd>{decision.decided_at.includes('T')
            ? `${shortStamp(decision.decided_at)} bar close`
            : `${shortDate(decision.decided_at)} close`} · {decision.about}</dd>
        </div>
        {decision.bars_left != null && decision.bars_left < horizonBars && (
          <div><dt>Too late today</dt><dd>The session ends before this look-ahead; no new intraday position</dd></div>
        )}
      </dl>
      <p className="hint">Research output ({decision.gate}). Use for paper trading, not as investment advice.</p>
    </>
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

/** Intraday / Short Term / Long Term. Remembered like the chart timeframe. */
function PeriodPicker({ period, onChange }: { period: PredictionPeriod; onChange: (p: PredictionPeriod) => void }) {
  return (
    <div className="seg" role="group" aria-label="Prediction period">
      {PREDICTION_PERIODS.map((p) => (
        <button key={p} type="button" className={p === period ? 'on' : ''} aria-pressed={p === period}
          title={PERIOD_HINTS[p]} onClick={() => onChange(p)}>
          {PERIOD_LABELS[p]}
        </button>
      ))}
    </div>
  )
}

/** Under Intraday: how far ahead -- 5, 15 or 45 minutes. */
function HorizonPicker({ horizon, onChange }: { horizon: IntradayHorizon; onChange: (h: IntradayHorizon) => void }) {
  return (
    <div className="seg" role="group" aria-label="Intraday horizon">
      {INTRADAY_HORIZONS.map((h) => (
        <button key={h} type="button" className={h === horizon ? 'on' : ''} aria-pressed={h === horizon}
          title={`Next ${HORIZON_LABELS[h]}`} onClick={() => onChange(h)}>
          {HORIZON_LABELS[h]}
        </button>
      ))}
    </div>
  )
}

export function PredictionPanel({ symbol, timeframe }: { symbol: string; timeframe: Timeframe }) {
  const [period, setPeriod] = useStored<PredictionPeriod>('stockpulse.predictionPeriod', 'short', PREDICTION_PERIODS)
  const [horizon, setHorizon] = useStored<IntradayHorizon>('stockpulse.intradayHorizon', '15m', INTRADAY_HORIZONS)
  const { data, failure, loading, busy, predictedAt, predict } = usePrediction(symbol, timeframe, apiPeriod(period, horizon))
  const hint = period === 'intraday' ? `Next ${HORIZON_LABELS[horizon]}, closed the same day` : PERIOD_HINTS[period]
  const subtitle = `${PERIOD_LABELS[period]} · ${hint}${data ? ` · ${data.experiment}` : failure?.code === 'prediction_service_unreachable' ? ' · no model connected yet' : ''}`

  return (
    <Panel className="prediction-panel" title="Prediction" subtitle={subtitle}
      actions={
        <div className="prediction-actions">
          <PeriodPicker period={period} onChange={setPeriod} />
          {period === 'intraday' && <HorizonPicker horizon={horizon} onChange={setHorizon} />}
          <button type="button" className="btn primary" onClick={predict} disabled={busy || loading}>
            {busy ? 'Predicting…' : 'Predict'}
          </button>
        </div>
      }>
      {loading && !data && !failure ? (
        <Spinner label="Checking…" />
      ) : failure ? (
        <Unavailable failure={failure} />
      ) : data ? (
        <>
          <div className="prediction-headline">
            <span className={`prediction-direction ${directionTone(data.direction)}`}>{data.direction}</span>
            <span className="prediction-confidence">
              {data.decision && VERDICT[data.direction] ? `${VERDICT[data.direction]} · ` : ''}{pct(data.confidence, 1)} confidence
            </span>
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
          {data.decision ? (
            <DecisionView decision={data.decision} horizonBars={data.horizon_bars} />
          ) : (
            <dl className="kv">
              <div><dt>Last close</dt><dd>{price(data.last_close)}</dd></div>
              <div><dt>Window end</dt><dd>{shortStamp(data.window_end)}</dd></div>
              <div><dt>Bars used</dt><dd>{data.bars_used} of {data.bars_available}</dd></div>
              <div><dt>Horizon</dt><dd>{data.horizon_bars} bars ahead</dd></div>
            </dl>
          )}
          <small className="hint">
            Generated {shortStamp(data.generated_at)}{predictedAt ? ` · last predicted ${predictedAt}` : ''}
          </small>
        </>
      ) : null}
    </Panel>
  )
}
