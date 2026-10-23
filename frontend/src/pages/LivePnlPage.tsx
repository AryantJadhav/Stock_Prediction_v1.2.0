import { useMemo } from 'react'
import { Empty, Notice, Panel, Spinner } from '../components/ui'
import { api } from '../lib/api'
import { DASH, integer, isNum, percent, price, tone } from '../lib/format'
import type { HeldQuote } from '../lib/holdings'
import { usePolled } from '../lib/hooks'
import { useHeldQuotes, useWatch } from '../lib/market'
import type { PaperAccount, PaperDay, PaperPosition, PnlResponse } from '../lib/types'

// The paper engine trades on 5-minute bars; between bars, open positions are valued at the live price.
const REFRESH_MS = 15_000
const NO_SYMBOLS: string[] = []
const NO_QUOTES: ReadonlyMap<string, HeldQuote> = new Map()

export interface LivePosition extends PaperPosition {
  live_price: number | null
  /** The live price has reached the stop or target; the sale is booked when the 5-minute bar closes. */
  touched: 'stop' | 'target' | null
}

export interface LiveAccount extends PaperAccount {
  open_live: LivePosition[]
  /** At least one open position is valued at a streamed price rather than the last bar's close. */
  streaming: boolean
}

/** The account re-valued at live prices: each open position moves by shares x (live - last bar's close),
 *  the other way for a short sale. */
export function liveMark(account: PaperAccount, quotes: ReadonlyMap<string, HeldQuote>): LiveAccount {
  let delta = 0
  let streaming = false
  const open_live = account.open_positions.map((p): LivePosition => {
    const ltp = quotes.get(p.symbol)?.ltp
    const live = isNum(ltp) && ltp > 0 ? ltp : null
    const sign = p.side === 'short' ? -1 : 1
    const move = live !== null && isNum(p.last_price) ? sign * p.shares * (live - p.last_price) : 0
    if (live !== null) streaming = true
    delta += move
    const at = live ?? p.last_price
    // a buy is stopped below and takes profit above; a short sale the other way round
    const beyond = (level: number | null, above: boolean) => isNum(at) && isNum(level) && (above ? at >= level : at <= level)
    let touched: LivePosition['touched'] = null
    if (beyond(p.stop_price, sign < 0)) touched = 'stop'
    else if (beyond(p.target_price, sign > 0)) touched = 'target'
    return { ...p, live_price: live, pnl: isNum(p.pnl) ? p.pnl + move : p.pnl, touched }
  })
  const value = account.value + delta
  const fund = account.value - account.total_pnl
  return {
    ...account, open_live, streaming, value,
    today_pnl: account.today_pnl + delta, today_return: value / account.start_value - 1,
    total_pnl: account.total_pnl + delta, total_return: value / fund - 1,
    unrealised_pnl: account.unrealised_pnl + delta,
  }
}

function clockNow(): string {
  return new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', hour12: false })
}

const EXIT_LABELS: Record<string, string> = {
  stop: 'Stop-loss',
  target: 'Target',
  time: 'After 5 min',
  session_end: 'Market close',
}

/** "+₹1,234.50" / "−₹80.00": the sign first, so a loss reads as one at a glance. */
export function rupees(value: number | null | undefined, signedValue = false): string {
  if (!isNum(value)) return DASH
  const sign = value < 0 ? '−' : signedValue && value > 0 ? '+' : ''
  return `${sign}₹${price(Math.abs(value))}`
}

/** A fraction (0.0123) as a signed percentage ("+1.23%"). */
function ratio(value: number | null | undefined, digits = 2): string {
  return isNum(value) ? percent(value * 100, digits) : DASH
}

function longDay(day: string): string {
  const date = new Date(`${day}T00:00:00`)
  return Number.isNaN(date.getTime()) ? day : date.toLocaleDateString('en-IN', { weekday: 'short', day: 'numeric', month: 'short' })
}

function AccountSummary({ account }: { account: LiveAccount }) {
  const wins = account.trades ? `${integer(account.winning_trades)} of ${integer(account.trades)}` : 'None yet'
  return (
    <section className="pnl-account" aria-label="Paper account">
      <small>Account value{account.streaming ? ' · live prices' : ''}</small>
      <b className="pnl-value">{rupees(account.value)}</b>
      <div className="metrics pnl-metrics">
        <article className="metric"><small>Today</small><b className={tone(account.today_pnl)}>{rupees(account.today_pnl, true)}</b><small>{ratio(account.today_return)}</small></article>
        <article className="metric"><small>Since the start</small><b className={tone(account.total_pnl)}>{rupees(account.total_pnl, true)}</b><small>{ratio(account.total_return)}</small></article>
        <article className="metric"><small>Winning trades today</small><b>{wins}</b><small>{isNum(account.win_rate) ? `${(account.win_rate * 100).toFixed(1)}% won` : DASH}</small></article>
        <article className="metric"><small>Open now</small><b>{integer(account.open_positions.length)}</b><small>{account.open_positions.length ? `${rupees(account.invested)} invested` : 'None'}</small></article>
        <article className="metric"><small>Not yet sold</small><b className={tone(account.unrealised_pnl)}>{rupees(account.unrealised_pnl, true)}</b><small>open positions</small></article>
        <article className="metric"><small>Largest dip today</small><b>{isNum(account.max_drawdown) && account.max_drawdown < 0 ? ratio(account.max_drawdown) : DASH}</b><small>from the day's high</small></article>
      </div>
    </section>
  )
}

/** The account's value through the day. Plain SVG: one line needs no chart library. */
function EquityChart({ account, live }: { account: PaperAccount; live: number | null }) {
  const points = live === null ? account.equity : [...account.equity, { time: clockNow(), value: live }]
  if (points.length < 2) return <p className="hint">The chart appears once two 5-minute bars have closed.</p>
  const values = [account.start_value, ...points.map((p) => p.value)]
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const span = hi - lo || Math.max(1, hi * 0.001)
  const W = 600
  const Hgt = 160
  const x = (i: number) => (i / (points.length - 1)) * W
  const y = (v: number) => Hgt - ((v - lo) / span) * (Hgt - 8) - 4
  const first = points[0]?.time
  const last = points.at(-1)
  return (
    <figure className="pnl-chart">
      <div className="pnl-plot">
        <div className="pnl-axis" aria-hidden="true">
          <span>{rupees(hi)}</span>
          <span>{rupees(lo)}</span>
        </div>
        <svg viewBox={`0 0 ${W} ${Hgt}`} preserveAspectRatio="none" role="img"
          aria-label={`Account value from ${first} to ${last?.time}: ${rupees(last?.value)}`}>
          <line className="base" x1={0} x2={W} y1={y(account.start_value)} y2={y(account.start_value)} />
          <polyline className="line" fill="none" points={points.map((p, i) => `${x(i).toFixed(1)},${y(p.value).toFixed(1)}`).join(' ')} />
        </svg>
      </div>
      <figcaption className="pnl-times">
        <span>{first}</span>
        <span>{last?.time}</span>
      </figcaption>
    </figure>
  )
}

const TOUCHED = { stop: 'At stop-loss', target: 'At target' } as const
const SIDE = { long: 'Buy', short: 'Short sell' } as const

function Side({ side }: { side: 'long' | 'short' }) {
  return <span className={`side ${side}`}>{SIDE[side] ?? side}</span>
}

function OpenTable({ account }: { account: LiveAccount }) {
  if (!account.open_live.length) return <Empty>No open positions right now.</Empty>
  return (
    <div className="table-scroll pnl-table" role="region" aria-label="Open positions" tabIndex={0}>
      <table className="grid small">
        <thead>
          <tr>
            <th>Stock</th><th>Side</th><th>Opened at</th><th className="num">Shares</th><th className="num">Entry price</th>
            <th className="num">Live price</th><th className="num">Stop-loss</th><th className="num">Target</th><th className="num">P&amp;L</th>
            <th>Note</th>
          </tr>
        </thead>
        <tbody>
          {account.open_live.map((p) => (
            <tr key={p.symbol}>
              <td><b>{p.symbol}</b></td><td><Side side={p.side} /></td><td>{p.entry_time}</td><td className="num">{integer(p.shares)}</td>
              <td className="num">{price(p.entry_price)}</td>
              <td className="num" title={p.live_price === null ? 'Close of the last 5-minute bar (no live price yet)' : 'Live price'}>
                {price(p.live_price ?? p.last_price)}
              </td>
              <td className="num">{price(p.stop_price)}</td><td className="num">{price(p.target_price)}</td>
              <td className={`num ${tone(p.pnl)}`}>{rupees(p.pnl, true)}</td>
              <td>{p.touched ? <span className={`pill ${p.touched === 'target' ? 'ok' : 'bad'}`}>{TOUCHED[p.touched]}</span> : null}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function TradesTable({ account }: { account: PaperAccount }) {
  if (!account.closed_trades.length) return <Empty>No trade has closed yet today.</Empty>
  return (
    <div className="table-scroll pnl-table" role="region" aria-label="Closed trades" tabIndex={0}>
      <table className="grid small">
        <thead>
          <tr>
            <th>Stock</th><th>Side</th><th>Opened</th><th>Closed</th><th className="num">Shares</th><th className="num">Entry price</th>
            <th className="num">Exit price</th><th>Closed because</th><th className="num">P&amp;L</th>
          </tr>
        </thead>
        <tbody>
          {account.closed_trades.map((t, i) => (
            <tr key={`${t.symbol}-${t.entry_time}-${i}`}>
              <td><b>{t.symbol}</b></td><td><Side side={t.side} /></td><td>{t.entry_time}</td><td>{t.exit_time}</td><td className="num">{integer(t.shares)}</td>
              <td className="num">{price(t.entry_price)}</td><td className="num">{price(t.exit_price)}</td>
              <td>{EXIT_LABELS[t.exit_reason] ?? t.exit_reason}</td>
              <td className={`num ${tone(t.pnl)}`}>{rupees(t.pnl, true)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function DaysTable({ days }: { days: PaperDay[] }) {
  return (
    <div className="table-scroll pnl-table" role="region" aria-label="Day by day" tabIndex={0}>
      <table className="grid small">
        <thead>
          <tr>
            <th>Day</th><th className="num">Start</th><th className="num">End</th><th className="num">P&amp;L</th>
            <th className="num">Trades</th><th className="num">Won</th>
          </tr>
        </thead>
        <tbody>
          {[...days].reverse().map(({ day, no_cost: d }) => (
            <tr key={day}>
              <td>{longDay(day)}</td><td className="num">{price(d.start_value)}</td><td className="num">{price(d.value)}</td>
              <td className={`num ${tone(d.today_pnl)}`}>{rupees(d.today_pnl, true)}</td>
              <td className="num">{integer(d.trades)}</td>
              <td className="num">{isNum(d.win_rate) ? `${(d.win_rate * 100).toFixed(1)}%` : DASH}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** Live P&L: a ₹1 lakh paper account trading the 5-minute predictions as they are published. Nothing here places a real order. */
export function LivePnlPage() {
  const { data, error, loading, updatedAt } = usePolled(
    (signal) => api<PnlResponse>('/api/prediction/pnl', { signal }),
    REFRESH_MS,
  )
  const stamp = updatedAt?.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  const subtitle = 'Paper trading the 5-minute predictions with ₹1 lakh · open positions at live prices'
  const trading = Boolean(data?.today && !data.session_closed)
  const symbols = useMemo(
    () => (trading && data ? data.accounts.no_cost.open_positions.map((p) => p.symbol) : NO_SYMBOLS),
    [trading, data],
  )
  useWatch(symbols, ['NC'], symbols.length > 0)
  const quotes = useHeldQuotes(symbols)

  if (!data) {
    return (
      <Panel className="page-panel" title="Live P&L" subtitle={subtitle}>
        {loading ? <Spinner label="Loading the paper account…" /> : <Empty>{error ?? 'No live paper trading yet.'}</Empty>}
      </Panel>
    )
  }

  const account = liveMark(data.accounts.no_cost, trading ? quotes : NO_QUOTES)
  const status = !data.today
    ? null
    : data.session_closed
      ? <span className="pill">Market closed · final</span>
      : <span className="pill ok"><span className="dot" aria-hidden="true" />Live{account.streaming ? ' prices' : ''} · trades to the {data.last_bar} bar</span>

  return (
    <Panel className="page-panel pnl-page" title="Live P&L" subtitle={subtitle}
      actions={<div className="pnl-actions">{status}{stamp && <small className="live-stamp">Updated {stamp}</small>}</div>}>
      {error && <Notice kind="warn">Could not refresh: {error}</Notice>}
      {!data.today && (
        <Notice>
          Showing {longDay(data.day)}, the last day traded. Today's paper trading starts with the first 5-minute
          prediction, which needs the app running and the broker connected.
        </Notice>
      )}
      <AccountSummary account={account} />

      <h3 className="pnl-heading">Account value {data.today ? 'today' : `on ${longDay(data.day)}`}</h3>
      <EquityChart account={data.accounts.no_cost} live={trading && account.streaming ? account.value : null} />

      <h3 className="pnl-heading">Open positions</h3>
      <OpenTable account={account} />
      <h3 className="pnl-heading">Closed trades{account.trades ? ` (${account.trades})` : ''}</h3>
      <TradesTable account={account} />
      <h3 className="pnl-heading">Day by day</h3>
      <DaysTable days={data.days} />

      <p className="hint pnl-rules">
        How it works: the account started with ₹1 lakh on {longDay(data.started)} and makes the trades the 5-minute
        prediction suggests, as soon as they are published — a buy when it expects a stock to rise, a short sell (sold
        first, bought back the same day) when it expects it to fall; highest confidence first, whole shares, the
        suggested share of the account, at most 20 stocks at a time. Each trade is closed at its stop-loss, at its
        target or after the next 5 minutes, and everything is closed before the market closes. Trades use each 5-minute
        bar's closing price and times are when the bar closed; in between, open positions are valued at the live price.
        Trading costs are not included. This is paper trading: no real order is placed.
      </p>
    </Panel>
  )
}
