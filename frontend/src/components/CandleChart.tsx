import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type UTCTimestamp,
} from 'lightweight-charts'
import { useEffect, useRef, useState } from 'react'
import { Empty, Notice } from './ui'
import { CandleBuffer } from '../lib/candleBuffer'
import { price, volume } from '../lib/format'
import { useMarket, useMarketState } from '../lib/market'
import type { Candle, Exchange, Timeframe } from '../lib/types'
import { Spinner } from './ui'

/**
 * A live candlestick chart.
 *
 * Asks the backend for a snapshot (stored history + today's live candles) and then applies `update`
 * frames as they arrive. Each update carries the bar still forming and, when several ticks conflated
 * across a bar boundary, the bar that just finished as well -- so updates are folded through a
 * CandleBuffer, which knows when the chart library can take an update() and when it needs setData().
 *
 * Candle `time` is India wall-clock time encoded as UTC (see types.ts), which is exactly what the
 * chart prints, so the axis reads 09:15 rather than 03:45.
 */

/** How much history to ask for: enough to fill the screen at each zoom without a heavy query. */
export const HISTORY: Record<Timeframe, number> = {
  '1m': 500, '3m': 400, '5m': 400, '15m': 300, '30m': 250, '45m': 250, '1h': 250, '1d': 250,
}
/** Bars shown on first load; the rest is a scroll away. */
const INITIAL_BARS = 120

function cssVar(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim()
  return value || fallback
}

type Phase = { kind: 'loading' } | { kind: 'ready'; note: string | null } | { kind: 'error'; message: string }

interface Handles {
  chart: IChartApi
  candles: ISeriesApi<'Candlestick'>
  volume: ISeriesApi<'Histogram'>
}

const bar = (c: Candle) => ({ time: c.time as UTCTimestamp, open: c.open, high: c.high, low: c.low, close: c.close })

export function CandleChart({ symbol, exchange = 'NC', timeframe }: { symbol: string; exchange?: Exchange; timeframe: Timeframe }) {
  const { socket } = useMarket()
  const { connection } = useMarketState()
  const host = useRef<HTMLDivElement>(null)
  const handles = useRef<Handles | null>(null)
  const buffer = useRef(new CandleBuffer())
  const hovered = useRef<number | null>(null)
  const [phase, setPhase] = useState<Phase>({ kind: 'loading' })
  const [legend, setLegend] = useState<Candle | null>(null)

  // The chart itself: created once, sized by the library (autoSize), destroyed on unmount.
  useEffect(() => {
    const element = host.current
    if (!element) return
    const up = cssVar('--up', '#2dd4a8')
    const down = cssVar('--down', '#fb7185')
    const chart = createChart(element, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: cssVar('--panel', '#111b31') },
        textColor: cssVar('--muted', '#8798bb'),
        fontFamily: 'inherit',
        attributionLogo: false,
      },
      grid: { vertLines: { color: cssVar('--grid', '#1a2742') }, horzLines: { color: cssVar('--grid', '#1a2742') } },
      rightPriceScale: { borderColor: cssVar('--line', '#223354') },
      timeScale: { borderColor: cssVar('--line', '#223354'), timeVisible: true, secondsVisible: false },
      crosshair: { mode: CrosshairMode.Normal },
    })
    const candles = chart.addSeries(CandlestickSeries, {
      upColor: up, downColor: down, borderVisible: false, wickUpColor: up, wickDownColor: down,
    })
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.08, bottom: 0.24 } })
    const vol = chart.addSeries(HistogramSeries, {
      priceFormat: { type: 'volume' }, priceScaleId: 'volume', lastValueVisible: false, priceLineVisible: false,
    })
    vol.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } })

    chart.subscribeCrosshairMove((param) => {
      const time = typeof param.time === 'number' ? param.time : null
      hovered.current = time
      if (time === null) {
        setLegend(buffer.current.last ?? null)
        return
      }
      setLegend(buffer.current.all().find((c) => c.time === time) ?? null)
    })

    handles.current = { chart, candles, volume: vol }
    return () => {
      handles.current = null
      chart.remove()
    }
  }, [])

  // The data: (re)subscribe whenever the symbol or timeframe changes.
  useEffect(() => {
    const drawAll = () => {
      const h = handles.current
      if (!h) return
      const all = buffer.current.all()
      const up = cssVar('--up-soft', 'rgba(45,212,168,.45)')
      const down = cssVar('--down-soft', 'rgba(251,113,133,.45)')
      h.candles.setData(all.map(bar))
      h.volume.setData(all.map((c) => ({ time: c.time as UTCTimestamp, value: c.volume, color: c.close >= c.open ? up : down })))
    }

    buffer.current.clear()
    hovered.current = null
    setLegend(null)
    setPhase({ kind: 'loading' })
    handles.current?.candles.setData([])
    handles.current?.volume.setData([])

    let alive = true
    let firstSnapshot = true

    const off = socket.on((event) => {
      if (event.kind !== 'frame' || !alive) return
      const frame = event.frame

      if (frame.type === 'snapshot') {
        if (frame.symbol !== symbol || frame.exchange !== exchange || frame.timeframe !== timeframe) return
        buffer.current.setAll(frame.candles)
        drawAll()
        setPhase({ kind: 'ready', note: frame.note })
        setLegend(buffer.current.last ?? null)
        // Frame the recent bars on the FIRST snapshot only. A snapshot replayed after a reconnect
        // must not throw away wherever the user has scrolled or zoomed to.
        if (firstSnapshot) {
          firstSnapshot = false
          const n = buffer.current.size
          handles.current?.chart.timeScale().setVisibleLogicalRange({ from: Math.max(0, n - INITIAL_BARS), to: n + 4 })
        }
        return
      }

      if (frame.type === 'update') {
        let rewrite = false
        let touched = false
        for (const update of frame.candles) {
          if (update.symbol !== symbol || update.exchange !== exchange || update.timeframe !== timeframe) continue
          touched = true
          const how = buffer.current.apply(update)
          const h = handles.current
          if (!h) continue
          if (how === 'rewrite') {
            rewrite = true
          } else if (!rewrite) {
            const up = cssVar('--up-soft', 'rgba(45,212,168,.45)')
            const down = cssVar('--down-soft', 'rgba(251,113,133,.45)')
            h.candles.update(bar(update))
            h.volume.update({ time: update.time as UTCTimestamp, value: update.volume, color: update.close >= update.open ? up : down })
          }
        }
        if (rewrite) drawAll()
        if (touched && hovered.current === null) setLegend(buffer.current.last ?? null)
      }
    })

    socket.subscribeCandles(symbol, exchange, timeframe, HISTORY[timeframe]).catch((error: unknown) => {
      if (!alive) return
      const code = (error as { code?: string }).code
      if (code === 'cancelled' || code === 'closed') return
      setPhase({ kind: 'error', message: error instanceof Error ? error.message : String(error) })
    })

    return () => {
      alive = false
      off()
      socket.unsubscribeCandles(symbol, exchange, timeframe)
    }
  }, [socket, symbol, exchange, timeframe])

  const live = connection === 'open'
  return (
    <div className="chart-wrap" data-testid="chart">
      <div ref={host} className="chart-host" />
      {legend && (
        <div className="legend" aria-live="off" data-testid="legend">
          <span>{legend.iso.replace('T', ' ')}</span>
          <span>O <b>{price(legend.open)}</b></span>
          <span>H <b>{price(legend.high)}</b></span>
          <span>L <b>{price(legend.low)}</b></span>
          <span>C <b className={legend.close >= legend.open ? 'up' : 'down'}>{price(legend.close)}</b></span>
          <span>Vol <b>{volume(legend.volume)}</b></span>
        </div>
      )}
      {phase.kind === 'loading' && (
        <div className="chart-overlay">
          <Spinner label="Loading chart…" />
        </div>
      )}
      {phase.kind === 'error' && (
        <div className="chart-overlay">
          <Notice kind="error">{phase.message}</Notice>
        </div>
      )}
      {phase.kind === 'ready' && phase.note && buffer.current.size === 0 && (
        <div className="chart-overlay">
          <Empty>{phase.note}</Empty>
        </div>
      )}
      {!live && phase.kind !== 'error' && (
        <div className="chart-banner" role="status">
          {connection === 'reconnecting' || connection === 'connecting' ? 'Reconnecting to the live feed…' : 'Live feed disconnected'}
        </div>
      )}
    </div>
  )
}
