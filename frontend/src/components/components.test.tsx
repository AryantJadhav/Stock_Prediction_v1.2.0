import { act, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Candle } from '../lib/types'
import { windowRange } from '../lib/virtual'
import { FakeSocket, MARKET, candle, candleUpdate, quote, renderApp, snapshot } from '../test/helpers'
import { CandleChart } from './CandleChart'
import { QuoteHeader } from './QuoteHeader'
import { SymbolList, filterCompanies, ROW_HEIGHT } from './SymbolList'
import { FeedPill, MarketPill } from './StatusPills'

// ---- a recording stand-in for the chart library (jsdom has no canvas)
const chartLog = vi.hoisted(() => ({
  created: 0, removed: 0,
  candleData: [] as unknown[][], candleUpdates: [] as unknown[], volUpdates: [] as unknown[], ranges: [] as unknown[],
  crosshair: null as null | ((p: { time?: number }) => void),
}))
vi.mock('lightweight-charts', () => {
  const series = (kind: string) => ({
    kind,
    setData: (d: unknown[]) => { if (kind === 'candles') chartLog.candleData.push(d) },
    update: (d: unknown) => { (kind === 'candles' ? chartLog.candleUpdates : chartLog.volUpdates).push(d) },
    priceScale: () => ({ applyOptions: () => undefined }),
  })
  return {
    ColorType: { Solid: 'solid' }, CrosshairMode: { Normal: 0 }, CandlestickSeries: 'candles', HistogramSeries: 'hist',
    createChart: () => {
      chartLog.created += 1
      return {
        addSeries: (kind: string) => series(kind),
        subscribeCrosshairMove: (fn: (p: { time?: number }) => void) => { chartLog.crosshair = fn },
        timeScale: () => ({ setVisibleLogicalRange: (r: unknown) => chartLog.ranges.push(r) }),
        remove: () => { chartLog.removed += 1 },
      }
    },
  }
})

beforeEach(() => {
  chartLog.created = chartLog.removed = 0
  chartLog.candleData.length = chartLog.candleUpdates.length = chartLog.volUpdates.length = chartLog.ranges.length = 0
})
afterEach(() => vi.unstubAllGlobals())

// ============================================================ status pills

describe('status pills', () => {
  it('say what is wrong with the connection before anything about the feed', () => {
    const { socket } = renderApp(<FeedPill />)
    act(() => socket.setState('reconnecting'))
    expect(screen.getByTestId('feed-pill')).toHaveTextContent('Reconnecting…')
    expect(screen.getByTestId('feed-pill')).toHaveClass('warn')
    act(() => socket.setState('closed'))
    expect(screen.getByTestId('feed-pill')).toHaveTextContent('Disconnected')
  })

  it('translate each feed state into words, with the backend explanation as the tooltip', () => {
    const { socket } = renderApp(<FeedPill />)
    act(() => socket.setState('open'))
    const cases: Array<[string, string, string]> = [
      ['live', 'Live', 'ok'], ['market_closed', 'Market closed', 'muted'], ['no_broker_session', 'Broker not connected', 'bad'],
      ['feed_down', 'Feed down', 'bad'], ['waiting', 'Waiting for ticks', 'warn'], ['no_ticks', 'No ticks', 'warn'],
      ['ticks_unmatched', 'Ticks not matching', 'bad'], ['idle', 'Idle', 'muted'],
    ]
    for (const [state, text, tone] of cases) {
      act(() => socket.frame({ type: 'status', state: state as never, detail: `detail for ${state}`, market: MARKET }))
      const pill = screen.getByTestId('feed-pill')
      expect(pill).toHaveTextContent(text)
      expect(pill).toHaveClass(tone)
      expect(pill).toHaveAttribute('title', `detail for ${state}`)
    }
  })

  it('shows the market state and time left only while it is open', () => {
    const { socket } = renderApp(<MarketPill />)
    expect(screen.getByText('Market –')).toBeInTheDocument()
    act(() => socket.frame({ type: 'status', state: 'live', detail: '', market: MARKET }))
    expect(screen.getByTestId('market-pill')).toHaveTextContent('Market open · 5h 30m left')
    act(() => socket.frame({ type: 'status', state: 'market_closed', detail: '', market: { ...MARKET, state: 'CLOSED', minutesRemaining: 0 } }))
    expect(screen.getByTestId('market-pill')).toHaveTextContent('Market closed')
    expect(screen.getByTestId('market-pill')).not.toHaveTextContent('left')
  })
})

// ============================================================= quote header

describe('QuoteHeader', () => {
  it('shows dashes, never zeros, until a price arrives', () => {
    renderApp(<QuoteHeader symbol="RELIANCE" name="Reliance Industries" />)
    expect(screen.getByTestId('ltp')).toHaveTextContent('–')
    expect(screen.getByText('Reliance Industries')).toBeInTheDocument()
    expect(screen.getByTestId('quote-head')).not.toHaveTextContent('0.00')
  })

  it('updates live from the store, and only for its own symbol', () => {
    const { socket } = renderApp(<QuoteHeader symbol="RELIANCE" name={null} />)
    act(() => socket.frame({ type: 'update', serverTime: 1, quotes: [quote('TCS', 3200)], candles: [] }))
    expect(screen.getByTestId('ltp')).toHaveTextContent('–')
    act(() => socket.frame({ type: 'update', serverTime: 2, quotes: [quote('RELIANCE', 1302.5)], candles: [] }))
    expect(screen.getByTestId('ltp')).toHaveTextContent('1,302.50')
    expect(screen.getByTestId('quote-head')).toHaveTextContent('+1,202.50')     // change against previous close 100
    expect(screen.getByText('10:00:05')).toBeInTheDocument()                    // "as of" from Sharekhan's day-first stamp
    expect(screen.getByText('NSE equity')).toBeInTheDocument()
  })

  it('colours the change by direction', () => {
    const { socket, container } = renderApp(<QuoteHeader symbol="X" name={null} />)
    act(() => socket.frame({ type: 'update', serverTime: 1, quotes: [quote('X', 90)], candles: [] }))
    expect(container.querySelector('.chg')).toHaveClass('down')
    act(() => socket.frame({ type: 'update', serverTime: 2, quotes: [quote('X', 110)], candles: [] }))
    expect(container.querySelector('.chg')).toHaveClass('up')
  })
})

// ================================================================== windowing

describe('windowRange', () => {
  it('renders only what is in view plus a little overscan', () => {
    expect(windowRange(0, 440, 44, 2000)).toEqual({ start: 0, end: 16 })            // 10 visible + 6 overscan
    expect(windowRange(4400, 440, 44, 2000)).toEqual({ start: 94, end: 116 })
  })
  it('never runs past either end', () => {
    expect(windowRange(0, 440, 44, 5)).toEqual({ start: 0, end: 5 })
    expect(windowRange(999_999, 440, 44, 100)).toEqual({ start: 93, end: 100 })
    expect(windowRange(-50, 440, 44, 100).start).toBe(0)
  })
  it('handles an empty list and a zero row height', () => {
    expect(windowRange(0, 400, 44, 0)).toEqual({ start: 0, end: 0 })
    expect(windowRange(0, 400, 0, 10)).toEqual({ start: 0, end: 0 })
  })
})

describe('SymbolList', () => {
  const companies = Array.from({ length: 2000 }, (_, i) => ({ symbol: `SYM${String(i).padStart(4, '0')}`, name: `Company ${i}`, sector: null, industry: null }))
  const props = (over: Partial<Parameters<typeof SymbolList>[0]> = {}) => {
    const base = { companies, stars: new Set<string>(), onSelect: vi.fn(), onToggleStar: vi.fn(), onVisible: vi.fn<(symbols: string[]) => void>() }
    return { ...base, ...over } as typeof base   // the mocks stay typed as mocks so their calls can be inspected
  }

  it('renders a handful of rows out of two thousand, not all of them', () => {
    const p = props()
    renderApp(<SymbolList {...p} />)
    const rendered = document.querySelectorAll('.srow').length
    expect(rendered).toBeGreaterThan(0)
    expect(rendered).toBeLessThan(40)
  })

  it('tells the caller which rows are visible, so only those are streamed', () => {
    const p = props()
    renderApp(<SymbolList {...p} />)
    const visible = p.onVisible.mock.calls.at(-1)?.[0] as string[]
    expect(visible[0]).toBe('SYM0000')
    expect(visible.length).toBeLessThan(20)
    expect(visible).not.toContain('SYM1999')
  })

  it('follows the scroll: new rows render and the visible set moves', () => {
    const p = props()
    renderApp(<SymbolList {...p} />)
    const scroller = document.querySelector('.slist') as HTMLElement
    scroller.scrollTop = 500 * ROW_HEIGHT
    fireEvent.scroll(scroller)
    expect(screen.getByText('SYM0500')).toBeInTheDocument()
    expect(screen.queryByText('SYM0000')).not.toBeInTheDocument()
    const visible = p.onVisible.mock.calls.at(-1)?.[0] as string[]
    expect(visible[0]).toBe('SYM0500')
  })

  it('is an accessible list: each row knows its place in the full list, and the selected one is marked current', () => {
    const p = props({ selected: 'SYM0002' })
    renderApp(<SymbolList {...p} />)
    expect(screen.getByRole('list', { name: 'Symbols' })).toBeInTheDocument()
    const rows = screen.getAllByRole('listitem')
    expect(rows[0]).toHaveAttribute('aria-posinset', '1')
    expect(rows[0]).toHaveAttribute('aria-setsize', '2000')
    expect(rows[2]).toHaveAttribute('aria-current', 'true')
    expect(rows[1]).not.toHaveAttribute('aria-current')
  })

  it('numbers rows by their place in the whole list even when scrolled', () => {
    const p = props()
    renderApp(<SymbolList {...p} />)
    const scroller = document.querySelector('.slist') as HTMLElement
    scroller.scrollTop = 500 * ROW_HEIGHT
    fireEvent.scroll(scroller)
    expect(document.querySelector('[data-symbol="SYM0500"]')).toHaveAttribute('aria-posinset', '501')
  })

  it('selects a symbol and toggles a star independently', () => {
    const p = props({ stars: new Set(['SYM0001']) })
    renderApp(<SymbolList {...p} />)
    fireEvent.click(screen.getByText('SYM0002'))
    expect(p.onSelect).toHaveBeenCalledWith('SYM0002')
    expect(p.onToggleStar).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Star SYM0002' }))
    expect(p.onToggleStar).toHaveBeenCalledWith('SYM0002')
    expect(screen.getByRole('button', { name: 'Remove SYM0001 from starred' })).toHaveAttribute('aria-pressed', 'true')
  })

  it("shows live prices per row from the store", () => {
    const p = props()
    const { socket } = renderApp(<SymbolList {...p} />)
    act(() => socket.frame({ type: 'update', serverTime: 1, quotes: [quote('SYM0003', 250.5, { changePct: 1.25 })], candles: [] }))
    const row = document.querySelector('[data-symbol="SYM0003"]') as HTMLElement
    expect(row).toHaveTextContent('250.50')
    expect(row).toHaveTextContent('+1.25%')
    expect(document.querySelector('[data-symbol="SYM0004"]')).toHaveTextContent('–')
  })

  it('says so when nothing matches', () => {
    renderApp(<SymbolList {...props({ companies: [], emptyText: 'No symbols match that search.' })} />)
    expect(screen.getByText('No symbols match that search.')).toBeInTheDocument()
  })

  it('a NEW list starts from the top and re-reports its visible rows', () => {
    const p = props()
    const { rerender } = renderApp(<SymbolList {...p} />)
    const scroller = document.querySelector('.slist') as HTMLElement
    scroller.scrollTop = 800 * ROW_HEIGHT
    fireEvent.scroll(scroller)
    rerender(<SymbolList {...p} companies={companies.slice(100, 200)} />)
    const visible = p.onVisible.mock.calls.at(-1)?.[0] as string[]
    expect(visible[0]).toBe('SYM0100')
  })

  it('filterCompanies matches symbol or name, case-insensitively, and can restrict to starred', () => {
    const list = [
      { symbol: 'TCS', name: 'Tata Consultancy Services', sector: null, industry: null },
      { symbol: 'INFY', name: 'Infosys', sector: null, industry: null },
      { symbol: 'M&M', name: null, sector: null, industry: null },
    ]
    expect(filterCompanies(list, 'tata').map((c) => c.symbol)).toEqual(['TCS'])
    expect(filterCompanies(list, 'INF').map((c) => c.symbol)).toEqual(['INFY'])
    expect(filterCompanies(list, 'm&m').map((c) => c.symbol)).toEqual(['M&M'])       // a name-less company still matches by symbol
    expect(filterCompanies(list, '  ').length).toBe(3)
    expect(filterCompanies(list, '', new Set(['INFY'])).map((c) => c.symbol)).toEqual(['INFY'])
    expect(filterCompanies(list, 'tata', new Set(['INFY']))).toEqual([])
  })
})

// ================================================================== the chart

describe('CandleChart', () => {
  const c = (t: number, close = 100): Candle => candle(t, close)

  it('asks for the right subscription, sized to the timeframe', () => {
    const { socket } = renderApp(<CandleChart symbol="RELIANCE" timeframe="15m" />)
    expect(socket.subscribed).toEqual([{ symbol: 'RELIANCE', exchange: 'NC', timeframe: '15m', limit: 300 }])
    expect(chartLog.created).toBe(1)
  })

  it('draws the snapshot, frames the recent bars, and hides the spinner', () => {
    const { socket } = renderApp(<CandleChart symbol="RELIANCE" timeframe="5m" />)
    expect(screen.getByText('Loading chart…')).toBeInTheDocument()
    const bars = Array.from({ length: 200 }, (_, i) => c(1000 + i * 300, 100 + i))
    act(() => socket.frame(snapshot(bars)))
    expect(screen.queryByText('Loading chart…')).not.toBeInTheDocument()
    expect((chartLog.candleData.at(-1) as unknown[]).length).toBe(200)
    expect(chartLog.ranges.at(-1)).toEqual({ from: 80, to: 204 })                    // the last 120 bars, not all 200
  })

  it('ignores snapshots for other symbols or timeframes', () => {
    const { socket } = renderApp(<CandleChart symbol="RELIANCE" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(1)], 'TCS', '5m')))
    act(() => socket.frame(snapshot([c(1)], 'RELIANCE', '1m')))
    expect(screen.getByText('Loading chart…')).toBeInTheDocument()
    expect(chartLog.candleData.filter((d) => d.length > 0)).toHaveLength(0)
  })

  it('applies live updates: a new bar is appended, the forming bar is updated in place', () => {
    const { socket } = renderApp(<CandleChart symbol="RELIANCE" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(100), c(200)])))
    const before = chartLog.candleData.length
    act(() => socket.frame({ type: 'update', serverTime: 1, quotes: [], candles: [candleUpdate(300, 105)] }))       // newer
    act(() => socket.frame({ type: 'update', serverTime: 2, quotes: [], candles: [candleUpdate(300, 106)] }))       // same bar
    expect(chartLog.candleUpdates).toHaveLength(2)
    expect(chartLog.candleUpdates[1]).toMatchObject({ time: 300, close: 106 })
    expect(chartLog.volUpdates).toHaveLength(2)
    expect(chartLog.candleData.length).toBe(before)                                   // no wholesale redraw for these
  })

  it('an OLDER bar arriving in a conflated batch forces a full redraw instead of an illegal update()', () => {
    const { socket } = renderApp(<CandleChart symbol="RELIANCE" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(100), c(200), c(300)])))
    const before = chartLog.candleData.length
    act(() => socket.frame({ type: 'update', serverTime: 1, quotes: [], candles: [candleUpdate(300, 111), candleUpdate(200, 99)] }))
    expect(chartLog.candleData.length).toBe(before + 1)
    const redrawn = chartLog.candleData.at(-1) as Array<{ time: number; close: number }>
    expect(redrawn.map((b) => b.time)).toEqual([100, 200, 300])
    expect(redrawn.find((b) => b.time === 200)?.close).toBe(99)
  })

  it('ignores updates for other charts', () => {
    const { socket } = renderApp(<CandleChart symbol="RELIANCE" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(100)])))
    act(() => socket.frame({ type: 'update', serverTime: 1, quotes: [], candles: [candleUpdate(200, 5, 'TCS'), candleUpdate(200, 5, 'RELIANCE', '1m')] }))
    expect(chartLog.candleUpdates).toHaveLength(0)
  })

  it('a snapshot replayed after a reconnect redraws WITHOUT resetting where the user has scrolled', () => {
    const { socket } = renderApp(<CandleChart symbol="RELIANCE" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(100), c(200)])))
    const ranges = chartLog.ranges.length
    act(() => socket.frame(snapshot([c(100), c(200), c(300)])))
    expect(chartLog.candleData.at(-1)).toHaveLength(3)
    expect(chartLog.ranges).toHaveLength(ranges)
  })

  it('switching timeframe unsubscribes the old chart, subscribes the new one and clears the old bars', () => {
    const { socket, rerender } = renderApp(<CandleChart symbol="RELIANCE" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(100)])))
    rerender(<CandleChart symbol="RELIANCE" timeframe="1h" />)
    expect(socket.unsubscribed).toContainEqual({ symbol: 'RELIANCE', exchange: 'NC', timeframe: '5m' })
    expect(socket.subscribed.at(-1)).toMatchObject({ timeframe: '1h', limit: 250 })
    expect(screen.getByText('Loading chart…')).toBeInTheDocument()
    expect(chartLog.created).toBe(1)                                                  // same chart instance, new data
  })

  it('unsubscribes and destroys the chart when it goes away', () => {
    const { socket, unmount } = renderApp(<CandleChart symbol="TCS" timeframe="1m" />)
    unmount()
    expect(socket.unsubscribed).toContainEqual({ symbol: 'TCS', exchange: 'NC', timeframe: '1m' })
    expect(chartLog.removed).toBe(1)
  })

  it('explains an empty result using the note from the backend', () => {
    const { socket } = renderApp(<CandleChart symbol="NEWLISTING" timeframe="5m" />)
    act(() => socket.frame(snapshot([], 'NEWLISTING', '5m', 'No stored history for NEWLISTING.')))
    expect(screen.getByText('No stored history for NEWLISTING.')).toBeInTheDocument()
  })

  it('shows the reason when a subscription is refused', async () => {
    const socket = new FakeSocket()
    socket.subscribeError = Object.assign(new Error('Unknown symbol NOPE on NC.'), { code: undefined })
    renderApp(<CandleChart symbol="NOPE" timeframe="5m" />, { socket })
    expect(await screen.findByRole('alert')).toHaveTextContent('Unknown symbol NOPE on NC.')
  })

  it('does not treat a cancelled subscription as an error', async () => {
    const socket = new FakeSocket()
    socket.subscribeError = Object.assign(new Error('Cancelled.'), { code: 'cancelled' })
    renderApp(<CandleChart symbol="TCS" timeframe="5m" />, { socket })
    await waitFor(() => expect(socket.subscribed).toHaveLength(1))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('warns when the live connection drops, and clears the warning when it returns', () => {
    const { socket } = renderApp(<CandleChart symbol="TCS" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(100)], 'TCS')))
    expect(screen.queryByText(/Reconnecting|disconnected/i)).not.toBeInTheDocument()
    act(() => socket.setState('reconnecting'))
    expect(screen.getByText('Reconnecting to the live feed…')).toBeInTheDocument()
    act(() => socket.setState('open'))
    expect(screen.queryByText('Reconnecting to the live feed…')).not.toBeInTheDocument()
  })

  it('shows the hovered bar in the legend and falls back to the latest when the pointer leaves', () => {
    const { socket } = renderApp(<CandleChart symbol="TCS" timeframe="5m" />)
    act(() => socket.frame(snapshot([c(100, 50), c(200, 60)], 'TCS')))
    expect(screen.getByTestId('legend')).toHaveTextContent('60.00')
    act(() => chartLog.crosshair?.({ time: 100 }))
    expect(screen.getByTestId('legend')).toHaveTextContent('50.00')
    act(() => chartLog.crosshair?.({}))
    expect(screen.getByTestId('legend')).toHaveTextContent('60.00')
  })
})
