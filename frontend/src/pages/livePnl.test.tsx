import { act, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { FakeSocket, errorResponse, mockApi, quote, renderApp } from '../test/helpers'
import type { PaperAccount, PnlResponse } from '../lib/types'
import { LivePnlPage, liveMark, rupees } from './LivePnlPage'

afterEach(() => {
  vi.unstubAllGlobals()
})

function account(over: Partial<PaperAccount> = {}): PaperAccount {
  return {
    label: 'Without costs', cost_round_trip: 0, start_value: 100000, value: 100350, today_pnl: 350, today_return: 0.0035,
    total_pnl: 350, total_return: 0.0035, cash: 90350, invested: 10000, realised_pnl: 400, unrealised_pnl: -50,
    costs_paid: 0, trades: 2, winning_trades: 1, win_rate: 0.5, max_drawdown: -0.001, exits: { time: 1, target: 1 },
    equity: [{ time: '10:05', value: 100000 }, { time: '10:10', value: 100200 }, { time: '10:15', value: 100350 }],
    open_positions: [{ symbol: 'INFY', side: 'long', shares: 6, entry_time: '10:15', entry_price: 1500, last_price: 1491.67,
      stop_price: 1480, target_price: 1530, invested: 9000, pnl: -50 }],
    closed_trades: [
      { symbol: 'TCS', side: 'long', shares: 3, entry_time: '10:10', exit_time: '10:15', entry_price: 3000, exit_price: 3200,
        exit_reason: 'target', pnl: 600 },
      { symbol: 'SBIN', side: 'short', shares: 20, entry_time: '10:05', exit_time: '10:10', entry_price: 800, exit_price: 810,
        exit_reason: 'time', pnl: -200 },
    ],
    ...over,
  }
}

const PNL: PnlResponse = {
  horizon: '5m', fund: 100000, day: '2026-10-23', today: true, updated: '2026-10-23T10:21:40', last_bar: '10:15',
  session_closed: false, decisions_traded: 9, first_decision: '10:05', started: '2026-10-23',
  accounts: {
    no_cost: account(),
  },
  days: [{ day: '2026-10-23', no_cost: { start_value: 100000, value: 100350, today_pnl: 350, trades: 2, win_rate: 0.5 } }],
}

describe('LivePnlPage', () => {
  it('shows the paper account, with no after-cost account', async () => {
    mockApi({ 'GET /api/prediction/pnl': PNL })
    renderApp(<LivePnlPage />)
    const summary = await screen.findByRole('region', { name: 'Paper account' })
    expect(summary).toHaveTextContent('₹1,00,350.00')
    expect(summary).toHaveTextContent('Today+₹350.00+0.35%')
    expect(summary).toHaveTextContent('Winning trades today1 of 250.0% won')
    expect(screen.queryByText(/After 0.10% costs/)).not.toBeInTheDocument()
    expect(screen.getByText(/Live · trades to the 10:15 bar/)).toBeInTheDocument()
  })

  it('lists open positions and closed trades, newest first, with plain exit reasons', async () => {
    mockApi({ 'GET /api/prediction/pnl': PNL })
    renderApp(<LivePnlPage />)
    const open = await screen.findByRole('region', { name: 'Open positions' })
    expect(within(open).getByText('INFY').closest('tr')).toHaveTextContent('−₹50.00')
    const rows = within(screen.getByRole('region', { name: 'Closed trades' })).getAllByRole('row').slice(1)
    expect(rows.map((r) => (r as HTMLTableRowElement).cells[0]?.textContent)).toEqual(['TCS', 'SBIN'])
    expect(rows[0]).toHaveTextContent('Target')
    expect(rows[0]).toHaveTextContent('Buy')
    expect(rows[1]).toHaveTextContent('After 5 min')
    expect(rows[1]).toHaveTextContent('Short sell')
  })

  it('draws the account value through the day', async () => {
    mockApi({ 'GET /api/prediction/pnl': PNL })
    renderApp(<LivePnlPage />)
    const chart = await screen.findByRole('img', { name: 'Account value from 10:05 to 10:15: ₹1,00,350.00' })
    expect(chart.querySelectorAll('polyline')).toHaveLength(1)
  })

  it('says there is nothing closed yet, rather than an empty table', async () => {
    mockApi({ 'GET /api/prediction/pnl': { ...PNL, accounts: { no_cost: account({ closed_trades: [], trades: 0, winning_trades: 0, win_rate: null }) } } })
    renderApp(<LivePnlPage />)
    expect(await screen.findByText('No trade has closed yet today.')).toBeInTheDocument()
  })

  it('says when the numbers are from an earlier day', async () => {
    mockApi({ 'GET /api/prediction/pnl': { ...PNL, today: false, session_closed: true } })
    renderApp(<LivePnlPage />)
    expect(await screen.findByText(/the last day traded/)).toBeInTheDocument()
    expect(screen.queryByText(/Live ·/)).not.toBeInTheDocument()
  })

  it('passes on the service\'s own reason when nothing has been traded yet', async () => {
    mockApi({ 'GET /api/prediction/pnl': errorResponse(404, 'No live paper trading yet.', 'no_data') })
    renderApp(<LivePnlPage />)
    expect(await screen.findByText('No live paper trading yet.')).toBeInTheDocument()
  })

  it('formats rupees with the sign first', () => {
    expect(rupees(1234.5)).toBe('₹1,234.50')
    expect(rupees(-80, true)).toBe('−₹80.00')
    expect(rupees(80, true)).toBe('+₹80.00')
    expect(rupees(0, true)).toBe('₹0.00')
    expect(rupees(null)).toBe('–')
  })

  it('moves the account and the open position with every live tick', async () => {
    mockApi({ 'GET /api/prediction/pnl': PNL })
    const socket = new FakeSocket()
    renderApp(<LivePnlPage />, { socket })
    const summary = await screen.findByRole('region', { name: 'Paper account' })
    await waitFor(() => expect(socket.watches.at(-1)?.symbols).toEqual(['INFY']))
    // INFY: 6 shares, last bar closed at 1,491.67; a live 1,510 adds 6 x 18.33 = 109.98
    act(() => socket.frame({ type: 'update', serverTime: 1, candles: [], quotes: [quote('INFY', 1510)] }))
    expect(summary).toHaveTextContent('₹1,00,459.98')
    expect(summary).toHaveTextContent('Account value · live prices')
    const row = within(screen.getByRole('region', { name: 'Open positions' })).getByText('INFY').closest('tr') as HTMLElement
    expect(row).toHaveTextContent('1,510.00')
    expect(row).toHaveTextContent('+₹59.98')
    expect(screen.getByText(/Live prices · trades to the 10:15 bar/)).toBeInTheDocument()
    act(() => socket.frame({ type: 'update', serverTime: 2, candles: [], quotes: [quote('INFY', 1479)] }))
    expect(within(row).getByText('At stop-loss')).toBeInTheDocument()
  })

  it('streams nothing once the market has closed', async () => {
    mockApi({ 'GET /api/prediction/pnl': { ...PNL, session_closed: true } })
    const socket = new FakeSocket()
    renderApp(<LivePnlPage />, { socket })
    await screen.findByText(/Market closed · final/)
    act(() => socket.frame({ type: 'update', serverTime: 1, candles: [], quotes: [quote('INFY', 1600)] }))
    expect(screen.getByRole('region', { name: 'Paper account' })).toHaveTextContent('₹1,00,350.00')
    expect(socket.watches.filter((w) => w.symbols.length > 0)).toEqual([])
  })

  it('moves an open short sale the other way, and flags its stop above the price', () => {
    const a = account({ open_positions: [{ symbol: 'SBIN', side: 'short', shares: 20, entry_time: '10:15', entry_price: 800,
      last_price: 800, stop_price: 803.2, target_price: 795.2, invested: 16000, pnl: 0 }], unrealised_pnl: 0 })
    const down = liveMark(a, new Map([['SBIN', { ltp: 796, bseLtp: null, previousClose: null }]]))
    expect(down.value).toBeCloseTo(a.value + 80)
    expect(down.open_live[0]?.pnl).toBeCloseTo(80)
    expect(down.open_live[0]?.touched).toBeNull()
    expect(liveMark(a, new Map([['SBIN', { ltp: 795, bseLtp: null, previousClose: null }]])).open_live[0]?.touched).toBe('target')
    const up = liveMark(a, new Map([['SBIN', { ltp: 804, bseLtp: null, previousClose: null }]]))
    expect(up.open_live[0]?.pnl).toBeCloseTo(-80)
    expect(up.open_live[0]?.touched).toBe('stop')
  })

  it('re-values only positions that have a live price', () => {
    const a = account()
    const marked = liveMark(a, new Map())
    expect(marked.value).toBe(a.value)
    expect(marked.streaming).toBe(false)
    expect(marked.open_live[0]?.live_price).toBeNull()
    const live = liveMark(a, new Map([['INFY', { ltp: 1501.67, bseLtp: null, previousClose: null }]]))
    expect(live.value).toBeCloseTo(a.value + 60)
    expect(live.today_pnl).toBeCloseTo(410)
    expect(live.total_return).toBeCloseTo(0.0041)
    expect(live.unrealised_pnl).toBeCloseTo(10)
  })
})
