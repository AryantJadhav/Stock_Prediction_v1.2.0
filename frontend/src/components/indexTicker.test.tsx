import { render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { mockApi } from '../test/helpers'
import { IndexTicker } from './IndexTicker'

afterEach(() => vi.unstubAllGlobals())

describe('IndexTicker', () => {
  it('asks for the real index symbols on the right exchanges', async () => {
    const api = mockApi({ 'POST /api/live/watch': { prices: {}, watching: 0, feed: {} } })
    render(<IndexTicker />)
    await screen.findByText('Nifty 50')
    const call = api.calls.find((c) => c.key === 'POST /api/live/watch')
    expect(call?.body).toEqual({ symbols: ['NIFTY', 'NIFTYBANK', 'SENSEX'], exchanges: ['NC', 'BC'] })
  })

  it('computes the percent against previousClose, not against ltp (they diverge enough here to tell apart)', async () => {
    mockApi({ 'POST /api/live/watch': { prices: { NIFTY: { NC: { ltp: 110, previousClose: 100 } } } } })
    render(<IndexTicker />)
    // (110-100)/100 = 10.00%; the wrong base, (110-100)/110, would read 9.09%.
    expect(await screen.findByText('+10.00%')).toBeInTheDocument()
  })

  it('computes change and percent from ltp vs previousClose, and colours up/down', async () => {
    mockApi({
      'POST /api/live/watch': {
        prices: {
          NIFTY: { NC: { ltp: 23458.2, previousClose: 23414.3 } },
          NIFTYBANK: { NC: { ltp: 56605.3, previousClose: 56740.65 } },
          SENSEX: { BC: { ltp: 74969.76, previousClose: 74859.0 } },
        },
      },
    })
    render(<IndexTicker />)
    expect(await screen.findByText('▲ 23,458.20')).toHaveClass('up')
    expect(screen.getByText('+43.90')).toBeInTheDocument()
    expect(screen.getByText('+0.19%')).toHaveClass('up')

    expect(screen.getByText('▼ 56,605.30')).toHaveClass('down')
    expect(screen.getByText('−135.35')).toBeInTheDocument()

    expect(screen.getByText('▲ 74,969.76')).toHaveClass('up')
  })

  it('shows a dash rather than a wrong number when a tile has no data yet', async () => {
    mockApi({ 'POST /api/live/watch': { prices: { NIFTY: { NC: { ltp: 23458.2 } } } } })
    render(<IndexTicker />)
    await screen.findByText('Nifty 50')
    // NIFTY has an ltp but no previousClose: no percent can be computed, and it must not read 0%.
    const niftyValue = screen.getByText(/23,458\.20/)
    expect(niftyValue.className).toContain('flat')
    expect(screen.getAllByText('–').length).toBeGreaterThan(0)
    expect(screen.queryByText('0.00%')).not.toBeInTheDocument()
  })

  it('never breaks when the request fails', async () => {
    mockApi({ 'POST /api/live/watch': new Response('', { status: 500 }) })
    render(<IndexTicker />)
    expect(await screen.findByText('Nifty Bank')).toBeInTheDocument()
    expect(screen.getAllByText('–').length).toBeGreaterThan(0)
  })
})
