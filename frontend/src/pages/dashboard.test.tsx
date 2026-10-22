import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { SESSION, errorResponse, mockApi, renderApp } from '../test/helpers'
import { Dashboard } from './Dashboard'

const navigate = vi.hoisted(() => vi.fn())
vi.mock('react-router-dom', async (importOriginal) => ({
  ...(await importOriginal<typeof import('react-router-dom')>()),
  useNavigate: () => navigate,
}))

// Charts need a canvas jsdom does not have.
vi.mock('lightweight-charts', () => {
  const series = () => ({ setData: () => undefined, update: () => undefined, priceScale: () => ({ applyOptions: () => undefined }) })
  return {
    ColorType: { Solid: 'solid' }, CrosshairMode: { Normal: 0 }, CandlestickSeries: 'c', HistogramSeries: 'h',
    createChart: () => ({
      addSeries: series, subscribeCrosshairMove: () => undefined,
      timeScale: () => ({ setVisibleLogicalRange: () => undefined }), remove: () => undefined,
    }),
  }
})

afterEach(() => vi.unstubAllGlobals())

const COMPANIES = { count: 1, companies: [{ symbol: 'RELIANCE', name: 'Reliance Industries', sector: null, industry: null }] }
const NO_PREDICTION = { 'GET /api/prediction': errorResponse(503, 'not reachable', 'prediction_service_unreachable') }

const page = () => renderApp(<Dashboard />, { route: '/', broker: true })

describe('Dashboard: connect banner', () => {
  it('shows the banner and offers to connect when no broker session is held', async () => {
    mockApi({
      ...NO_PREDICTION,
      'GET /api/companies': COMPANIES,
      'GET /api/sharekhan/session': { ...SESSION, present: false, detail: 'No broker session.' },
      'POST /api/sharekhan/restore': { session: { ...SESSION, present: false, detail: 'No broker session.' } },
    })
    page()
    expect(await screen.findByRole('heading', { name: 'Connect your trading account' })).toBeInTheDocument()
    // the rest of the dashboard is still there -- the banner never blocks market data
    expect(await screen.findByTestId('quote-head')).toBeInTheDocument()
  })

  it('hides the banner once the broker is connected', async () => {
    mockApi({ ...NO_PREDICTION, 'GET /api/companies': COMPANIES, 'GET /api/sharekhan/session': SESSION })
    page()
    await screen.findByTestId('quote-head')
    expect(screen.queryByRole('heading', { name: 'Connect your trading account' })).not.toBeInTheDocument()
  })

  it('never flashes the banner before the broker status is known', async () => {
    mockApi({ ...NO_PREDICTION, 'GET /api/companies': COMPANIES, 'GET /api/sharekhan/session': SESSION })
    page()
    expect(screen.queryByRole('heading', { name: 'Connect your trading account' })).not.toBeInTheDocument()
    await screen.findByTestId('quote-head')
    expect(screen.queryByRole('heading', { name: 'Connect your trading account' })).not.toBeInTheDocument()
  })

  it('offers ONE connect button when disconnected: the banner, not a second one in the rail', async () => {
    mockApi({
      ...NO_PREDICTION,
      'GET /api/companies': COMPANIES,
      'GET /api/sharekhan/session': { ...SESSION, present: false },
      'POST /api/sharekhan/restore': { session: { ...SESSION, present: false } },
    })
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Connect trading account' }))
    expect(navigate).toHaveBeenCalledWith('/broker')
    expect(screen.queryByRole('button', { name: /Connect broker|Manage connection/ })).not.toBeInTheDocument()
    expect(screen.getByText('Broker session')).toBeInTheDocument()       // the rail still says what is wrong
  })

  it('offers to manage the connection from the rail once connected', async () => {
    mockApi({ ...NO_PREDICTION, 'GET /api/companies': COMPANIES, 'GET /api/sharekhan/session': SESSION })
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Manage connection' }))
    expect(navigate).toHaveBeenCalledWith('/broker')
  })
})

describe('Dashboard: watchlist', () => {
  const THREE = {
    count: 3,
    companies: ['RELIANCE', 'M&M', '3IINFOLTD'].map((symbol) => ({ symbol, name: null, sector: null, industry: null })),
  }

  it('lists only the stocks the models make predictions for', async () => {
    const { resetCompanyCache } = await import('../lib/hooks')
    resetCompanyCache()
    mockApi({
      ...NO_PREDICTION, 'GET /api/companies': THREE, 'GET /api/sharekhan/session': SESSION,
      'GET /api/prediction/symbols': { symbols: ['M&M', 'RELIANCE'] },
    })
    page()
    expect(await screen.findByText('2 of 2 symbols with predictions')).toBeInTheDocument()
    expect(screen.queryByText('3IINFOLTD')).not.toBeInTheDocument()
  })

  it('falls back to every symbol when the prediction service cannot say', async () => {
    const { resetCompanyCache } = await import('../lib/hooks')
    resetCompanyCache()
    mockApi({
      ...NO_PREDICTION, 'GET /api/companies': THREE, 'GET /api/sharekhan/session': SESSION,
      'GET /api/prediction/symbols': { symbols: null },
    })
    page()
    expect(await screen.findByText('3 of 3 symbols')).toBeInTheDocument()
  })
})
