import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { errorResponse, mockApi } from '../test/helpers'
import { PredictionPanel } from './PredictionPanel'

afterEach(() => {
  vi.unstubAllGlobals()
  localStorage.clear()
})

const PREDICTION = {
  symbol: 'RELIANCE', timeframe: '15m', window_end: '2026-09-21T15:15:00', bars_used: 60,
  bars_available: 400, last_close: 2950.5, pattern: 'none', pattern_reason: '',
  horizon_bars: 3, direction: 'UP', confidence: 0.62,
  probabilities: { DOWN: 0.18, NO_TRADE: 0.2, UP: 0.62 }, confidence_calibrated: false,
  experiment: 'test_experiment', generated_at: '2026-09-21T15:16:00',
}

const panel = () => render(<PredictionPanel symbol="RELIANCE" timeframe="15m" />)
// "UP"/"DOWN" name both the headline direction AND a probability-bar label; the headline is the
// one with this class.
const direction = () => screen.findByText('UP', { selector: '.prediction-direction' })

describe('PredictionPanel', () => {
  it('asks for the selected symbol and timeframe', async () => {
    const api = mockApi({ 'GET /api/prediction': PREDICTION })
    panel()
    await direction()
    expect(api.fetchMock.mock.calls.some(([url]) => String(url) === '/api/prediction?symbol=RELIANCE&timeframe=15m&period=short')).toBe(true)
  })

  it('offers Intraday, Short Term and Long Term, with Short Term chosen by default', async () => {
    mockApi({ 'GET /api/prediction': PREDICTION })
    panel()
    await direction()
    const group = screen.getByRole('group', { name: 'Prediction period' })
    const buttons = [...group.querySelectorAll('button')]
    expect(buttons.map((b) => b.textContent)).toEqual(['Intraday', 'Short Term', 'Long Term'])
    expect(screen.getByRole('button', { name: 'Short Term' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Intraday' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('asks for the chosen period and remembers it', async () => {
    const api = mockApi({ 'GET /api/prediction': PREDICTION })
    panel()
    await direction()
    fireEvent.click(screen.getByRole('button', { name: 'Long Term' }))
    expect(screen.getByRole('button', { name: 'Long Term' })).toHaveAttribute('aria-pressed', 'true')
    await direction()
    expect(api.fetchMock.mock.calls.some(([url]) => String(url).endsWith('&period=long'))).toBe(true)
    expect(localStorage.getItem('stockpulse.predictionPeriod')).toBe('long')
  })

  it('starts from the remembered period', async () => {
    localStorage.setItem('stockpulse.predictionPeriod', 'intraday')
    const api = mockApi({ 'GET /api/prediction': PREDICTION })
    panel()
    await direction()
    expect(screen.getByRole('button', { name: 'Intraday' })).toHaveAttribute('aria-pressed', 'true')
    expect(api.fetchMock.mock.calls.some(([url]) => String(url).endsWith('&period=intraday_15m'))).toBe(true)
  })

  it('under Intraday offers 5, 15 and 45 minutes, asks for the chosen one and remembers it', async () => {
    const api = mockApi({ 'GET /api/prediction': PREDICTION })
    panel()
    await direction()
    expect(screen.queryByRole('group', { name: 'Intraday horizon' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Intraday' }))
    const group = screen.getByRole('group', { name: 'Intraday horizon' })
    expect([...group.querySelectorAll('button')].map((b) => b.textContent)).toEqual(['5 min', '15 min', '45 min'])
    expect(screen.getByRole('button', { name: '15 min' })).toHaveAttribute('aria-pressed', 'true')
    fireEvent.click(screen.getByRole('button', { name: '5 min' }))
    await direction()
    expect(api.fetchMock.mock.calls.some(([url]) => String(url).endsWith('&period=intraday_5m'))).toBe(true)
    expect(localStorage.getItem('stockpulse.intradayHorizon')).toBe('5m')
  })

  it('shows the direction, confidence, and every probability the model returned', async () => {
    mockApi({ 'GET /api/prediction': PREDICTION })
    const { container } = panel()
    expect(await direction()).toHaveClass('up')
    expect(screen.getByText('62.0% confidence')).toBeInTheDocument()
    expect(screen.getByText('62%')).toBeInTheDocument()  // the UP probability bar
    expect(screen.getByText('20%')).toBeInTheDocument()  // NO_TRADE
    expect(screen.getByText('18%')).toBeInTheDocument()  // DOWN
    expect(screen.getByText(/Not calibrated/)).toBeInTheDocument()
    // the bar widths must actually track the probabilities, not just their printed labels
    const fills = [...container.querySelectorAll<HTMLElement>('.prob-fill')]
    expect(fills.map((el) => el.style.width)).toEqual(['18%', '20%', '62%'])
  })

  it('does not show the calibration warning once a model reports it is calibrated', async () => {
    mockApi({ 'GET /api/prediction': { ...PREDICTION, confidence_calibrated: true } })
    panel()
    await direction()
    expect(screen.queryByText(/Not calibrated/)).not.toBeInTheDocument()
  })

  it('treats "no service running" as a calm, expected state, not an error', async () => {
    mockApi({ 'GET /api/prediction': errorResponse(503, 'Prediction service unreachable at http://x.', 'prediction_service_unreachable') })
    panel()
    const notice = await screen.findByText(/No prediction service is running yet/)
    expect(notice.closest('.notice')).toHaveClass('info')
  })

  it('shows the model\'s own reason for insufficient data as a warning, not an error', async () => {
    mockApi({ 'GET /api/prediction': errorResponse(422, 'RELIANCE 15m: need 60 bars, have 12', 'insufficient_data') })
    panel()
    const notice = await screen.findByText('RELIANCE 15m: need 60 bars, have 12')
    expect(notice.closest('.notice')).toHaveClass('warn')
  })

  it('shows a missing-model reason as a warning too', async () => {
    mockApi({ 'GET /api/prediction': errorResponse(404, 'no trained model for 45m', 'model_missing') })
    panel()
    const notice = await screen.findByText('no trained model for 45m')
    expect(notice.closest('.notice')).toHaveClass('warn')
  })

  it('shows an unexpected failure as an error', async () => {
    mockApi({ 'GET /api/prediction': errorResponse(500, 'Internal Server Error') })
    panel()
    const notice = await screen.findByText('Internal Server Error')
    expect(notice.closest('.notice')).toHaveClass('error')
  })

  it('re-fetches with the new symbol and timeframe when they change, not the old one', async () => {
    let calls = 0
    const api = mockApi({
      'GET /api/prediction': () => {
        calls += 1
        return calls === 1 ? PREDICTION : { ...PREDICTION, symbol: 'TCS', direction: 'DOWN' }
      },
    })
    const { rerender } = render(<PredictionPanel symbol="RELIANCE" timeframe="15m" />)
    await direction()
    rerender(<PredictionPanel symbol="TCS" timeframe="15m" />)
    expect(await screen.findByText('DOWN', { selector: '.prediction-direction' })).toHaveClass('down')
    expect(api.fetchMock.mock.calls.some(([url]) => String(url).includes('symbol=TCS'))).toBe(true)
  })

  it('ignores a stale response that arrives after a newer symbol was already requested', async () => {
    // A real network race: RELIANCE is asked for first but answers LAST, after TCS's (later) request
    // has already come back. The stale RELIANCE reply must never overwrite the TCS screen.
    const waiters: Record<string, (value: Response) => void> = {}
    vi.stubGlobal(
      'fetch',
      vi.fn((input: string) => {
        const symbol = new URL(String(input), 'http://x').searchParams.get('symbol') as string
        return new Promise<Response>((resolve) => {
          waiters[symbol] = resolve
        })
      }),
    )
    const respond = (symbol: string, body: unknown) =>
      waiters[symbol]?.(new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }))

    const { rerender } = render(<PredictionPanel symbol="RELIANCE" timeframe="15m" />)
    rerender(<PredictionPanel symbol="TCS" timeframe="15m" />)
    respond('TCS', { ...PREDICTION, symbol: 'TCS', direction: 'DOWN' })
    expect(await screen.findByText('DOWN', { selector: '.prediction-direction' })).toBeInTheDocument()
    respond('RELIANCE', { ...PREDICTION, direction: 'UP' })
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(screen.getByText('DOWN', { selector: '.prediction-direction' })).toBeInTheDocument()
    expect(screen.queryByText('UP', { selector: '.prediction-direction' })).not.toBeInTheDocument()
  })

  it('drops a request cancelled by a symbol change silently, without showing it as a failure', async () => {
    let ticks = 0
    vi.stubGlobal(
      'fetch',
      vi.fn((_input: string, init?: RequestInit) => {
        ticks += 1
        const first = ticks === 1
        return new Promise<Response>((resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
          if (!first) resolve(new Response(JSON.stringify({ ...PREDICTION, symbol: 'TCS', direction: 'DOWN' }),
            { status: 200, headers: { 'Content-Type': 'application/json' } }))
        })
      }),
    )
    const { rerender } = render(<PredictionPanel symbol="RELIANCE" timeframe="15m" />)
    rerender(<PredictionPanel symbol="TCS" timeframe="15m" />)   // aborts the first, in-flight request
    expect(await screen.findByText('DOWN', { selector: '.prediction-direction' })).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('changing symbol actually cancels the old request, not just its own result', async () => {
    mockApi({ 'GET /api/prediction': PREDICTION })
    const abortSpy = vi.spyOn(AbortController.prototype, 'abort')
    const { rerender } = render(<PredictionPanel symbol="RELIANCE" timeframe="15m" />)
    await direction()
    rerender(<PredictionPanel symbol="TCS" timeframe="15m" />)
    expect(abortSpy).toHaveBeenCalled()
  })

  it("a superseded request's late rejection never surfaces as the new symbol's failure", async () => {
    // RELIANCE's request is cancelled by the switch to TCS, and TCS's own request never answers in
    // this test -- so if the old rejection leaked through, it would be the ONLY thing on screen.
    vi.stubGlobal(
      'fetch',
      vi.fn((input: string, init?: RequestInit) => {
        const symbol = new URL(String(input), 'http://x').searchParams.get('symbol')
        return new Promise<Response>((_resolve, reject) => {
          if (symbol === 'RELIANCE') init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
        })
      }),
    )
    const { rerender } = render(<PredictionPanel symbol="RELIANCE" timeframe="15m" />)
    rerender(<PredictionPanel symbol="TCS" timeframe="15m" />)
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })
})

const DECISION = {
  ...PREDICTION, symbol: 'ABDL', direction: 'UP', confidence: 0.6405, probabilities: { UP: 0.6405, DOWN: 0.3595 },
  experiment: 'Decision layer · Short Term (XGBoost + GA + fuzzy sizing)', period: 'short',
  decision: {
    about: 'next 10 sessions (1-2 weeks)', decided_at: '2026-10-15', rank_pct: 0.998, universe: 518, buy_threshold: 0.55,
    risk_reward: 2.67, news_risk: 0.01, stop_price: 677.4, target_price: 832.0, stop_pct: 0.0837, target_pct: 0.1255,
    shares: 109, amount: 81202, fund: 1000000, gate: 'gate FAIL on its significance test only',
  },
}

describe('PredictionPanel with the decision layer', () => {
  it('shows the rank, the fuzzy-sized position, stop, target and news risk', async () => {
    mockApi({ 'GET /api/prediction': DECISION })
    render(<PredictionPanel symbol="ABDL" timeframe="5m" />)
    await screen.findByText('UP', { selector: '.prediction-direction' })
    expect(screen.getByText(/Likely to beat the market/)).toBeInTheDocument()
    expect(screen.getByText('Better than 100% of 518 stocks')).toBeInTheDocument()
    expect(screen.getByText(/^109 shares/)).toBeInTheDocument()
    expect(screen.getByText(/677\.40/)).toBeInTheDocument()
    expect(screen.getByText(/832\.00/)).toBeInTheDocument()
    expect(screen.getByText('2.67')).toBeInTheDocument()
    expect(screen.getByText('Normal (1%)')).toBeInTheDocument()
    expect(screen.getByText(/not as investment advice/)).toBeInTheDocument()
    expect(screen.queryByText('Bars used')).not.toBeInTheDocument()
  })

  it('says plainly when the stock is not a buy, and when there was no news', async () => {
    mockApi({ 'GET /api/prediction': { ...DECISION, direction: 'NEUTRAL', decision: { ...DECISION.decision, shares: 0, amount: 0, news_risk: null } } })
    render(<PredictionPanel symbol="ABDL" timeframe="5m" />)
    await screen.findByText('NEUTRAL', { selector: '.prediction-direction' })
    expect(screen.getByText(/No clear edge/)).toBeInTheDocument()
    expect(screen.getByText('None (confidence below 55%)')).toBeInTheDocument()
    expect(screen.getByText('No recent news')).toBeInTheDocument()
  })

  it('suggests an intraday short sell with the stop above and the target below', async () => {
    mockApi({ 'GET /api/prediction': { ...DECISION, direction: 'DOWN', confidence: 0.7, probabilities: { UP: 0.3, DOWN: 0.7 },
      period: 'intraday_5m', decision: { ...DECISION.decision, side: 'short', short_allowed: true, shares: 67,
        amount: 49530, stop_price: 742.2, target_price: 734.8, stop_pct: 0.004, target_pct: 0.006 } } })
    render(<PredictionPanel symbol="ABDL" timeframe="5m" />)
    await screen.findByText('DOWN', { selector: '.prediction-direction' })
    expect(screen.getByText('Suggested short sell')).toBeInTheDocument()
    expect(screen.getByText(/^67 shares .*bought back the same day$/)).toBeInTheDocument()
    expect(screen.getByText('742.20 (+0.4%)')).toBeInTheDocument()
    expect(screen.getByText('734.80 (−0.6%)')).toBeInTheDocument()
    expect(screen.queryByText('Suggested buy')).not.toBeInTheDocument()
  })

  it('says an intraday no-trade needs confidence either way', async () => {
    mockApi({ 'GET /api/prediction': { ...DECISION, direction: 'NEUTRAL',
      decision: { ...DECISION.decision, side: 'none', short_allowed: true, shares: 0, amount: 0 } } })
    render(<PredictionPanel symbol="ABDL" timeframe="5m" />)
    await screen.findByText('NEUTRAL', { selector: '.prediction-direction' })
    expect(screen.getByText('None (needs 55% confidence up to buy, or down to short sell)')).toBeInTheDocument()
  })
})

describe('the Predict button', () => {
  it('asks again right away, for the current stock and period, and says when', async () => {
    const api = mockApi({ 'GET /api/prediction': PREDICTION })
    panel()
    await direction()
    const before = api.fetchMock.mock.calls.length
    expect(screen.getByText(/last predicted/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Predict' }))
    await screen.findByRole('button', { name: 'Predict' })
    expect(api.fetchMock.mock.calls.length).toBe(before + 1)
    const last = String(api.fetchMock.mock.calls.at(-1)?.[0])
    expect(last).toBe('/api/prediction?symbol=RELIANCE&timeframe=15m&period=short')
  })

  it('shows that it is working and cannot be pressed twice while waiting', async () => {
    let release: ((value: Response) => void) | null = null
    let first = true
    vi.stubGlobal('fetch', vi.fn(() => {
      if (first) {
        first = false
        return Promise.resolve(new Response(JSON.stringify(PREDICTION), { status: 200, headers: { 'Content-Type': 'application/json' } }))
      }
      return new Promise<Response>((resolve) => { release = resolve })
    }))
    panel()
    await direction()
    fireEvent.click(screen.getByRole('button', { name: 'Predict' }))
    const waiting = screen.getByRole('button', { name: 'Predicting…' })
    expect(waiting).toBeDisabled()
    release!(new Response(JSON.stringify(PREDICTION), { status: 200, headers: { 'Content-Type': 'application/json' } }))
    expect(await screen.findByRole('button', { name: 'Predict' })).toBeEnabled()
    expect(screen.getByText('UP', { selector: '.prediction-direction' })).toBeInTheDocument()
  })
})
