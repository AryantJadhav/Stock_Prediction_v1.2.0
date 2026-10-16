import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { JobProgress, SessionStatus } from '../lib/types'
import { errorResponse, mockApi, renderApp } from '../test/helpers'
import { DataPage, describeStatus, parseSymbols } from './DataPage'

afterEach(() => vi.unstubAllGlobals())

const idle = (extra: Partial<JobProgress> = {}): JobProgress => ({
  running: false, phase: 'idle', current: null, inserted: 0, failures: [], error: null, startedAt: null, finishedAt: null, ...extra,
})

const STATUS: SessionStatus = {
  clock: { now: '2026-09-21T10:00:00', state: 'OPEN', tradingDay: true, useLiveData: true, minutesRemaining: 330, holidaysLoaded: 0 },
  dataSource: 'live',
  buffer: { bars: 1200, recording: ['RELIANCE', 'TCS'], unresolved: [], pendingBars: 4, barsWritten: 900, barsDropped: 0, lastError: null, running: true },
  reconciliation: { doneToday: false, lastReport: null },
}

function routes(overrides: Record<string, unknown> = {}) {
  return {
    'GET /api/ingest/interval': { interval: '1minute', discovered: true },
    'GET /api/ingest/coverage': { companies: 2081, tablesPresent: 2100, approxBars: 5_000_000 },
    'GET /api/ingest/progress': idle(),
    'GET /api/macro/progress': idle(),
    'GET /api/universe/coverage': { companies: 2081, withData: 2000, emptyTable: 80, noTable: 1, emptySample: [] },
    'GET /api/session/status': STATUS,
    ...overrides,
  }
}

const page = () => renderApp(<DataPage />, { route: '/data' })

describe('parseSymbols', () => {
  it('splits on commas, spaces and newlines, upper-cases and de-duplicates', () => {
    expect(parseSymbols('reliance, tcs\ninfy;  RELIANCE ,, m&m')).toEqual(['RELIANCE', 'TCS', 'INFY', 'M&M'])
    expect(parseSymbols('  ')).toEqual([])
  })
})

describe('describeStatus', () => {
  it.each([
    ['ok', 'official bars stored'],
    ['nothing_buffered', 'nothing to compare'],
    ['no_broker_session', 'recorded bars are kept'],
    ['no_interval_known', 'Run the historical download'],
    ['kept_buffer_incomplete_official_data', 'kept'],
    ['stopped', 'Nothing was cleared'],
    ['database_unavailable', 'unavailable'],
    ['something_new', 'something_new'],
  ])('explains %s in words', (status, expected) => {
    expect(describeStatus({ date: '2026-09-21', status })).toContain(expected)
  })
})

describe('Data page: downloads', () => {
  it('shows the interval, the coverage and starts a download', async () => {
    const api = mockApi(routes({ 'POST /api/ingest/historical': { started: true, interval: 'auto' } }))
    page()
    expect(await screen.findByText('1minute')).toBeInTheDocument()
    expect(screen.getAllByText('2,081').length).toBeGreaterThan(0)
    await userEvent.click(screen.getByRole('button', { name: 'Download historical data' }))
    expect(await screen.findByText('Download started.')).toBeInTheDocument()
    expect(api.calls.find((c) => c.key === 'POST /api/ingest/historical')).toBeTruthy()
    expect(api.fetchMock.mock.calls.some(([url]) => String(url) === '/api/ingest/historical?interval=auto')).toBe(true)
  })

  it('shows live progress, and locks every start button while a job runs', async () => {
    mockApi(routes({
      'GET /api/ingest/progress': idle({ running: true, phase: 'Downloading 1minute bars', totalSymbols: 2081, completedSymbols: 400, inserted: 12345, current: 'HDFCBANK', failedSymbols: 2, failures: ['M&M: empty body', 'X: boom'] }),
    }))
    page()
    expect(await screen.findByText('Downloading 1minute bars')).toBeInTheDocument()
    expect(screen.getByText(/400 of 2,081 symbols · HDFCBANK · 12,345 new bars · 2 failed/)).toBeInTheDocument()
    expect(screen.getByRole('progressbar', { name: /Stocks 400 of 2081/ })).toHaveAttribute('value', '400')
    expect(screen.getByRole('button', { name: 'Downloading…' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Download macro only' })).toBeDisabled()
    expect(screen.getByText('2 failures (first ones)')).toBeInTheDocument()
    expect(screen.getByText('M&M: empty body')).toBeInTheDocument()
  })

  it('shows the macro job with its own unit and a finished run as finished', async () => {
    mockApi(routes({
      'GET /api/macro/progress': idle({ phase: 'done', totalInstruments: 68, completedInstruments: 68, inserted: 900 }),
    }))
    page()
    expect(await screen.findByText(/68 of 68 instruments · 900 new bars/)).toBeInTheDocument()
    expect(screen.getByText('Finished')).toBeInTheDocument()
  })

  it('says why a run failed', async () => {
    mockApi(routes({ 'GET /api/ingest/progress': idle({ phase: 'failed', error: 'Stopped at TCS: Reconnect the broker session.' }) }))
    page()
    expect(await screen.findByText('Stopped at TCS: Reconnect the broker session.')).toBeInTheDocument()
  })

  it('offers a link to the broker page when there is no live session', async () => {
    mockApi(routes({ 'POST /api/ingest/historical': errorResponse(428, 'Connect the Sharekhan session first.', 'broker_not_connected') }))
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Download historical data' }))
    expect(await screen.findByText(/Connect the Sharekhan session first\./)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Open the broker connection page' })).toHaveAttribute('href', '/broker')
  })

  it('shows any other refusal in the backend’s own words', async () => {
    mockApi(routes({ 'POST /api/macro/download': errorResponse(409, 'No minute interval has been established yet.') }))
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Download macro only' }))
    expect(await screen.findByText('No minute interval has been established yet.')).toBeInTheDocument()
  })

  it('probes the interval and lists what each candidate returned', async () => {
    mockApi(routes({
      'POST /api/ingest/probe-interval': {
        chosen: null,
        warning: "'daily' works but no candidate returned bars with a time of day.",
        attempts: [
          { interval: 'daily', bars: 3750, intraday: false, first: null, last: null, error: null },
          { interval: '1minute', bars: 0, intraday: false, first: null, last: null, error: 'Invalid Chart Period' },
        ],
      },
    }))
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Re-check interval' }))
    expect(await screen.findByText(/no candidate returned bars with a time of day/)).toBeInTheDocument()
    await userEvent.click(screen.getByText('What each interval returned'))
    const table = screen.getByRole('table', { name: '' }) as HTMLElement
    expect(within(table).getByText('Invalid Chart Period')).toBeInTheDocument()
    expect(within(table).getByText('3750')).toBeInTheDocument()
  })

  it('reports coverage that could not be read without hiding the buttons', async () => {
    mockApi(routes({ 'GET /api/ingest/coverage': errorResponse(503, 'Market database unavailable: down', 'database_unavailable') }))
    page()
    expect(await screen.findByText(/Coverage unavailable: Market database unavailable: down/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Download historical data' })).toBeEnabled()
  })
})

describe('Data page: universe', () => {
  const SCAN = {
    instruments: 5538, candidates: 12, alreadyHeld: 2081, missingIndustry: 3,
    excludedByReason: { fund_isin: 800, 'instType=BE': 40 },
    sample: [{ symbol: 'AAA', companyName: 'Alpha Ltd', isin: 'INE1', scripCode: '11', industry: null }],
  }

  it('cannot add before a scan, then adds what the scan found and clears it', async () => {
    const api = mockApi(routes({
      'POST /api/universe/scan': SCAN,
      'POST /api/universe/add': { requested: 12, inserted: 12, tablesCreated: 12, skippedAlreadyHeld: 0, failures: ['ZZ: unusable table name'], companyTotal: 2093, note: 'Press download.' },
    }))
    page()
    const add = await screen.findByRole('button', { name: 'Add to universe' })
    expect(add).toBeDisabled()
    await userEvent.click(screen.getByRole('button', { name: 'Scan the NSE list' }))
    expect(await screen.findByText('12 new companies found in 5,538 listed instruments.')).toBeInTheDocument()
    expect(screen.getByText('fund_isin')).toBeInTheDocument()
    expect(screen.getByText('AAA')).toBeInTheDocument()
    expect(screen.getByText(/3 of the new companies have no industry/)).toBeInTheDocument()
    expect(add).toBeEnabled()
    await userEvent.click(add)
    expect(await screen.findByText('Added 12 companies (2,093 in total).')).toBeInTheDocument()
    expect(api.fetchMock.mock.calls.some(([url]) => String(url) === '/api/universe/add?limit=0')).toBe(true)
    expect(screen.getByText('1 could not be added')).toBeInTheDocument()
    expect(screen.queryByText('Why the rest was left out')).not.toBeInTheDocument()       // a used scan is stale
    expect(screen.getByRole('button', { name: 'Add to universe' })).toBeDisabled()
  })

  it('sends the limit, and refuses one that is not a whole number in range', async () => {
    const api = mockApi(routes({
      'POST /api/universe/scan': SCAN,
      'POST /api/universe/add': { requested: 5, inserted: 5, tablesCreated: 5, skippedAlreadyHeld: 0, failures: [], companyTotal: 2086, note: '' },
    }))
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Scan the NSE list' }))
    const limit = await screen.findByLabelText('Add at most')
    const add = screen.getByRole('button', { name: 'Add to universe' })
    for (const bad of ['-1', '1.5', 'abc', '5001']) {
      await userEvent.clear(limit)
      await userEvent.type(limit, bad)
      expect(add).toBeDisabled()
    }
    expect(screen.getByText(/whole number from 0 to 5000/)).toBeInTheDocument()
    await userEvent.clear(limit)
    await userEvent.type(limit, '5')
    expect(add).toBeEnabled()
    await userEvent.click(add)
    await waitFor(() => expect(api.fetchMock.mock.calls.some(([url]) => String(url) === '/api/universe/add?limit=5')).toBe(true))
  })

  it('does not offer to add when the scan found nothing new', async () => {
    mockApi(routes({ 'POST /api/universe/scan': { ...SCAN, candidates: 0, sample: [], excludedByReason: {}, missingIndustry: 0 } }))
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Scan the NSE list' }))
    expect(await screen.findByText('0 new companies found in 5,538 listed instruments.')).toBeInTheDocument()
    expect(screen.getByText('Nothing was excluded.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Add to universe' })).toBeDisabled()
  })

  it('hides the remove-empty button once there is nothing empty', async () => {
    mockApi(routes({ 'GET /api/universe/coverage': { companies: 5, withData: 5, emptyTable: 0, noTable: 0, emptySample: [] } }))
    page()
    await screen.findByRole('button', { name: 'Scan the NSE list' })
    expect(screen.queryByRole('button', { name: /Remove .* empty/ })).not.toBeInTheDocument()
  })

  it('asks before removing empty companies, and does nothing on a decline', async () => {
    const api = mockApi(routes())
    vi.spyOn(window, 'confirm').mockReturnValue(false)
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Remove 81 empty companies' }))
    expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('81 companies'))
    expect(api.count('POST /api/universe/remove-empty')).toBe(0)
  })

  it('removes empty companies on confirm and reports what was dropped', async () => {
    const api = mockApi(routes({
      'POST /api/universe/remove-empty': { removed: 2, removedSample: ['AKI', 'ARIES'], tablesDropped: 1, companyTotal: 2079 },
    }))
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    page()
    await userEvent.click(await screen.findByRole('button', { name: 'Remove 81 empty companies' }))
    expect(await screen.findByText('Removed 2 companies with no data (2,079 left).')).toBeInTheDocument()
    expect(screen.getByText('Removed: AKI, ARIES')).toBeInTheDocument()
    expect(api.calls.find((c) => c.key === 'POST /api/universe/remove-empty')).toBeTruthy()
  })
})

describe('Data page: live recording', () => {
  it('starts from what is already recorded and saves the cleaned list', async () => {
    const api = mockApi(routes({
      'POST /api/session/watch': { recording: ['INFY', 'RELIANCE'], unresolved: ['NOPE'] },
    }))
    page()
    const box = await screen.findByLabelText(/Symbols to record/)
    await waitFor(() => expect(box).toHaveValue('RELIANCE, TCS'))
    await userEvent.clear(box)
    await userEvent.type(box, 'infy reliance, nope  infy')
    expect(screen.getByText('3 in the box')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Save list' }))
    expect(await screen.findByText(/Recording 2 symbols\. Not found in Sharekhan's list: NOPE\./)).toBeInTheDocument()
    expect(api.calls.find((c) => c.key === 'POST /api/session/watch')?.body).toEqual({ symbols: ['INFY', 'RELIANCE', 'NOPE'] })
  })

  it('does not overwrite what someone is typing when the status refreshes', async () => {
    const api = mockApi(routes({ 'POST /api/session/watch': { recording: ['RELIANCE', 'TCS', 'WIPRO'], unresolved: [] } }))
    page()
    const box = await screen.findByLabelText(/Symbols to record/)
    await waitFor(() => expect(box).toHaveValue('RELIANCE, TCS'))
    await userEvent.type(box, ', WIPRO')
    const before = api.count('GET /api/session/status')
    // Saving reloads the status; the mocked status still says "RELIANCE, TCS", and must not replace the box.
    await userEvent.click(screen.getByRole('button', { name: 'Save list' }))
    await waitFor(() => expect(api.count('GET /api/session/status')).toBeGreaterThan(before))
    expect(box).toHaveValue('RELIANCE, TCS, WIPRO')
  })

  it('refuses more than 500 symbols before sending anything', async () => {
    const api = mockApi(routes())
    page()
    const box = await screen.findByLabelText(/Symbols to record/)
    await userEvent.clear(box)
    await userEvent.click(box)
    await userEvent.paste(Array.from({ length: 501 }, (_, i) => `S${i}`).join(' '))
    expect(screen.getByRole('button', { name: 'Save list' })).toBeDisabled()
    expect(screen.getByText(/more than 500 symbols/)).toBeInTheDocument()
    expect(api.count('POST /api/session/watch')).toBe(0)
  })

  it('shows buffer health: pending bars, a recorder problem, and bars lost to a long outage', async () => {
    mockApi(routes({
      'GET /api/session/status': { ...STATUS, buffer: { ...STATUS.buffer, lastError: 'Market database unreachable: down', barsDropped: 7, pendingBars: 90 } },
    }))
    page()
    expect(await screen.findByText(/Recorder: Market database unreachable: down/)).toBeInTheDocument()
    expect(screen.getByText(/7 bars were dropped/)).toBeInTheDocument()
    expect(screen.getByText('90')).toBeInTheDocument()
  })

  it('reconciles a chosen day and summarises the feed-quality report', async () => {
    const api = mockApi(routes({
      'POST /api/session/consolidate': {
        date: '2026-09-18', status: 'ok', barsCompared: 3000, barsMismatched: 30, barsStored: 4000, agreementRate: 99, feedCompleteness: 97.5, symbolsKept: [],
      },
    }))
    page()
    await userEvent.type(await screen.findByLabelText('Day to reconcile'), '2026-09-18')
    await userEvent.click(screen.getByRole('button', { name: 'Reconcile now' }))
    expect(await screen.findByText('Reconciliation finished: ok.')).toBeInTheDocument()
    expect(api.fetchMock.mock.calls.some(([url]) => String(url) === '/api/session/consolidate?date=2026-09-18')).toBe(true)
    const report = screen.getByLabelText('Last reconciliation')
    expect(within(report).getByText('97.5%')).toBeInTheDocument()
    expect(within(report).getByText('99%')).toBeInTheDocument()
    expect(within(report).getByText('4,000')).toBeInTheDocument()
  })

  it('warns, in words, when a reconciliation kept the buffer', async () => {
    mockApi(routes({
      'GET /api/session/status': { ...STATUS, reconciliation: { doneToday: true, lastReport: { date: '2026-09-21', status: 'no_broker_session', bufferCleared: false } } },
    }))
    page()
    const report = await screen.findByLabelText('Last reconciliation')
    expect(within(report).getByText(/recorded bars are kept/)).toBeInTheDocument()
  })

  it('lists the symbols whose recording was kept for another try', async () => {
    mockApi(routes({
      'GET /api/session/status': { ...STATUS, reconciliation: { doneToday: false, lastReport: { date: '2026-09-21', status: 'kept_buffer_incomplete_official_data', barsCompared: 10, barsMismatched: 0, barsStored: 10, symbolsKept: ['TCS', 'INFY'] } } },
    }))
    page()
    expect(await screen.findByText('Kept for another try (official data missing): TCS, INFY')).toBeInTheDocument()
  })

  it('says so when nothing has been reconciled yet, and runs for today with no date', async () => {
    const api = mockApi(routes({ 'POST /api/session/consolidate': { date: '2026-09-21', status: 'nothing_buffered' } }))
    page()
    expect(await screen.findByText('No reconciliation has run since the app started.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Reconcile now' }))
    await waitFor(() => expect(api.fetchMock.mock.calls.some(([url]) => String(url) === '/api/session/consolidate')).toBe(true))
  })
})
