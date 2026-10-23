/** Wire types: what the backend sends. See backend/README.md ("Live screen protocol"). */

export type Exchange = 'NC' | 'BC'
export type Timeframe = '1m' | '3m' | '5m' | '15m' | '30m' | '45m' | '1h' | '1d'
export const TIMEFRAMES: readonly Timeframe[] = ['1m', '3m', '5m', '15m', '30m', '45m', '1h', '1d']

/** The decision layer's three time periods (assembler/decision): intraday = the next 5, 15 or 45
 * minutes (see INTRADAY_HORIZONS), short term = 1-2 weeks, long term = 1-6 months. */
export type PredictionPeriod = 'intraday' | 'short' | 'long'
export const PREDICTION_PERIODS: readonly PredictionPeriod[] = ['intraday', 'short', 'long']
export const PERIOD_LABELS: Record<PredictionPeriod, string> = { intraday: 'Intraday', short: 'Short Term', long: 'Long Term' }
export const PERIOD_HINTS: Record<PredictionPeriod, string> = {
  intraday: 'Next 5, 15 or 45 minutes, closed the same day',
  short: 'Next 1-2 weeks',
  long: 'Next 1-6 months',
}

/** Intraday look-aheads: one model each (assembler/decision/intraday_multi.py). */
export type IntradayHorizon = '5m' | '15m' | '45m'
export const INTRADAY_HORIZONS: readonly IntradayHorizon[] = ['5m', '15m', '45m']
export const HORIZON_LABELS: Record<IntradayHorizon, string> = { '5m': '5 min', '15m': '15 min', '45m': '45 min' }

/** The `period` the prediction API is asked for. */
export function apiPeriod(period: PredictionPeriod, horizon: IntradayHorizon): string {
  return period === 'intraday' ? `intraday_${horizon}` : period
}

/**
 * `time` is a chart convention, NOT an epoch: India wall-clock time encoded as UTC, so the chart
 * axis (which prints UTC) reads 09:15 rather than 03:45. `iso` is the plain wall-clock string.
 */
export interface Candle {
  time: number
  iso: string
  open: number
  high: number
  low: number
  close: number
  volume: number
  ticks: number
}

export interface CandleUpdate extends Candle {
  symbol: string
  exchange: Exchange
  timeframe: Timeframe
}

export interface Quote {
  symbol: string
  exchange: Exchange
  ltp: number | null
  previousClose: number | null
  change: number | null
  changePct: number | null
  open: number | null
  high: number | null
  low: number | null
  volume: number | null
  asOf: string | null
  receivedAt: string | null
}

export type MarketStateName = 'BEFORE_OPEN' | 'OPEN' | 'CLOSING' | 'CLOSED' | 'HOLIDAY'

export interface MarketState {
  now: string
  state: MarketStateName
  tradingDay: boolean
  useLiveData: boolean
  minutesRemaining: number
  holidaysLoaded: number
}

/** Why there is or is not a price (backend: MarketHub.diagnose). */
export type FeedStateName =
  | 'idle'
  | 'no_instruments'
  | 'no_broker_session'
  | 'feed_down'
  | 'market_closed'
  | 'no_ticks'
  | 'ticks_unmatched'
  | 'waiting'
  | 'live'

export interface ReadyFrame {
  type: 'ready'
  user: string
  market: MarketState
  timeframes: Timeframe[]
  limits: { candleSubscriptions: number; watch: number; history: number }
}
export interface SnapshotFrame {
  type: 'snapshot'
  id?: string | number | null
  symbol: string
  exchange: Exchange
  timeframe: Timeframe
  candles: Candle[]
  sources: { database: number; live: number }
  note: string | null
  quote: Quote | null
  market: MarketState
}
export interface UpdateFrame {
  type: 'update'
  serverTime: number
  quotes: Quote[]
  candles: CandleUpdate[]
}
export interface StatusFrame {
  type: 'status'
  state: FeedStateName
  detail: string
  market: MarketState
}
export interface WatchingFrame {
  type: 'watching'
  id?: string | number | null
  count: number
  unresolved: string[]
}
export interface UnsubscribedFrame {
  type: 'unsubscribed'
  id?: string | number | null
  symbol: string
  exchange: Exchange
  timeframe: Timeframe | null
}
export interface ErrorFrame {
  type: 'error'
  id?: string | number | null
  code?: string
  message: string
}
export interface PongFrame {
  type: 'pong'
  id?: string | number | null
}
export type ServerFrame =
  | ReadyFrame
  | SnapshotFrame
  | UpdateFrame
  | StatusFrame
  | WatchingFrame
  | UnsubscribedFrame
  | ErrorFrame
  | PongFrame

// ---------------------------------------------------------------- REST

export interface Company {
  symbol: string
  name: string | null
  sector: string | null
  industry: string | null
}

export interface BrokerSession {
  present: boolean
  issuedAt: string | null
  expiredLikely: boolean
  minutesRemaining: number
  detail: string
  configured: boolean
  hasSecret: boolean
  customerId: string | null
}

export interface CredentialSummary {
  stored: boolean
  apiKey: string | null
  customerId: string | null
  hasSecret: boolean
  hasAccessToken: boolean
  tokenIssuedAt: string | null
}

export interface StorageStatus {
  supabaseConfigured: boolean
  encryptionConfigured: boolean
}

export type PortfolioRow = Record<string, unknown>
export interface PortfolioResponse {
  rows: PortfolioRow[]
  customerId: string
  apiMessage?: string
  note?: string
}

// ---- data management (downloads, universe, live recording)

/** Progress of a background job. The count fields are named for what is counted (Symbols / Instruments). */
export interface JobProgress {
  running: boolean
  phase: string
  current: string | null
  inserted: number
  failures: string[]
  error: string | null
  startedAt: string | null
  finishedAt: string | null
  totalSymbols?: number
  completedSymbols?: number
  failedSymbols?: number
  totalInstruments?: number
  completedInstruments?: number
  failedInstruments?: number
}

export interface IntervalInfo {
  interval: string
  discovered: boolean
}

export interface ProbeAttempt {
  interval: string
  bars: number
  intraday: boolean
  first: string | null
  last: string | null
  error: string | null
}
export interface ProbeResult {
  chosen: string | null
  attempts: ProbeAttempt[]
  warning: string | null
}

export interface IngestCoverage {
  companies: number
  tablesPresent: number
  approxBars: number
}

export interface UniverseCandidate {
  symbol: string
  companyName: string | null
  isin: string | null
  scripCode: string | null
  industry: string | null
}
export interface UniverseScan {
  instruments: number
  candidates: number
  alreadyHeld: number
  excludedByReason: Record<string, number>
  missingIndustry: number
  sample: UniverseCandidate[]
}
export interface UniverseAdded {
  requested: number
  inserted: number
  tablesCreated: number
  skippedAlreadyHeld: number
  failures: string[]
  companyTotal: number
  note: string
}
export interface UniverseCoverage {
  companies: number
  withData: number
  emptyTable: number
  noTable: number
  emptySample: string[]
}
export interface UniverseRemoved {
  removed: number
  removedSample: string[]
  tablesDropped: number
  companyTotal: number
}

export interface ReconciliationReport {
  date: string
  status: string
  detail?: string
  symbolsBuffered?: number
  symbolsFetched?: number
  symbolsCleared?: number
  symbolsKept?: string[]
  barsStored?: number
  officialBars?: number
  barsCompared?: number
  barsMismatched?: number
  extraLiveBars?: number
  agreementRate?: number | null
  feedCompleteness?: number | null
  bufferCleared?: boolean
}

export interface RecorderStatus {
  recording: string[]
  unresolved: string[]
  pendingBars: number
  barsWritten: number
  barsDropped: number
  lastError: string | null
  running: boolean
}
export interface SessionStatus {
  clock: MarketState
  dataSource: string
  buffer: RecorderStatus & { bars: number }
  reconciliation: { doneToday: boolean; lastReport: ReconciliationReport | null }
}

// ---- prediction panel (plumbing only: no model is designated production-ready yet)

export interface PredictionStatus {
  serviceUrl: string
  available: boolean
  /** The model's own /health body when reachable; a plain sentence when it is not. */
  detail: unknown
}

/** Shaped exactly like the model service's own response (snake_case): the backend proxies it
 * unchanged apart from stripping `embedding`, so a real model can be pointed at with no UI change. */
export interface Prediction {
  symbol: string
  timeframe: string
  window_end: string
  bars_used: number
  bars_available: number
  last_close: number
  pattern: string
  pattern_reason: string
  horizon_bars: number
  direction: string
  confidence: number
  probabilities: Record<string, number>
  confidence_calibrated: boolean
  experiment: string
  generated_at: string
  /** Present when the answer comes from the decision layer (assembler/decision/service.py). */
  period?: PredictionPeriod
  decision?: Decision
}

/** The decision layer's trading view of one stock: rank, fuzzy-sized position, stop and target. */
export interface Decision {
  about: string
  decided_at: string
  rank_pct: number
  universe: number
  buy_threshold: number
  risk_reward: number | null
  /** Branch E's recent news-risk score (0-1); null when the company had no recent news. */
  news_risk: number | null
  stop_price: number | null
  target_price: number | null
  stop_pct: number | null
  target_pct: number | null
  shares: number
  /** long = buy; short = sell first and buy back the same day (intraday only); none = no trade. Older services omit it. */
  side?: TradeSide | 'none'
  /** Whether this period may suggest a short sale (intraday only). */
  short_allowed?: boolean
  amount: number | null
  fund: number
  gate: string
  /** Intraday only: 15-minute bars still to come in the session after this decision. */
  bars_left?: number | null
}

// ---- live paper trading (assembler/decision/paper_live.py, via /api/prediction/pnl). Money in rupees,
// returns as fractions, times as "HH:MM" when the bar closed.

export type TradeSide = 'long' | 'short'

export interface PaperPosition {
  symbol: string
  side: TradeSide
  shares: number
  entry_time: string
  entry_price: number | null
  last_price: number | null
  stop_price: number | null
  target_price: number | null
  invested: number | null
  pnl: number | null
}

export interface PaperTrade {
  symbol: string
  side: TradeSide
  shares: number
  entry_time: string
  exit_time: string
  entry_price: number | null
  exit_price: number | null
  /** stop | target | time (after one bar) | session_end */
  exit_reason: string
  pnl: number | null
}

export interface PaperAccount {
  label: string
  cost_round_trip: number
  start_value: number
  value: number
  today_pnl: number
  today_return: number
  total_pnl: number
  total_return: number
  cash: number
  invested: number
  realised_pnl: number
  unrealised_pnl: number
  costs_paid: number
  trades: number
  winning_trades: number
  win_rate: number | null
  max_drawdown: number | null
  exits: Record<string, number>
  equity: Array<{ time: string; value: number }>
  open_positions: PaperPosition[]
  /** Newest first. */
  closed_trades: PaperTrade[]
}

export interface PaperDaySummary {
  start_value: number
  value: number
  today_pnl: number
  trades: number
  win_rate: number | null
}

export interface PaperDay {
  day: string
  no_cost: PaperDaySummary
}

export interface PnlResponse {
  horizon: string
  fund: number
  /** The session these numbers are from; `today` says whether that is today. */
  day: string
  today: boolean
  updated: string
  last_bar: string
  session_closed: boolean
  decisions_traded: number
  first_decision: string | null
  started: string
  /** One account, trading costs not included. */
  accounts: { no_cost: PaperAccount }
  days: PaperDay[]
}
