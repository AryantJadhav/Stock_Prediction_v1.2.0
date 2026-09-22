import { toNumber } from './format'
import type { PortfolioRow } from './types'

/**
 * Holdings, laid out to match Sharekhan's own DPSR statement (order and labels are taken from that
 * export, so the screen reads like the statement the user already knows).
 *
 * The broker's field names are undocumented and inconsistent, so nothing here assumes a spelling:
 * every field is matched by a NORMALISED name (lowercase, letters and digits only), plus a short
 * list of aliases for the few that genuinely differ.
 *
 * Ported from the old dashboard, with two changes worth knowing:
 *   1. The old code stripped '%' from "TODAYS % CHANGE" (-> "todayschange") but its calculation
 *      looked for "todayspercentchange", so the derived percentage columns could never fire. Columns
 *      here have explicit ids and the calculation keys off the id.
 *   2. Live-priced columns prefer the LIVE quote when one exists and fall back to what the broker
 *      sent. The old code preferred the broker's value, which is as of its last statement -- on a
 *      live screen that would freeze the numbers the user is watching.
 */

export type ColumnKind = 'text' | 'int' | 'money' | 'signed' | 'pct'

export interface Column {
  id: string
  label: string
  kind: ColumnKind
  /** Other normalised names the broker may use for the same field. */
  aliases?: readonly string[]
  /** Priced from the live quote when one is available. */
  live?: boolean
}

export const HOLDING_COLUMNS: readonly Column[] = [
  { id: 'scrip', label: 'SCRIP NAME', kind: 'text', aliases: ['symbol', 'tradingsymbol', 'scrip', 'scripcode', 'name'] },
  { id: 'exchange', label: 'EXCHANGE', kind: 'text' },
  { id: 'receivable', label: 'RECEIVABLE', kind: 'int' },
  // "aval" is the field Sharekhan actually sends, so it is listed first.
  { id: 'qty', label: 'AVAILABLE QTY', kind: 'int', aliases: ['aval', 'freeqty', 'avlqty', 'netqty', 'quantity', 'qty'] },
  { id: 'pledge', label: 'PLEDGE QTY', kind: 'int', aliases: ['pledge', 'totalpledgeqty', 'eqpledgeqty', 'commpledgeqty'] },
  { id: 'holdPrice', label: 'HOLD PRICE', kind: 'money', aliases: ['avgprice', 'averageprice', 'buyprice', 'avgbuyprice'] },
  { id: 'holdValue', label: 'HOLD VALUE', kind: 'money', aliases: ['buyvalue', 'investedvalue', 'holdingvalue'] },
  { id: 'bseLtp', label: 'BSE LTP', kind: 'money', live: true },
  {
    id: 'nsePrice',
    label: 'NSE PRICE',
    kind: 'money',
    live: true,
    aliases: ['nseltp', 'mktprice', 'ltp', 'lastprice', 'lasttradedprice', 'currentprice'],
  },
  { id: 'mktValue', label: 'MKT VALUE', kind: 'money', live: true, aliases: ['marketvalue', 'currentvalue'] },
  { id: 'todaysPl', label: "TODAYS PROFIT/LOSS", kind: 'signed', live: true, aliases: ['daypnl', 'todaypnl', 'todayspl'] },
  { id: 'todaysPct', label: 'TODAYS % CHANGE', kind: 'pct', live: true },
  { id: 'totalPl', label: 'TOTAL PROFIT/LOSS', kind: 'signed', live: true, aliases: ['pnl', 'profitloss', 'totalpl'] },
  { id: 'totalPct', label: 'TOTAL % CHANGE', kind: 'pct', live: true },
  { id: 'mtfMargin', label: 'MTF MARGIN VALUE', kind: 'money' },
  { id: 'mtfFunded', label: 'MTF FUNDED QTY', kind: 'int' },
  { id: 'mtfCollateral', label: 'MTF COLLATERAL QTY', kind: 'int' },
  { id: 'mtfPl', label: 'TODAYS MTF P/L', kind: 'signed' },
  { id: 'commPledge', label: 'COMM PLEDGE MARGIN', kind: 'money' },
]

/**
 * Fields the API returns that carry no meaning here. Without this list they would come back as
 * "extra" columns on the right, undoing the point of leaving them out.
 */
const HIDDEN = new Set([
  'totalchange', 'eqpledgeqty', 'commpledgeqty', 'totalpledgeqty', 'investmentqty', 'bigtradeqty',
  'collateralvalue', 'mtfreceivable', 'mtfrate', 'todaysmtfqty', 'mtfavailable', 'communpledgeqty',
  'tradingallowed', 'pool', 'invstqty', 'dpmarginqty', 'dpmarginvalue', 'marginqty', 'cncqty', 'mf',
  'dp', 'customerid', 'dpqty',
])

/** Strip everything but letters and digits: "TODAYS PROFIT/LOSS" and "todaysProfitLoss" become the same. */
export const norm = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]/g, '')

function lookupOf(row: PortfolioRow): Map<string, unknown> {
  const map = new Map<string, unknown>()
  for (const [key, value] of Object.entries(row)) map.set(norm(key), value)
  return map
}

const present = (value: unknown): boolean =>
  value !== undefined && value !== null && value !== '' && !(typeof value === 'number' && Number.isNaN(value))

/** What the broker sent for a column, matching by normalised label, then by alias. */
export function raw(row: PortfolioRow, column: Column): unknown {
  const map = lookupOf(row)
  for (const name of [norm(column.label), ...(column.aliases ?? [])]) {
    if (map.has(name)) return map.get(name)
  }
  return undefined
}

function byName(row: PortfolioRow, ...names: string[]): unknown {
  const map = lookupOf(row)
  for (const name of names) if (map.has(name)) return map.get(name)
  return undefined
}

const COLUMN = Object.fromEntries(HOLDING_COLUMNS.map((c) => [c.id, c])) as Record<string, Column>
const col = (id: string): Column => {
  const found = COLUMN[id]
  if (!found) throw new Error(`unknown column ${id}`)
  return found
}

/**
 * Total quantity held. The API splits holdings across several buckets, so the headline quantity is
 * whichever is populated first -- NOT their sum, because some are subsets of others.
 */
export function heldQty(row: PortfolioRow): number {
  for (const value of [raw(row, col('qty')), byName(row, 'dpqty'), byName(row, 'investmentqty')]) {
    const found = toNumber(value)
    if (found) return found
  }
  return 0
}

/** A live price for a held symbol, on each venue. */
export interface HeldQuote {
  ltp: number | null
  bseLtp: number | null
  previousClose: number | null
}

const symbolOf = (row: PortfolioRow): string => String(raw(row, col('scrip')) ?? '').toUpperCase()

/**
 * Columns the holdings API does not return but that follow arithmetically from what it does return
 * plus a price. Computed only where every input genuinely exists, so a missing price yields undefined
 * (shown as a dash) rather than a fabricated zero.
 */
export function derive(row: PortfolioRow, column: Column, quote: HeldQuote | undefined): number | undefined {
  const qty = heldQty(row)
  const avg = toNumber(raw(row, col('holdPrice')))
  const nse = quote?.ltp ?? null
  const bse = quote?.bseLtp ?? null

  // Value the holding on the exchange it is actually held on: the two venues quote the same stock
  // at slightly different prices, and pricing a BSE holding off the NSE tick gives a market value
  // that never matches the broker's own statement. Falls back to the other venue when the preferred
  // one has not ticked, since a marginally different price beats an empty cell.
  const heldOn = String(raw(row, col('exchange')) ?? 'NSE').toUpperCase()
  const preferBse = heldOn.startsWith('B')
  const ltp = preferBse ? (bse ?? nse) : (nse ?? bse)
  const prev = quote?.previousClose ?? null

  switch (column.id) {
    case 'holdValue':
      return avg !== null && qty ? avg * qty : undefined
    case 'nsePrice':
      return nse ?? undefined
    case 'bseLtp':
      return bse ?? undefined
    case 'mktValue':
      return ltp !== null && qty ? ltp * qty : undefined
    case 'todaysPl':
      return ltp !== null && prev !== null && qty ? (ltp - prev) * qty : undefined
    case 'todaysPct':
      return ltp !== null && prev ? ((ltp - prev) / prev) * 100 : undefined
    // Total P/L is against the AVERAGE BUY PRICE, not yesterday's close: what the position has made
    // since it was bought, rather than today's move. Both are shown because they answer different
    // questions and can point opposite ways (a stock up today can still be deeply underwater).
    case 'totalPl':
      return ltp !== null && avg !== null && qty ? (ltp - avg) * qty : undefined
    case 'totalPct':
      return ltp !== null && avg ? ((ltp - avg) / avg) * 100 : undefined
    default:
      return undefined
  }
}

/** The value to display: live where the column is priced live, otherwise what the broker sent. */
export function pick(row: PortfolioRow, column: Column, quote: HeldQuote | undefined): unknown {
  const sent = raw(row, column)
  if (column.live) {
    const computed = derive(row, column, quote)
    if (computed !== undefined) return computed
    return present(sent) ? sent : undefined
  }
  if (present(sent)) return sent
  return derive(row, column, quote)
}

export const quoteFor = (row: PortfolioRow, quotes: ReadonlyMap<string, HeldQuote>): HeldQuote | undefined =>
  quotes.get(symbolOf(row))

export { symbolOf }

/** Fields the API returned that the statement layout does not list. Appended, never silently dropped. */
export function extraColumns(rows: readonly PortfolioRow[]): string[] {
  const first = rows[0]
  if (!first) return []
  const known = new Set<string>(HIDDEN)
  for (const column of HOLDING_COLUMNS) {
    known.add(norm(column.label))
    column.aliases?.forEach((alias) => known.add(alias))
  }
  return Object.keys(first).filter((key) => !known.has(norm(key)))
}

export interface HoldingsSummary {
  count: number
  invested: number
  marketValue: number
  dayPl: number
  totalPl: number
  /** Weighted: total P/L over total invested. Null when nothing was invested. */
  totalPct: number | null
}

export function summarise(rows: readonly PortfolioRow[], quotes: ReadonlyMap<string, HeldQuote>): HoldingsSummary {
  let invested = 0
  let marketValue = 0
  let dayPl = 0
  let totalPl = 0
  for (const row of rows) {
    const quote = quoteFor(row, quotes)
    invested += toNumber(pick(row, col('holdValue'), quote)) ?? 0
    marketValue += toNumber(pick(row, col('mktValue'), quote)) ?? 0
    dayPl += toNumber(pick(row, col('todaysPl'), quote)) ?? 0
    totalPl += toNumber(pick(row, col('totalPl'), quote)) ?? 0
  }
  // Portfolio return is weighted by position size, not the average of the per-row percentages:
  // averaging would let a tiny position down 60% count as heavily as the largest holding.
  return { count: rows.length, invested, marketValue, dayPl, totalPl, totalPct: invested ? (totalPl / invested) * 100 : null }
}

/** Unique held symbols, in order, for the live-price subscription. */
export function heldSymbols(rows: readonly PortfolioRow[]): string[] {
  return [...new Set(rows.map(symbolOf).filter(Boolean))]
}
