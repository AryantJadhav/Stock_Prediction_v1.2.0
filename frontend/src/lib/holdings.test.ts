import { describe, expect, it } from 'vitest'
import {
  HOLDING_COLUMNS,
  derive,
  extraColumns,
  heldQty,
  heldSymbols,
  norm,
  pick,
  raw,
  summarise,
  symbolOf,
  type Column,
  type HeldQuote,
} from './holdings'

const column = (id: string): Column => {
  const found = HOLDING_COLUMNS.find((c) => c.id === id)
  if (!found) throw new Error(id)
  return found
}
const quote = (ltp: number | null, prev: number | null, bse: number | null = null): HeldQuote => ({ ltp, previousClose: prev, bseLtp: bse })

/** A holdings row shaped like Sharekhan's ("aval" for quantity, camelCase names). */
const row = (extra: Record<string, unknown> = {}) => ({
  scripName: 'RELIANCE',
  exchange: 'NSE',
  aval: 10,
  avgPrice: 1000,
  customerId: 123,
  tradingAllowed: 'Y',
  ...extra,
})

describe('matching the broker\'s field names', () => {
  it('normalises punctuation, case and spacing away', () => {
    expect(norm('TODAYS PROFIT/LOSS')).toBe('todaysprofitloss')
    expect(norm('todaysProfitLoss')).toBe('todaysprofitloss')
    expect(norm('TODAYS % CHANGE')).toBe('todayschange')
  })

  it('finds a value by label or by alias', () => {
    expect(raw({ scripName: 'TCS' }, column('scrip'))).toBe('TCS')             // alias of "SCRIP NAME"? no: exact label is "scripname"
    expect(raw({ symbol: 'INFY' }, column('scrip'))).toBe('INFY')
    expect(raw({ aval: 7 }, column('qty'))).toBe(7)
    expect(raw({ 'HOLD PRICE': 5 }, column('holdPrice'))).toBe(5)
    expect(raw({ nothing: 1 }, column('holdPrice'))).toBeUndefined()
  })

  it('prefers the label match over an alias when both exist', () => {
    expect(raw({ 'AVAILABLE QTY': 1, aval: 2 }, column('qty'))).toBe(1)
  })
})

describe('quantity', () => {
  it('takes the first populated bucket rather than summing (some are subsets of others)', () => {
    expect(heldQty({ aval: 10, dpQty: 10, investmentQty: 10 })).toBe(10)
    expect(heldQty({ aval: 0, dpQty: 8, investmentQty: 5 })).toBe(8)
    expect(heldQty({ aval: '0', dpQty: '', investmentQty: '3' })).toBe(3)
    expect(heldQty({ aval: '1,250' })).toBe(1250)
    expect(heldQty({})).toBe(0)
  })
})

describe('derived columns', () => {
  it('computes the statement columns from quantity, average price and a live price', () => {
    const r = row()
    const q = quote(1100, 1050)
    expect(derive(r, column('holdValue'), q)).toBe(10_000)
    expect(derive(r, column('mktValue'), q)).toBe(11_000)
    expect(derive(r, column('todaysPl'), q)).toBe(500)          // (1100 - 1050) * 10
    expect(derive(r, column('totalPl'), q)).toBe(1000)          // (1100 - 1000) * 10
    expect(derive(r, column('nsePrice'), q)).toBe(1100)
  })

  it('DOES compute the percentage columns (the old code never could: it looked up a name it had stripped)', () => {
    const r = row()
    const q = quote(1100, 1000)
    expect(derive(r, column('todaysPct'), q)).toBeCloseTo(10)
    expect(derive(r, column('totalPct'), q)).toBeCloseTo(10)
    expect(derive(r, column('todaysPct'), quote(990, 1000))).toBeCloseTo(-1)
  })

  it('never fabricates a value from missing inputs', () => {
    const r = row()
    for (const id of ['mktValue', 'todaysPl', 'todaysPct', 'totalPl', 'totalPct', 'nsePrice', 'bseLtp']) {
      expect(derive(r, column(id), undefined)).toBeUndefined()
      expect(derive(r, column(id), quote(null, null))).toBeUndefined()
    }
    expect(derive(r, column('todaysPl'), quote(1100, null))).toBeUndefined()   // no previous close
    expect(derive(row({ aval: 0 }), column('mktValue'), quote(1100, 1000))).toBeUndefined()
    expect(derive(row({ avgPrice: 0 }), column('totalPct'), quote(1100, 1000))).toBeUndefined()
    expect(derive(r, column('todaysPct'), quote(1100, 0))).toBeUndefined()      // never divide by zero
  })

  it('values a BSE holding at the BSE price, falling back to NSE when BSE has not ticked', () => {
    const bseHeld = row({ exchange: 'BSE' })
    expect(derive(bseHeld, column('mktValue'), quote(1100, 1000, 1110))).toBe(11_100)
    expect(derive(bseHeld, column('mktValue'), quote(1100, 1000, null))).toBe(11_000)
    expect(derive(row(), column('mktValue'), quote(1100, 1000, 1110))).toBe(11_000)      // NSE holding: NSE price
    expect(derive(row(), column('mktValue'), quote(null, 1000, 1110))).toBe(11_100)      // NSE silent: BSE
  })

  it('measures total P/L against the average buy price, not yesterday\'s close', () => {
    const r = row({ avgPrice: 1500 })
    const q = quote(1100, 1050)                                  // up today, deeply underwater overall
    expect(derive(r, column('todaysPl'), q)).toBeGreaterThan(0)
    expect(derive(r, column('totalPl'), q)).toBeLessThan(0)
  })
})

describe('choosing between live and broker values', () => {
  it('live-priced columns follow the live quote even when the broker sent a (stale) value', () => {
    const r = row({ mktValue: 5000, ltp: 900 })
    expect(pick(r, column('mktValue'), quote(1100, 1000))).toBe(11_000)
    expect(pick(r, column('nsePrice'), quote(1100, 1000))).toBe(1100)
  })

  it('...and fall back to the broker\'s value while there is no live price', () => {
    const r = row({ mktValue: 5000 })
    expect(pick(r, column('mktValue'), undefined)).toBe(5000)
    expect(pick(row(), column('mktValue'), undefined)).toBeUndefined()
  })

  it('static columns prefer what the broker sent and only derive when it is absent', () => {
    expect(pick(row({ holdValue: 9999 }), column('holdValue'), quote(1, 1))).toBe(9999)
    expect(pick(row(), column('holdValue'), undefined)).toBe(10_000)
    expect(pick(row({ holdValue: '' }), column('holdValue'), undefined)).toBe(10_000)
    expect(pick(row({ holdValue: Number.NaN }), column('holdValue'), undefined)).toBe(10_000)
  })

  it('a zero from the broker is a real value, not "missing"', () => {
    expect(pick(row({ receivable: 0 }), column('receivable'), undefined)).toBe(0)
  })
})

describe('extra columns', () => {
  it('appends fields the statement does not list but hides the meaningless ones', () => {
    const extras = extraColumns([row({ bonusRatio: 2, dp: 'x', mf: 'n', aval: 10, pledge: 0 })])
    expect(extras).toEqual(['bonusRatio'])
    expect(extras).not.toContain('customerId')
    expect(extras).not.toContain('tradingAllowed')
  })

  it('does not list the columns it already shows, under any of their names', () => {
    const extras = extraColumns([{ scripName: 'A', symbol: 'A', aval: 1, avgPrice: 2, buyValue: 3, marketValue: 4, unknownThing: 5 }])
    expect(extras).toEqual(['unknownThing'])
  })

  it('handles no rows', () => {
    expect(extraColumns([])).toEqual([])
  })
})

describe('summary', () => {
  const rows = [
    row({ scripName: 'A', aval: 10, avgPrice: 100 }),
    row({ scripName: 'B', aval: 100, avgPrice: 10 }),
  ]
  const quotes = new Map<string, HeldQuote>([
    ['A', quote(120, 110)],
    ['B', quote(5, 6)],
  ])

  it('adds up invested, current value and both P/L figures', () => {
    const s = summarise(rows, quotes)
    expect(s.count).toBe(2)
    expect(s.invested).toBe(2000)                        // 10*100 + 100*10
    expect(s.marketValue).toBe(1700)                     // 10*120 + 100*5
    expect(s.dayPl).toBe(10 * 10 + 100 * -1)             // 100 - 100
    expect(s.totalPl).toBe(-300)                         // (120-100)*10 + (5-10)*100
  })

  it('weights the portfolio return by position size instead of averaging the rows', () => {
    const s = summarise(rows, quotes)
    expect(s.totalPct).toBeCloseTo(-15)                  // -300 / 2000
    // The naive average of the rows (+20% and -50%) would say -15% too here, so make it differ:
    const skewed = [row({ scripName: 'A', aval: 1, avgPrice: 10 }), row({ scripName: 'B', aval: 1000, avgPrice: 100 })]
    const q = new Map<string, HeldQuote>([['A', quote(20, 20)], ['B', quote(90, 90)]])
    const s2 = summarise(skewed, q)
    expect(s2.totalPct).toBeCloseTo(((20 - 10) * 1 + (90 - 100) * 1000) / (10 + 100_000) * 100)
    expect(s2.totalPct).toBeCloseTo(-9.99, 1)            // not the +100% / -10% mean of +45%
  })

  it('treats holdings with no price as contributing nothing, not as zero-value positions', () => {
    const s = summarise(rows, new Map())
    expect(s.marketValue).toBe(0)
    expect(s.totalPl).toBe(0)
    expect(s.invested).toBe(2000)
  })

  it('has no percentage for an empty portfolio', () => {
    expect(summarise([], new Map()).totalPct).toBeNull()
  })
})

describe('symbols', () => {
  it('extracts unique upper-cased symbols in order', () => {
    const rs = [row({ scripName: 'tcs' }), row({ scripName: 'RELIANCE' }), row({ scripName: 'TCS' }), row({ scripName: '' })]
    expect(heldSymbols(rs)).toEqual(['TCS', 'RELIANCE'])
    expect(symbolOf(row({ scripName: 'm&m' }))).toBe('M&M')
  })
})
