/** Number formatting. Indian digit grouping throughout (12,34,567), as in the broker's own statements. */

const LOCALE = 'en-IN'

const money = new Intl.NumberFormat(LOCALE, { minimumFractionDigits: 2, maximumFractionDigits: 2 })
const whole = new Intl.NumberFormat(LOCALE, { maximumFractionDigits: 0 })
const compact = new Intl.NumberFormat(LOCALE, { notation: 'compact', maximumFractionDigits: 2 })

export const DASH = '–'

/** A missing value is a dash, NEVER a zero: a price of 0 looks real, an empty cell does not. */
export function isNum(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

export function price(value: number | null | undefined): string {
  return isNum(value) ? money.format(value) : DASH
}

export function integer(value: number | null | undefined): string {
  return isNum(value) ? whole.format(value) : DASH
}

/** Large volumes in lakhs and crores ("2.5L", "1.2Cr") so they stay readable in a narrow cell. */
export function volume(value: number | null | undefined): string {
  if (!isNum(value)) return DASH
  return Math.abs(value) >= 1e5 ? compact.format(value) : whole.format(value)
}

export function signed(value: number | null | undefined, digits = 2): string {
  if (!isNum(value)) return DASH
  const text = new Intl.NumberFormat(LOCALE, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(
    Math.abs(value),
  )
  return `${value > 0 ? '+' : value < 0 ? '−' : ''}${text}`
}

export function percent(value: number | null | undefined, digits = 2): string {
  return isNum(value) ? `${signed(value, digits)}%` : DASH
}

/** 'up' | 'down' | 'flat' for colouring; unknown is flat, never green or red. */
export function tone(value: number | null | undefined): 'up' | 'down' | 'flat' {
  if (!isNum(value) || value === 0) return 'flat'
  return value > 0 ? 'up' : 'down'
}

/** "3h 25m" from a minute count. */
export function duration(minutes: number): string {
  if (!isNum(minutes) || minutes <= 0) return '0m'
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return h > 0 ? `${h}h ${m}m` : `${m}m`
}

/** Sharekhan's "09/09/2026 14:05:12" (day first) -> "14:05:12". Anything else is returned untouched. */
export function clockTime(stamp: string | null | undefined): string {
  if (!stamp) return DASH
  const match = /\b(\d{2}:\d{2}:\d{2})\b/.exec(stamp)
  return match?.[1] ?? stamp
}

/** Parse a number out of broker JSON, which mixes numbers and "1,234.50" strings. */
export function toNumber(value: unknown): number | null {
  if (isNum(value)) return value
  if (typeof value !== 'string') return null
  const cleaned = value.replace(/,/g, '').trim()
  if (cleaned === '') return null
  const parsed = Number(cleaned)
  return Number.isFinite(parsed) ? parsed : null
}
