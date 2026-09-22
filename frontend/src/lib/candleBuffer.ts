import type { Candle } from './types'

/**
 * How a candle was folded into the series, which decides how to draw it:
 *   append       a newer bar than any held         -> chart.update(candle)
 *   update-last  the bar still forming              -> chart.update(candle)
 *   rewrite      an OLDER bar changed or arrived    -> chart.setData(all)
 *
 * The chart library's update() refuses anything older than its newest bar, so an older bar has to
 * go through setData. That case is real, not theoretical: when a burst of ticks conflates across a
 * bar boundary the server delivers the finished bar and the new one together, in either order.
 */
export type ApplyResult = 'append' | 'update-last' | 'rewrite'

export class CandleBuffer {
  private bars: Candle[] = []

  setAll(candles: readonly Candle[]): void {
    const byTime = new Map<number, Candle>()
    for (const candle of candles) byTime.set(candle.time, candle) // a later duplicate wins
    this.bars = [...byTime.values()].sort((a, b) => a.time - b.time)
  }

  all(): readonly Candle[] {
    return this.bars
  }

  get last(): Candle | undefined {
    return this.bars[this.bars.length - 1]
  }

  get size(): number {
    return this.bars.length
  }

  clear(): void {
    this.bars = []
  }

  apply(candle: Candle): ApplyResult {
    const last = this.last
    if (last === undefined || candle.time > last.time) {
      this.bars.push(candle)
      return 'append'
    }
    if (candle.time === last.time) {
      this.bars[this.bars.length - 1] = candle
      return 'update-last'
    }
    // Older than the newest bar: replace it in place, or slot it in order.
    let low = 0
    let high = this.bars.length - 1
    while (low <= high) {
      const mid = (low + high) >> 1
      const at = this.bars[mid]
      if (at === undefined) break
      if (at.time === candle.time) {
        this.bars[mid] = candle
        return 'rewrite'
      }
      if (at.time < candle.time) low = mid + 1
      else high = mid - 1
    }
    this.bars.splice(low, 0, candle)
    return 'rewrite'
  }
}
