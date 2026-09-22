/**
 * Windowing for long lists. The universe is ~2,000 symbols; rendering every row would make the page
 * slow, and streaming quotes for every row would exceed what the feed can subscribe to. Only the rows
 * in view (plus a small overscan) are rendered -- and only those are streamed.
 */

export interface Range {
  /** First row to render. */
  start: number
  /** One past the last row to render. */
  end: number
}

export function windowRange(
  scrollTop: number,
  viewportHeight: number,
  rowHeight: number,
  count: number,
  overscan = 6,
): Range {
  if (count <= 0 || rowHeight <= 0) return { start: 0, end: 0 }
  const first = Math.floor(Math.max(0, scrollTop) / rowHeight)
  const visible = Math.ceil(Math.max(0, viewportHeight) / rowHeight)
  const start = Math.max(0, Math.min(count - 1, first) - overscan)
  const end = Math.min(count, first + visible + overscan)
  return { start, end: Math.max(start, end) }
}
