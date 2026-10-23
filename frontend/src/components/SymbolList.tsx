import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { percent, price, tone, volume } from '../lib/format'
import { useQuote } from '../lib/market'
import { Empty } from './ui'
import type { Company } from '../lib/types'
import { windowRange } from '../lib/virtual'

/**
 * A long list of symbols with live prices, rendering only the rows in view.
 *
 * Reports which symbols are visible (`onVisible`) so the caller can stream quotes for exactly those:
 * the feed subscribes a bounded number of instruments, and ticks for rows nobody can see are waste.
 */

export const ROW_HEIGHT = 44

interface Props {
  companies: readonly Company[]
  selected?: string | undefined
  stars: ReadonlySet<string>
  onSelect: (symbol: string) => void
  onToggleStar: (symbol: string) => void
  onVisible: (symbols: string[]) => void
  /** 'compact' is the dashboard side panel; 'table' adds the extra columns of the Watchlist page. */
  variant?: 'compact' | 'table'
  emptyText?: string
}

const Row = memo(function Row({
  company, position, total, selected, starred, onSelect, onToggleStar, variant,
}: {
  company: Company
  /** 1-based place in the WHOLE list: only a window of it is in the page, and a reader needs the real count. */
  position: number
  total: number
  selected: boolean
  starred: boolean
  onSelect: (symbol: string) => void
  onToggleStar: (symbol: string) => void
  variant: 'compact' | 'table'
}) {
  const quote = useQuote(company.symbol)
  const direction = tone(quote?.changePct)
  return (
    <div
      className={`srow ${variant} ${selected ? 'selected' : ''}`}
      style={{ height: ROW_HEIGHT }}
      role="listitem"
      aria-posinset={position}
      aria-setsize={total}
      aria-current={selected ? 'true' : undefined}
      data-symbol={company.symbol}
    >
      <button
        type="button"
        className={`star ${starred ? 'on' : ''}`}
        aria-label={starred ? `Remove ${company.symbol} from starred` : `Star ${company.symbol}`}
        aria-pressed={starred}
        onClick={() => onToggleStar(company.symbol)}
      >
        {starred ? '★' : '☆'}
      </button>
      <button type="button" className="sname" onClick={() => onSelect(company.symbol)}>
        <b>{company.symbol}</b>
        <small>{company.name ?? company.industry ?? ''}</small>
      </button>
      <span className="num">{price(quote?.ltp)}</span>
      <span className={`num ${direction}`}>{percent(quote?.changePct)}</span>
      {variant === 'table' && (
        <>
          <span className="num hide-sm">{price(quote?.open)}</span>
          <span className="num hide-sm">{price(quote?.high)}</span>
          <span className="num hide-sm">{price(quote?.low)}</span>
          <span className="num hide-sm">{volume(quote?.volume)}</span>
        </>
      )}
    </div>
  )
})

export function SymbolList({
  companies, selected, stars, onSelect, onToggleStar, onVisible, variant = 'compact', emptyText = 'No symbols match.',
}: Props) {
  const scroller = useRef<HTMLDivElement>(null)
  const [view, setView] = useState({ top: 0, height: 480 })

  useLayoutEffect(() => {
    const el = scroller.current
    if (!el) return
    const measure = () => setView((old) => (old.height === el.clientHeight ? old : { ...old, height: el.clientHeight || 480 }))
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  const { start, end } = windowRange(view.top, view.height, ROW_HEIGHT, companies.length)
  const rows = useMemo(() => companies.slice(start, end), [companies, start, end])

  // A new list (a search, a filter) starts from the top.
  useEffect(() => {
    if (scroller.current) scroller.current.scrollTop = 0
    setView((old) => ({ ...old, top: 0 }))
  }, [companies])

  // Tell the caller what is on screen. Only the strictly visible rows, not the overscan.
  const visibleKey = useMemo(() => {
    const first = Math.floor(view.top / ROW_HEIGHT)
    const last = Math.min(companies.length, first + Math.ceil(view.height / ROW_HEIGHT) + 1)
    return companies.slice(first, last).map((c) => c.symbol).join(',')
  }, [companies, view])
  useEffect(() => {
    onVisible(visibleKey ? visibleKey.split(',') : [])
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visibleKey])

  return (
    <div
      ref={scroller}
      className="slist"
      role="list"
      aria-label="Symbols"
      onScroll={(event) => {
        const top = event.currentTarget.scrollTop
        setView((old) => (Math.abs(old.top - top) < 1 ? old : { ...old, top }))
      }}
    >
      {companies.length === 0 && <Empty>{emptyText}</Empty>}
      <div style={{ height: companies.length * ROW_HEIGHT, position: 'relative' }}>
        <div style={{ position: 'absolute', top: start * ROW_HEIGHT, left: 0, right: 0 }}>
          {rows.map((company, offset) => (
            <Row
              key={company.symbol}
              company={company}
              position={start + offset + 1}
              total={companies.length}
              selected={company.symbol === selected}
              starred={stars.has(company.symbol)}
              onSelect={onSelect}
              onToggleStar={onToggleStar}
              variant={variant}
            />
          ))}
        </div>
      </div>
    </div>
  )
}

export function filterCompanies(companies: readonly Company[], query: string, only?: ReadonlySet<string>): Company[] {
  const q = query.trim().toLowerCase()
  return companies.filter(
    (c) => (!only || only.has(c.symbol)) && (q === '' || c.symbol.toLowerCase().includes(q) || (c.name ?? '').toLowerCase().includes(q)),
  )
}
