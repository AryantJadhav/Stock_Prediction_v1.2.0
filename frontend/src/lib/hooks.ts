import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, messageOf } from './api'
import { getUserName } from './session'
import type { Company } from './types'

/** Whether the tab is showing. Background tabs should not poll: a table refreshing every 15 s for hours is waste. */
export function usePageVisible(): boolean {
  const [visible, setVisible] = useState(() => !document.hidden)
  useEffect(() => {
    const on = () => setVisible(!document.hidden)
    document.addEventListener('visibilitychange', on)
    return () => document.removeEventListener('visibilitychange', on)
  }, [])
  return visible
}

export interface Polled<T> {
  data: T | null
  error: string | null
  /** True only until the FIRST result: later refreshes replace numbers in place, without flashing "Loading". */
  loading: boolean
  updatedAt: Date | null
  reload: () => void
}

/**
 * Load now, then every `everyMs` while the tab is visible and `enabled`. A failed refresh keeps the
 * previous data on screen and shows the error beside it.
 */
export function usePolled<T>(load: (signal: AbortSignal) => Promise<T>, everyMs: number, enabled = true): Polled<T> {
  const [state, setState] = useState<Omit<Polled<T>, 'reload'>>({ data: null, error: null, loading: true, updatedAt: null })
  const visible = usePageVisible()
  const loader = useRef(load)
  loader.current = load
  const [tick, setTick] = useState(0)

  useEffect(() => {
    if (!enabled) {
      setState({ data: null, error: null, loading: false, updatedAt: null })
      return
    }
    const controller = new AbortController()
    let alive = true
    const run = () =>
      loader
        .current(controller.signal)
        .then((data) => alive && setState({ data, error: null, loading: false, updatedAt: new Date() }))
        .catch((error: unknown) => {
          if (!alive || (error instanceof DOMException && error.name === 'AbortError')) return
          setState((old) => ({ ...old, error: messageOf(error), loading: false }))
        })
    setState((old) => (old.data === null ? { ...old, loading: true } : old))
    void run()
    // A hidden tab only loads once (above); it resumes on becoming visible.
    const timer = visible ? setInterval(() => void run(), everyMs) : undefined
    return () => {
      alive = false
      controller.abort()
      if (timer) clearInterval(timer)
    }
  }, [enabled, everyMs, visible, tick])

  return { ...state, reload: () => setTick((n) => n + 1) }
}

// ---- the tradable universe

let companyCache: Promise<Company[]> | null = null

export function loadCompanies(): Promise<Company[]> {
  companyCache ??= api<{ companies: Company[] }>('/api/companies')
    .then((body) => body.companies)
    .catch((error: unknown) => {
      companyCache = null // do not cache a failure
      throw error
    })
  return companyCache
}

export function resetCompanyCache(): void {
  companyCache = null
  coveredCache = null
}

// The stocks the decision layer covers (GET /api/prediction/symbols). `null` = the service cannot say,
// and the watchlist then shows the whole universe rather than nothing.
let coveredCache: Promise<string[] | null> | null = null

export function loadCovered(): Promise<string[] | null> {
  coveredCache ??= api<{ symbols: string[] | null }>('/api/prediction/symbols')
    .then((body) => {
      if (body.symbols == null || body.symbols.length === 0) coveredCache = null // ask again next time
      return body.symbols?.length ? body.symbols : null
    })
    .catch(() => {
      coveredCache = null
      return null
    })
  return coveredCache
}

/** The watchlist: only the stocks the models make predictions for (all of them if that list is unknown). */
export function useWatchlistCompanies(): { companies: Company[]; loading: boolean; error: string | null; covered: boolean } {
  const all = useCompanies()
  const [covered, setCovered] = useState<Set<string> | null | undefined>(undefined)
  useEffect(() => {
    let alive = true
    loadCovered().then((symbols) => alive && setCovered(symbols ? new Set(symbols) : null))
    return () => {
      alive = false
    }
  }, [])
  const companies = useMemo(
    () => (covered ? all.companies.filter((c) => covered.has(c.symbol)) : all.companies),
    [all.companies, covered],
  )
  return { companies, loading: all.loading || covered === undefined, error: all.error, covered: !!covered }
}

export function useCompanies(): { companies: Company[]; loading: boolean; error: string | null } {
  const [state, setState] = useState<{ companies: Company[]; loading: boolean; error: string | null }>({
    companies: [],
    loading: true,
    error: null,
  })
  useEffect(() => {
    let alive = true
    loadCompanies()
      .then((companies) => alive && setState({ companies, loading: false, error: null }))
      .catch((error: unknown) => alive && setState({ companies: [], loading: false, error: messageOf(error) }))
    return () => {
      alive = false
    }
  }, [])
  return state
}

// ---- starred symbols, per user, on this machine

const starsKey = () => `stockpulse.stars.${getUserName() || 'anon'}`

function readStars(): string[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(starsKey()) ?? '[]')
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : []
  } catch {
    return []
  }
}

export function useStars(): { stars: ReadonlySet<string>; toggle: (symbol: string) => void } {
  const [list, setList] = useState<string[]>(readStars)
  const toggle = useCallback((symbol: string) => {
    setList((old) => {
      const next = old.includes(symbol) ? old.filter((s) => s !== symbol) : [...old, symbol]
      try {
        localStorage.setItem(starsKey(), JSON.stringify(next))
      } catch {
        /* storage full or blocked: the toggle still works for this session */
      }
      return next
    })
  }, [])
  return { stars: new Set(list), toggle }
}

// ---- a value remembered between visits (a chosen timeframe), tolerating blocked storage

export function useStored<T extends string>(key: string, fallback: T, valid: readonly T[]): [T, (value: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const saved = localStorage.getItem(key)
      return saved && (valid as readonly string[]).includes(saved) ? (saved as T) : fallback
    } catch {
      return fallback
    }
  })
  const set = useCallback(
    (next: T) => {
      setValue(next)
      try {
        localStorage.setItem(key, next)
      } catch {
        /* not persisted; still applied */
      }
    },
    [key],
  )
  return [value, set]
}
