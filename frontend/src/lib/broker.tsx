import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { api } from './api'
import { usePageVisible } from './hooks'
import type { BrokerSession } from './types'

/**
 * The Sharekhan session as the whole app sees it. Loaded once on sign-in and refreshed every minute,
 * so the "time left today" reading does not go stale while the page sits open.
 *
 * Sharekhan tokens die at midnight IST, not after a fixed lifetime, and the backend restores a saved
 * one from the account after a restart. So when there is no live token this asks the backend to
 * RESTORE it before ever sending the user to log in again: asking for a new token when the old one is
 * good for hours is the thing to avoid.
 */

interface BrokerContext {
  session: BrokerSession | null
  loading: boolean
  refresh: () => Promise<void>
  /** True when a token is held and has not crossed midnight. */
  connected: boolean
}

const Context = createContext<BrokerContext | null>(null)
const POLL_MS = 60_000

export function isConnected(session: BrokerSession | null): boolean {
  return !!session && session.present && !session.expiredLikely
}

export function BrokerProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<BrokerSession | null>(null)
  const [loading, setLoading] = useState(true)
  const visible = usePageVisible()
  const alive = useRef(true)
  const restoring = useRef(false)

  const refresh = useCallback(async () => {
    try {
      let current = await api<BrokerSession>('/api/sharekhan/session')
      if (!isConnected(current) && !restoring.current) {
        restoring.current = true
        try {
          const restored = await api<{ session: BrokerSession }>('/api/sharekhan/restore', { method: 'POST' })
          current = restored.session
        } catch {
          /* nothing saved, or storage is off: the session status above is still the truth */
        } finally {
          restoring.current = false
        }
      }
      if (alive.current) setSession(current)
    } catch {
      /* transient: keep the last known state rather than flashing "disconnected" */
    } finally {
      if (alive.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])

  useEffect(() => {
    if (!visible) return
    void refresh()
    const timer = setInterval(() => void refresh(), POLL_MS)
    return () => clearInterval(timer)
  }, [refresh, visible])

  const value = useMemo(() => ({ session, loading, refresh, connected: isConnected(session) }), [session, loading, refresh])
  return <Context.Provider value={value}>{children}</Context.Provider>
}

export function useBroker(): BrokerContext {
  const context = useContext(Context)
  if (!context) throw new Error('useBroker must be used inside <BrokerProvider>')
  return context
}
