/**
 * The app session: the token issued by POST /api/auth/clerk, kept in sessionStorage.
 *
 * sessionStorage (not localStorage) on purpose: it is per-tab and dies with the tab, so a
 * bearer token is never left behind on disk after the window closes. Sessions also die when
 * the backend restarts (they are held in memory there), which the login page explains.
 */

const TOKEN_KEY = 'authToken'
const USER_KEY = 'authUser'

/** Why the user was sent back to sign in; shown as a banner on the login page ('signed-out' shows none). */
export type SignOutReason = 'session-expired' | 'backend-unreachable' | 'server-error' | 'signed-out'

export function getToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY)
  } catch {
    return null
  }
}

export function getUserName(): string {
  try {
    return sessionStorage.getItem(USER_KEY) ?? ''
  } catch {
    return ''
  }
}

export function setSession(token: string, userName: string): void {
  sessionStorage.setItem(TOKEN_KEY, token)
  sessionStorage.setItem(USER_KEY, userName)
}

export function clearSession(): void {
  try {
    sessionStorage.removeItem(TOKEN_KEY)
    sessionStorage.removeItem(USER_KEY)
  } catch {
    /* storage unavailable: nothing to clear */
  }
}

// A tiny pub/sub so any part of the app (the API client, the socket) can say "the session is
// gone" and the router reacts in one place, instead of each caller navigating on its own.
type Listener = (reason: SignOutReason) => void
const listeners = new Set<Listener>()

export function onSessionLost(listener: Listener): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export function sessionLost(reason: SignOutReason): void {
  clearSession()
  listeners.forEach((listener) => listener(reason))
}
