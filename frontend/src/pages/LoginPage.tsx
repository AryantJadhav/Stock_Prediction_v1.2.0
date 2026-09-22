import { ClerkProvider, SignIn, useClerk, useSession, useUser } from '@clerk/react'
import { ui } from '@clerk/ui'
import { dark } from '@clerk/ui/themes'
import { useEffect, useRef, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { api, messageOf } from '../lib/api'
import { setSession, type SignOutReason } from '../lib/session'

/**
 * Sign-in. Clerk owns identity (accounts, passwords, resets, MFA). Once Clerk confirms who the user
 * is, its short-lived token (about a minute) is exchanged at /api/auth/clerk for a normal 12-hour
 * app session, so nothing else in the app needs to know Clerk exists.
 *
 * This file is loaded lazily, so the Clerk code is only downloaded on this page.
 *
 * Look: a dark, near-black gateway screen with a warm ember glow in one corner and a centered card
 * -- distinct from the cool blue used once inside the app, the way a splash/sign-in screen often is.
 * `appearance` below reskins Clerk's own widget (colors, and a small round badge above its heading)
 * to match; Clerk still owns everything inside the card itself (which providers show, field layout,
 * the "sign up instead" link) -- nothing here reaches into its DOM.
 */

// A small round badge, inline so no image asset is needed. Handed to Clerk as `options.logoImageUrl`,
// which it renders above its own "Sign in" heading -- this is the one piece of Clerk's card this page
// can place without touching its internals.
const BADGE = `data:image/svg+xml,${encodeURIComponent(
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">` +
    `<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">` +
    `<stop offset="0" stop-color="#ff8a5b"/><stop offset="1" stop-color="#c62839"/>` +
    `</linearGradient></defs>` +
    `<circle cx="32" cy="32" r="32" fill="url(#g)"/>` +
    `<path d="M9 33h11l5-16 8 29 6-23 5 10h10" fill="none" stroke="#fff7f5" stroke-width="4.5" ` +
    `stroke-linecap="round" stroke-linejoin="round"/>` +
    `</svg>`,
)}`

const CLERK_APPEARANCE = {
  theme: dark,
  variables: {
    colorPrimary: '#e0473e',
    colorPrimaryForeground: '#fff7f5',
    colorBackground: '#15100f',
    colorForeground: '#f5ece8',
    colorMuted: '#241a19',
    colorMutedForeground: '#a98f8c',
    colorInput: '#1c1414',
    colorInputForeground: '#f5ece8',
    colorNeutral: '#ffffff',
    colorBorder: '#3a2624',
    colorDanger: '#fb7185',
    borderRadius: '10px',
  },
  options: { logoImageUrl: BADGE, logoPlacement: 'inside' },
} as const

const REASONS: Record<Exclude<SignOutReason, 'signed-out'>, { bad: boolean; title: string; body: string }> = {
  'session-expired': {
    bad: false,
    title: 'Your session ended.',
    body: 'The backend restarted, which signs everyone out — sessions are held in memory, not on disk. Signing in again is all that is needed.',
  },
  'backend-unreachable': {
    bad: true,
    title: 'The backend is not responding.',
    body: 'It has probably stopped. Start it again with start.ps1, then sign in.',
  },
  'server-error': {
    bad: true,
    title: 'The backend returned an error while checking your session.',
    body: 'Its console output will say why.',
  },
}

function Reason() {
  const [params] = useSearchParams()
  const reason = params.get('reason') as SignOutReason | null
  const found = reason && reason !== 'signed-out' ? REASONS[reason] : undefined
  if (!found) return null
  return (
    <p className={`notice ${found.bad ? 'error' : 'warn'} centered`} role="alert">
      <b>{found.title}</b> {found.body}
    </p>
  )
}

/** Fixed top-left wordmark, present through every phase below (loading, Clerk's own card, the
 * "already signed in" card) -- the one constant on an otherwise-changing page. */
function TopMark() {
  return (
    <div className="login-topmark">
      <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
        <path d="M1 8h3l1.3-4L8 13l1.7-6L11 8h4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <b>StockPulse</b>
    </div>
  )
}

function ClerkFlow() {
  const navigate = useNavigate()
  const clerk = useClerk()
  const { isLoaded, isSignedIn, user } = useUser()
  const { session } = useSession()
  const [phase, setPhase] = useState<'signin' | 'continue' | 'busy'>('signin')
  const [error, setError] = useState<string | null>(null)
  // Was the user ALREADY signed in with Clerk when this page opened? If so, offer "Continue" rather
  // than signing them straight back in -- otherwise "Sign out" in the app would bounce right back.
  const arrivedSignedIn = useRef<boolean | null>(null)

  const exchange = async () => {
    if (!session) return
    setPhase('busy')
    setError(null)
    try {
      const token = await session.getToken()
      const displayName = user?.fullName || user?.username || user?.primaryEmailAddress?.emailAddress || user?.id || ''
      const result = await api<{ token: string; username: string }>('/api/auth/clerk', {
        method: 'POST',
        anonymous: true,
        body: { token, displayName, email: user?.primaryEmailAddress?.emailAddress ?? null },
      })
      setSession(result.token, result.username)
      navigate('/', { replace: true })
    } catch (failure) {
      setError(messageOf(failure))
      setPhase('continue')
    }
  }

  useEffect(() => {
    if (!isLoaded) return
    if (arrivedSignedIn.current === null) {
      arrivedSignedIn.current = !!isSignedIn
      if (isSignedIn) setPhase('continue')
    } else if (isSignedIn && arrivedSignedIn.current === false && session && phase === 'signin') {
      void exchange()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isLoaded, isSignedIn, session])

  if (!isLoaded) return <p className="status-line">Loading sign-in…</p>

  if (phase === 'busy') return <p className="status-line ok">Signing you in…</p>

  // Signed in with Clerk. <SignIn> must NOT render in this state: it notices the existing session
  // and redirects to Clerk's own hosted page, taking the user out of the app. (A first render can
  // reach here before the effect above has moved `phase`, so decide from `isSignedIn` directly.)
  if (isSignedIn) {
    const fresh = arrivedSignedIn.current === false // they just signed in on this page: exchange is under way
    if (fresh) return <p className="status-line ok">Signing you in…</p>
    const name = user?.fullName || user?.username || user?.primaryEmailAddress?.emailAddress || ''
    return (
      <div className="panel continue">
        <p className="who">Signed in with Clerk as <b>{name}</b></p>
        {error && <p className="notice error" role="alert">{error}</p>}
        <div className="row">
          <button type="button" className="btn primary" onClick={() => void exchange()}>Continue</button>
          <button
            type="button"
            className="btn ghost"
            onClick={async () => {
              await clerk.signOut()
              arrivedSignedIn.current = false
              setError(null)
              setPhase('signin')
            }}
          >
            Use another account
          </button>
        </div>
      </div>
    )
  }

  // Clerk's steps live under /login/... ; after a fresh sign-in it would otherwise redirect to its
  // instance home page, so keep it on this page (the effect above then exchanges the token).
  const here = `${window.location.origin}/login`
  return <SignIn routing="path" path="/login" fallbackRedirectUrl={here} signUpFallbackRedirectUrl={here} />
}

export default function LoginPage() {
  const [key, setKey] = useState<string | null>(null)
  const [failure, setFailure] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    // The publishable key comes from the backend, so it and the issuer the backend verifies against
    // are configured in one place. (It is public by design; it only identifies the Clerk instance.)
    api<{ clerkPublishableKey: string }>('/api/config', { anonymous: true })
      .then((config) => alive && setKey(config.clerkPublishableKey))
      .catch((error: unknown) => alive && setFailure(messageOf(error)))
    return () => {
      alive = false
    }
  }, [])

  return (
    <main className="login">
      <div className="ember" aria-hidden="true" />
      <TopMark />
      <div className="shell">
        <Reason />
        {failure ? (
          <p className="notice error centered" role="alert">
            Could not start sign-in: {failure}
          </p>
        ) : key ? (
          <ClerkProvider publishableKey={key} ui={ui} appearance={CLERK_APPEARANCE}>
            <ClerkFlow />
          </ClerkProvider>
        ) : (
          <p className="status-line">Loading sign-in…</p>
        )}
      </div>
    </main>
  )
}
