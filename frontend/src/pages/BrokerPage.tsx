import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { Notice, Panel } from '../components/ui'
import { api, messageOf } from '../lib/api'
import { useBroker } from '../lib/broker'
import type { BrokerSession, CredentialSummary, StorageStatus } from '../lib/types'

/**
 * Connect to Sharekhan. Sharekhan access tokens expire at midnight IST, so this is a daily step:
 *   1. (once) your customer id      2. (once) API key + secret
 *   3. open Sharekhan's login and paste back the redirect URL
 *
 * The secret key is WRITE-ONLY here. It is sent to the backend and never sent back, so this page can
 * say "saved" but cannot show it -- a key that can place trades has no business round-tripping
 * through the browser. Leaving the field blank keeps the stored one.
 */

interface Message {
  kind: 'ok' | 'error' | 'info'
  text: string
}

function Section({ step, title, hint, children }: { step: string; title: string; hint: ReactNode; children: ReactNode }) {
  return (
    <Panel className="broker-step">
      <div className="step">{step}</div>
      <h2>{title}</h2>
      <p className="hint">{hint}</p>
      {children}
    </Panel>
  )
}

function Field({ id, label, ...props }: { id: string; label: string } & React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <label className="field" htmlFor={id}>
      <span>{label}</span>
      <input id={id} autoComplete="off" spellCheck={false} {...props} />
    </label>
  )
}

function Result({ message }: { message: Message | null }) {
  if (!message) return null
  return <Notice kind={message.kind === 'ok' ? 'ok' : message.kind === 'error' ? 'error' : 'info'}>{message.text}</Notice>
}

export function BrokerPage() {
  const navigate = useNavigate()
  const { session, refresh } = useBroker()
  const [storage, setStorage] = useState<StorageStatus | null>(null)
  const [saved, setSaved] = useState<CredentialSummary | null>(null)
  const [second, setSecond] = useState<BrokerSession | null>(null)

  const [customerId, setCustomerId] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [secretKey, setSecretKey] = useState('')
  const [requestToken, setRequestToken] = useState('')
  const [apiKey2, setApiKey2] = useState('')
  const [secretKey2, setSecretKey2] = useState('')
  const [requestToken2, setRequestToken2] = useState('')

  const [customerMsg, setCustomerMsg] = useState<Message | null>(null)
  const [keysMsg, setKeysMsg] = useState<Message | null>(null)
  const [connectMsg, setConnectMsg] = useState<Message | null>(null)
  const [keys2Msg, setKeys2Msg] = useState<Message | null>(null)
  const [connect2Msg, setConnect2Msg] = useState<Message | null>(null)
  const [busy, setBusy] = useState<string | null>(null)

  const load = useCallback(async () => {
    const [store, summary, sec] = await Promise.allSettled([
      api<StorageStatus>('/api/broker/storage-status', { anonymous: true }),
      api<CredentialSummary>('/api/broker/credentials'),
      api<BrokerSession>('/api/sharekhan/secondary/status'),
    ])
    if (store.status === 'fulfilled') setStorage(store.value)
    if (sec.status === 'fulfilled') setSecond(sec.value)
    if (summary.status === 'fulfilled') {
      setSaved(summary.value)
      // Prefill what is on file so a returning user does not retype it. The secret is never prefilled.
      setCustomerId((old) => old || summary.value.customerId || '')
      setApiKey((old) => old || summary.value.apiKey || '')
    }
  }, [])

  useEffect(() => {
    void load()
    const timer = setInterval(() => {
      void load()
      void refresh()
    }, 30_000)
    return () => clearInterval(timer)
  }, [load, refresh])

  /** Run one action with a busy flag and report success or the backend's own explanation. */
  const run = async (name: string, set: (m: Message) => void, action: () => Promise<string>) => {
    setBusy(name)
    try {
      set({ kind: 'ok', text: await action() })
    } catch (error) {
      set({ kind: 'error', text: messageOf(error) })
    } finally {
      setBusy(null)
    }
  }

  const saveCustomer = (event: FormEvent) => {
    event.preventDefault()
    const value = customerId.trim()
    if (!value) return setCustomerMsg({ kind: 'error', text: 'Enter your Sharekhan customer id first.' })
    void run('customer', setCustomerMsg, async () => {
      // Saved to the account (survives restarts, follows you to any machine) AND applied to the
      // running session (holdings work at once, without reconnecting).
      const [stored, applied] = await Promise.allSettled([
        api('/api/broker/customer-id', { method: 'POST', body: { customerId: value } }),
        api('/api/sharekhan/customer-id', { method: 'POST', body: { customerId: value } }),
      ])
      if (applied.status === 'rejected') throw applied.reason
      await load()
      await refresh()
      return stored.status === 'fulfilled'
        ? 'Saved to your account. It will fill in automatically next time.'
        : `Applied for this session, but could not be saved to your account: ${messageOf(stored.reason)}`
    })
  }

  const saveKeys = (event: FormEvent) => {
    event.preventDefault()
    const key = apiKey.trim()
    if (!key) return setKeysMsg({ kind: 'error', text: 'Enter the API key.' })
    const secret = secretKey.trim()
    void run('keys', setKeysMsg, async () => {
      const body = { apiKey: key, ...(secret ? { secretKey: secret } : {}) }
      await api('/api/sharekhan/configure', { method: 'POST', body })
      const persisted = await api<CredentialSummary>('/api/broker/credentials', {
        method: 'POST',
        body: { ...body, ...(customerId.trim() ? { customerId: customerId.trim() } : {}) },
      }).catch((error: unknown) => error)
      setSecretKey('') // never keep a secret in the page once it has been sent
      await load()
      await refresh()
      return persisted instanceof Error
        ? `Ready for this session, but not saved to your account: ${persisted.message}`
        : 'Saved and encrypted on your account.'
    })
  }

  const openLogin = (secondary: boolean) =>
    void run(secondary ? 'login2' : 'login', secondary ? setConnect2Msg : setConnectMsg, async () => {
      const { url } = await api<{ url: string }>(`/api/sharekhan${secondary ? '/secondary' : ''}/login-url`)
      window.open(url, '_blank', 'noopener,noreferrer')
      return 'Sharekhan\'s login opened in a new tab. After signing in, copy the address of the page you land on and paste it below.'
    })

  const connect = (secondary: boolean) => {
    const token = (secondary ? requestToken2 : requestToken).trim()
    const set = secondary ? setConnect2Msg : setConnectMsg
    if (!token) return set({ kind: 'error', text: 'Paste the redirect URL (or just the RequestToken) first.' })
    void run(secondary ? 'connect2' : 'connect', set, async () => {
      // The token goes in a JSON body: it is base64 and often contains '+', which a query string
      // would turn into a space and silently corrupt.
      const result = await api<{ connected: boolean; tokenSaved: boolean }>(
        `/api/sharekhan${secondary ? '/secondary' : ''}/connect`,
        { method: 'POST', body: { requestToken: token } },
      )
      ;(secondary ? setRequestToken2 : setRequestToken)('')
      await load()
      await refresh()
      return result.tokenSaved
        ? 'Connected. The token is saved to your account and will be restored after a restart.'
        : 'Connected for now, but the token could not be saved to your account, so a restart will need a new login.'
    })
  }

  const saveSecond = (event: FormEvent) => {
    event.preventDefault()
    const key = apiKey2.trim()
    if (!key) return setKeys2Msg({ kind: 'error', text: 'Enter the second API key.' })
    const secret = secretKey2.trim()
    void run('keys2', setKeys2Msg, async () => {
      const body = { apiKey: key, ...(secret ? { secretKey: secret } : {}) }
      await api('/api/sharekhan/secondary/configure', { method: 'POST', body })
      const persisted = await api('/api/broker/secondary', { method: 'POST', body }).catch((error: unknown) => error)
      setSecretKey2('')
      await load()
      return persisted instanceof Error
        ? `Ready for this session, but not saved: ${persisted.message}`
        : 'Second credentials saved and encrypted.'
    })
  }

  const cloud = storage && storage.supabaseConfigured && storage.encryptionConfigured

  return (
    <div className="broker-page">
      <header className="page-head">
        <div>
          <h1>Broker connection</h1>
          <p className="hint">Sharekhan Trade API · tokens expire at 11:59 PM IST every day</p>
        </div>
        <button type="button" className="btn ghost" onClick={() => navigate('/')}>
          Back to app
        </button>
      </header>

      <Panel title="Session status" className="status-card">
        <Notice kind={session?.present && !session.expiredLikely ? 'ok' : 'warn'}>{session?.detail ?? 'Checking…'}</Notice>
        <Notice kind={cloud ? 'ok' : storage ? 'error' : 'info'}>
          {!storage
            ? 'Checking cloud storage…'
            : cloud
              ? 'Cloud storage active — credentials are saved to your account and encrypted.'
              : `Cloud storage OFF (database ${storage.supabaseConfigured ? 'ok' : 'missing'}, encryption ${storage.encryptionConfigured ? 'ok' : 'missing'}). Credentials will not persist across restarts.`}
        </Notice>
      </Panel>

      <Section step="STEP 1" title="Customer ID" hint="Your Sharekhan login ID, the number you sign in with. Holdings, positions and funds all need it; the API key alone is not enough.">
        <form onSubmit={saveCustomer}>
          <Field id="customerId" label="Customer ID" inputMode="numeric" placeholder="e.g. 1234567" value={customerId} onChange={(e) => setCustomerId(e.target.value)} />
          <button type="submit" className="btn secondary" disabled={busy !== null}>Save customer ID</button>
          <Result message={customerMsg} />
        </form>
      </Section>

      <Section step="STEP 2" title="API credentials" hint="From your Sharekhan developer portal. The secret key is encrypted before it is stored and is never sent back to this page.">
        <form onSubmit={saveKeys}>
          <Field id="apiKey" label="API key" value={apiKey} onChange={(e) => setApiKey(e.target.value)} />
          <Field
            id="secretKey"
            label="Secret key"
            type="password"
            value={secretKey}
            placeholder={saved?.hasSecret ? '••••••••  saved — leave blank to keep it' : 'Secret key (32 characters)'}
            onChange={(e) => setSecretKey(e.target.value)}
          />
          <button type="submit" className="btn secondary" disabled={busy !== null}>Save credentials</button>
          <Result message={keysMsg} />
        </form>
      </Section>

      <Section step="STEP 3" title="Generate token" hint={<>Opens Sharekhan's login page. After signing in you land on a URL containing <code>RequestToken=…</code> — copy that whole address, or just the token, and paste it below.</>}>
        <button type="button" className="btn" disabled={busy !== null} onClick={() => openLogin(false)}>Open Sharekhan login</button>
        <Field id="token" label="Request token (or the full redirect URL)" placeholder="Paste request token or redirect URL" value={requestToken} onChange={(e) => setRequestToken(e.target.value)} />
        <button type="button" className="btn" disabled={busy !== null} onClick={() => connect(false)}>
          {busy === 'connect' ? 'Connecting…' : 'Connect'}
        </button>
        <Result message={connectMsg} />
      </Section>

      <Section step="OPTIONAL" title="Second API key" hint="Only needed if one connection runs out of subscription slots (about 1,000 per key). When set, BSE instruments stream on this second session and NSE stays on the first. Leave blank to run everything on one key.">
        <p className="hint">{second?.present && !second.expiredLikely ? 'Second session connected.' : second?.configured ? 'Second key set, not connected.' : 'Not configured.'}</p>
        <form onSubmit={saveSecond}>
          <Field id="apiKey2" label="API key (secondary)" value={apiKey2} onChange={(e) => setApiKey2(e.target.value)} />
          <Field id="secretKey2" label="Secret key (secondary)" type="password" value={secretKey2} onChange={(e) => setSecretKey2(e.target.value)} />
          <button type="submit" className="btn secondary" disabled={busy !== null}>Save second credentials</button>
          <Result message={keys2Msg} />
        </form>
        <button type="button" className="btn" disabled={busy !== null} onClick={() => openLogin(true)}>Open Sharekhan login (secondary)</button>
        <Field id="token2" label="Request token (or the full redirect URL)" placeholder="Paste request token or redirect URL" value={requestToken2} onChange={(e) => setRequestToken2(e.target.value)} />
        <button type="button" className="btn" disabled={busy !== null} onClick={() => connect(true)}>Connect second session</button>
        <Result message={connect2Msg} />
      </Section>
    </div>
  )
}
