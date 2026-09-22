import { getToken, sessionLost } from './session'

/**
 * The backend answers every error with {"message", "status", "code"?}. `message` is written to be
 * shown to the user as-is ("set X", "reconnect Y"), so it is passed through untouched; `code` is
 * for the UI to branch on (e.g. broker_token_rejected).
 */
export class ApiError extends Error {
  readonly status: number
  readonly code: string | undefined

  constructor(status: number, message: string, code?: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

interface Options {
  method?: 'GET' | 'POST' | 'DELETE'
  body?: unknown
  signal?: AbortSignal
  /** Do not treat a 401 as "the app session ended" (used by the sign-in exchange itself). */
  anonymous?: boolean
}

async function readError(response: Response): Promise<ApiError> {
  const text = await response.text().catch(() => '')
  try {
    const parsed = JSON.parse(text) as { message?: unknown; code?: unknown }
    if (typeof parsed.message === 'string' && parsed.message) {
      return new ApiError(response.status, parsed.message, typeof parsed.code === 'string' ? parsed.code : undefined)
    }
  } catch {
    /* not JSON: fall through */
  }
  // A proxy or crashed server returns HTML or nothing; say what happened without dumping a page.
  const snippet = text.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 160)
  return new ApiError(response.status, snippet || `Request failed (HTTP ${response.status}).`)
}

export async function api<T>(path: string, options: Options = {}): Promise<T> {
  const headers: Record<string, string> = {}
  const token = getToken()
  if (token && !options.anonymous) headers['Authorization'] = `Bearer ${token}`
  let body: string | undefined
  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(options.body)
  }

  let response: Response
  try {
    const init: RequestInit = { method: options.method ?? 'GET', headers }
    if (body !== undefined) init.body = body
    if (options.signal) init.signal = options.signal
    response = await fetch(path, init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new ApiError(0, 'Could not reach the backend. Is it running?', 'backend_unreachable')
  }

  if (!response.ok) {
    const error = await readError(response)
    // 401 from the APP (not from the broker: those are 502 with a code) means the session is
    // gone -- almost always because the backend restarted, since sessions live in memory.
    if (response.status === 401 && !options.anonymous) sessionLost('session-expired')
    throw error
  }
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

/** For callers that show a failure inline: always a string, never throws. */
export function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof Error) return error.message
  return String(error)
}
