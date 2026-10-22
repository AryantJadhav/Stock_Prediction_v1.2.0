/**
 * Backend messages are written for people, but a database or network failure can carry the driver's own
 * text, e.g.  Market database unreachable: (2003, "Can't connect to MySQL server on '127.0.0.1' ...").
 * That belongs behind a disclosure, not in the middle of a screen.
 */

// A pymysql error tuple: (errno, "message") at the end of a sentence.
const DRIVER_TAIL = /:?\s*(\(\d{3,5},\s*["'].*\))\s*$/s

export interface SplitMessage {
  summary: string
  detail: string | null
}

export function splitTechnical(text: string): SplitMessage {
  const match = DRIVER_TAIL.exec(text)
  if (!match || match.index === 0) return { summary: text, detail: null }
  const summary = text.slice(0, match.index).trim()
  const hint = /database/i.test(summary) ? ' Check that MySQL is running.' : ''
  return { summary: `${summary.replace(/[.:]$/, '')}.${hint}`, detail: match[1] ?? null }
}
