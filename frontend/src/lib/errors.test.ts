import { describe, expect, it } from 'vitest'
import { splitTechnical } from './errors'

const DRIVER =
  `(2003, "Can't connect to MySQL server on '127.0.0.1' ([WinError 10061] No connection could be made because the target machine actively refused it)")`

describe('splitTechnical', () => {
  it('moves a database driver payload behind a detail and keeps a readable summary', () => {
    const { summary, detail } = splitTechnical(`Could not read the company table: Market database unreachable (retrying shortly): ${DRIVER}`)
    expect(summary).toBe('Could not read the company table: Market database unreachable (retrying shortly). Check that MySQL is running.')
    expect(detail).toBe(DRIVER)
  })

  it('does not suggest MySQL for a non-database failure', () => {
    expect(splitTechnical(`Request failed: ${DRIVER}`).summary).toBe('Request failed.')
  })

  it('leaves ordinary messages alone', () => {
    for (const text of ['Connect the Sharekhan session first.', 'Stopped at TCS (HTTP 502).', 'Error 500: boom']) {
      expect(splitTechnical(text)).toEqual({ summary: text, detail: null })
    }
  })

  it('never turns a message that is only a payload into an empty summary', () => {
    expect(splitTechnical(DRIVER)).toEqual({ summary: DRIVER, detail: null })
  })
})
