import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { Empty, Notice } from './ui'

const DRIVER = `(2003, "Can't connect to MySQL server on '127.0.0.1'")`

describe('Notice and Empty hide driver internals behind a disclosure', () => {
  it('shows a readable summary first and the raw payload only when asked', async () => {
    render(<Notice kind="error">Coverage unavailable: Market database unreachable: {DRIVER}</Notice>)
    const alert = screen.getByRole('alert')
    expect(alert).toHaveTextContent('Coverage unavailable: Market database unreachable. Check that MySQL is running.')
    expect(screen.getByText(DRIVER)).not.toBeVisible()
    await userEvent.click(screen.getByText('Technical details'))
    expect(screen.getByText(DRIVER)).toBeVisible()
  })

  it('does the same for an empty-state message such as a chart note', () => {
    render(<Empty>{`Stored history unavailable: Market database unreachable: ${DRIVER}`}</Empty>)
    expect(screen.getByText(/Stored history unavailable: Market database unreachable\./)).toBeInTheDocument()
    expect(screen.getByText('Technical details')).toBeInTheDocument()
  })

  it('renders ordinary messages and rich children untouched', () => {
    render(
      <Notice kind="warn">
        Not connected. <a href="/broker">Open the broker page</a>
      </Notice>,
    )
    expect(screen.getByRole('link', { name: 'Open the broker page' })).toBeInTheDocument()
    expect(screen.queryByText('Technical details')).not.toBeInTheDocument()
  })
})

describe('OfflineBanner', () => {
  it('appears only while the browser reports no network, and goes away when it returns', async () => {
    const { OfflineBanner } = await import('./OfflineBanner')
    const { act } = await import('@testing-library/react')
    const set = (value: boolean) => Object.defineProperty(navigator, 'onLine', { value, configurable: true })
    set(true)
    render(<OfflineBanner />)
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    act(() => { set(false); window.dispatchEvent(new Event('offline')) })
    expect(screen.getByRole('alert')).toHaveTextContent('You are offline')
    act(() => { set(true); window.dispatchEvent(new Event('online')) })
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })
})
