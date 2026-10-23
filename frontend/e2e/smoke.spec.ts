import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'
import { DRIVER, mockBackend, signIn, type Options } from './support'

async function open(page: Page, path: string, options: Options = {}): Promise<void> {
  await mockBackend(page, options)
  await signIn(page)
  await page.goto(path)
  await expect(page.getByRole('navigation', { name: 'Sections' })).toBeVisible()
}

const PAGES = [
  { path: '/', tab: 'Dashboard', ready: (page: Page) => expect(page.getByRole('heading', { name: 'RELIANCE' })).toBeVisible() },
  { path: '/watchlist', tab: 'Watchlist', ready: (page: Page) => expect(page.getByPlaceholder('Search symbol or name')).toBeVisible() },
  { path: '/holdings', tab: 'Holdings', ready: (page: Page) => expect(page.getByText('RELIANCE').first()).toBeVisible() },
  { path: '/positions', tab: 'Positions', ready: (page: Page) => expect(page.getByText('INFY').first()).toBeVisible() },
  { path: '/pnl', tab: 'Live P&L', ready: (page: Page) => expect(page.getByRole('region', { name: 'Paper account' })).toBeVisible() },
  { path: '/data', tab: 'Data', ready: (page: Page) => expect(page.getByRole('heading', { name: 'Data', level: 1 })).toBeVisible() },
  { path: '/broker', tab: 'Broker connection', ready: (page: Page) => expect(page.getByRole('heading', { name: 'Broker connection' })).toBeVisible() },
]

test('a signed-out visitor is sent to the login page and sees no app', async ({ page }) => {
  await mockBackend(page)
  await page.goto('/holdings')
  await expect(page).toHaveURL(/\/login/)
  await expect(page.getByRole('navigation', { name: 'Sections' })).toHaveCount(0)
})

test('the dashboard draws a chart from the live socket', async ({ page }) => {
  await open(page, '/')
  await expect(page).toHaveTitle('Dashboard · StockPulse')
  await expect(page.locator('.chart-panel canvas').first()).toBeVisible()
  await expect(page.getByRole('button', { name: 'Demat connected' })).toBeVisible()
})

for (const entry of PAGES) {
  test(`${entry.tab} loads with its content, a title and no horizontal overflow`, async ({ page }) => {
    await open(page, entry.path)
    await entry.ready(page)
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    expect(overflow).toBeLessThanOrEqual(0)
    await expect(page).toHaveTitle(/ · StockPulse$/)
  })

  test(`${entry.tab} has no serious or critical accessibility violations`, async ({ page }) => {
    await open(page, entry.path)
    await entry.ready(page)
    const results = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()
    const bad = results.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical')
    expect(bad.map((v) => `${v.id}: ${v.nodes.slice(0, 3).map((n) => n.target.join(' ')).join(' | ')}`)).toEqual([])
  })
}

test('every tab can be reached from the header, and focus follows to the new page', async ({ page }) => {
  await open(page, '/')
  for (const name of ['Watchlist', 'Holdings', 'Positions', 'Live P&L', 'Data', 'Dashboard']) {
    await page.getByRole('link', { name, exact: true }).click()
    await expect(page).toHaveTitle(`${name} · StockPulse`)
    await expect(page.getByRole('main')).toBeFocused()
    await expect(page.getByRole('link', { name, exact: true })).toHaveAttribute('aria-current', 'page')
  }
})

test('the skip link is the first thing a keyboard user reaches and it jumps to the content', async ({ page }) => {
  await open(page, '/holdings')
  await page.keyboard.press('Tab')
  const skip = page.getByRole('link', { name: 'Skip to content' })
  await expect(skip).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL(/#main$/)
})

test('holdings and positions show the broker rows', async ({ page }) => {
  await open(page, '/holdings')
  await expect(page.getByText('RELIANCE').first()).toBeVisible()
  await expect(page.getByText('TCS').first()).toBeVisible()
  await page.getByRole('link', { name: 'Positions', exact: true }).click()
  await expect(page.getByText('INFY').first()).toBeVisible()
})

test('without a broker there is ONE connect button on the dashboard, and it leads to the broker page', async ({ page }) => {
  await open(page, '/', { brokerConnected: false })
  await expect(page.getByRole('heading', { name: 'Connect your trading account' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Connect broker' })).toHaveCount(0)
  await page.getByRole('button', { name: 'Connect trading account' }).click()
  await expect(page).toHaveURL(/\/broker$/)
})

test('a database outage reads as a sentence, with the driver text behind a disclosure', async ({ page }) => {
  await open(page, '/', { databaseDown: true })
  await expect(page.getByText('Check that MySQL is running.').first()).toBeVisible()
  await expect(page.getByText(DRIVER).first()).toBeHidden()
  await page.getByText('Technical details').first().click()
  await expect(page.getByText(DRIVER).first()).toBeVisible()
})

test('losing the network shows an offline banner that clears when it returns', async ({ page, context }) => {
  await open(page, '/')
  await context.setOffline(true)
  await expect(page.getByRole('alert').filter({ hasText: 'You are offline' })).toBeVisible()
  await context.setOffline(false)
  await expect(page.getByText('You are offline')).toHaveCount(0)
})

test('signing out returns to the login page', async ({ page }) => {
  await open(page, '/')
  await page.getByRole('button', { name: 'Sign out' }).click()
  await expect(page).toHaveURL(/\/login/)
})
