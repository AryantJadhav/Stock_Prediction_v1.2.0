import { defineConfig } from '@playwright/test'

/**
 * Browser-driven smoke tests. They run against the BUILT app served by `vite preview`, with the backend
 * and the live socket replaced by in-test fixtures (see e2e/support.ts), so they need neither MySQL,
 * Sharekhan nor Clerk. They use the Chrome already installed on the machine instead of downloading one.
 */
export default defineConfig({
  testDir: './e2e',
  timeout: 30_000,
  expect: { timeout: 7_000 },
  fullyParallel: true,
  retries: 0,
  reporter: [['list']],
  use: { baseURL: 'http://127.0.0.1:4173', channel: 'chrome', trace: 'retain-on-failure' },
  webServer: {
    command: 'npm run build && npx vite preview --host 127.0.0.1 --port 4173 --strictPort',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: true,
    timeout: 120_000,
  },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 900 } } },
    { name: 'phone', use: { viewport: { width: 375, height: 812 }, isMobile: true, hasTouch: true } },
  ],
})
