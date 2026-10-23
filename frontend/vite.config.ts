import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// The backend serves the BUILT app on http://localhost:8081 (the origin Clerk allows).
// `npm run dev` runs on 5173 instead and proxies API + WebSocket to the backend; Clerk will
// only initialise there if http://localhost:5173 is added as an allowed origin in its dashboard.
const BACKEND = 'http://127.0.0.1:8081'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: BACKEND, changeOrigin: false },
      '/ws': { target: BACKEND.replace('http', 'ws'), ws: true, changeOrigin: false },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
    // The Clerk chunk (~2 MB) is only downloaded by the sign-in page, so the warning is expected.
    chunkSizeWarningLimit: 2200,
    rollupOptions: {
      output: {
        // Separate downloads: the chart library, and Clerk (only the sign-in page needs it).
        manualChunks(id: string) {
          if (id.includes('node_modules/lightweight-charts')) return 'charts'
          if (id.includes('node_modules/@clerk')) return 'clerk'
          return undefined
        },
      },
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    globals: false,
    css: false,
    restoreMocks: true,
    // e2e/ is Playwright's: it runs in a real browser via `npm run e2e`.
    exclude: ['e2e/**', 'node_modules/**', 'dist/**'],
  },
})
