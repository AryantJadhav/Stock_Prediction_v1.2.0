# StockPulse UI

React 19 + TypeScript + Vite. It is built into `dist/`, which the Python backend serves on
**http://localhost:8081** (the origin Clerk allows). Live data arrives over one WebSocket (`/ws/market`);
nothing polls prices.

## Run

```powershell
..\start.ps1                 # builds the UI if it is missing or stale, starts the backend, opens the app
npm run build                # typecheck + production build into dist/
npm run watch                # rebuild on every save (the backend serves dist/ uncached)
npm test                     # unit/component tests (Vitest + Testing Library)
npm run lint                 # oxlint with the jsx-a11y and react rules; warnings fail the run
npm run e2e                  # browser smoke tests (Playwright, your installed Chrome) on desktop + phone,
                             #   including an axe accessibility scan of every page; the backend and live
                             #   socket are fixtures (e2e/support.ts), so no MySQL, Sharekhan or Clerk needed
npm run check                # lint + typecheck + unit tests, the pre-commit gate
npm run dev                  # Vite dev server on :5173, proxying /api and /ws to :8081
                             #   Clerk only initialises there if http://localhost:5173 is added as an
                             #   allowed origin in its dashboard
```

## Layout

```
src/
  lib/            no React unless the file is .tsx
    marketSocket  the live connection: auth, request/reply, reconnect + backoff, RESENDS every
                  subscription after a reconnect, detects dead connections, gives up on 4401
    marketStore   quotes held OUTSIDE React; each component subscribes to only its own keys
    market.tsx    MarketProvider + hooks: useQuote, useWatch (debounced), useHeldQuotes, useMarketState
    candleBuffer  folds candle updates and says whether the chart can update() or must setData()
    holdings      the statement columns, broker field matching, live-vs-broker value choice, totals
    api           fetch wrapper: backend messages passed through, 401 => session lost
    session       sessionStorage token + the single "session lost" channel
    broker.tsx    Sharekhan session context: polls, and RESTORES a saved token before asking to log in
    hooks         usePolled (pauses when the tab is hidden), useCompanies, useStars, useStored
    virtual       windowing maths
  components/     CandleChart, SymbolList (virtualised), QuoteHeader, StatusPills, Header, ui kit
  pages/          LoginPage (Clerk, lazy), Dashboard, WatchlistPage, HoldingsPage, PositionsPage, BrokerPage
  styles/app.css  design tokens + layout
```

## How the live screen works

- One socket per signed-in session, opened after the token has been checked with the backend.
  The token goes in the first message, never the URL.
- The server sends **one `update` frame containing everything that changed** (quotes and candles), at most
  every 100 ms. Components re-render only for the symbol they show.
- Charts ask for a snapshot (stored MySQL history + today's live candles) and then apply updates. An update for
  an *older* bar (which happens when ticks conflate across a bar boundary) triggers a full redraw, because the
  chart library refuses `update()` for anything but the newest bar.
- Lists render only the rows in view and stream prices only for those rows (the universe is ~2,000 symbols).
- Chart times are **India wall-clock time encoded as UTC**, so the axis reads 09:15 rather than 03:45.

## Behaviour changes from the old UI (all deliberate)

| Old | Now |
|---|---|
| Chart history was a random walk for 4 symbols | Real stored candles + live candles for any of the ~2,000 symbols |
| NIFTY 50 / SENSEX tiles were hard-coded; "Market status" was always Offline | Removed; market state and time left come from the backend clock |
| Fake ticker and "demo" labels on the login page | Removed (the moving candles behind it are decorative and faint) |
| Holdings preferred the broker's (statement-time) values | Live-priced columns follow the live quote, falling back to the broker's value |
| Derived "% change" columns never computed (a name-matching bug) | They compute |
| The secret key was read back from the server to prefill the form | Write-only: the page can say "saved", never show it |
| Hash-based tabs, CDN scripts, React dev build, Babel in the browser | Real URL paths, everything bundled, production build |
| Prediction panel, historical/macro/universe download panels, news and activity placeholders | Not in this step (ML is out of scope; the download panels arrive with the ingestion step) |

## Production hardening (what the browser tests pin down)

- Failures read as sentences: a database or driver error is folded behind "Technical details" instead of
  being printed raw (`lib/errors.ts`, `Message` in `components/ui.tsx`).
- Every page names itself in the tab title, has a skip link, moves focus to the page on navigation, and marks
  the current tab with `aria-current`. The symbol list is a real list (`aria-posinset`/`aria-setsize` on the
  windowed rows) and the wide tables are keyboard-scrollable labelled regions. axe finds no serious or
  critical WCAG 2 A/AA violation on any page.
- Phone width: tabs scroll sideways, the header is compact, and no page scrolls horizontally.
- Offline banner when the browser loses its network.
- Only the dashboard ships in the first download; Watchlist, Holdings, Positions, Data and Broker load on
  first visit, and Clerk loads only on the sign-in page.
- One "connect broker" call to action on the dashboard (the banner), not three.

## Verified how

- 186 unit/component tests; 20 deliberate bugs in the socket, store, buffer, holdings maths, login, chart and
  shell were each caught.
- Run in a real browser against the real backend, real MySQL history and the real instrument master, with
  simulated ticks and a fake broker (real Sharekhan needs a login): dashboard chart, watchlist, holdings, broker
  page, login, and the mobile layout.
