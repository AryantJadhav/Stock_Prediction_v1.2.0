# StockPulse: Frontend and Backend Feature Inventory

Written 2026-09-21 from a read of the source, as the reference for a tech-stack change.
Scope: `frontend/` and `backend/` only. The ML / prediction branches (`branch-a` to `branch-e`, `assembler`) are out of scope. The one place the backend touches them (the prediction proxy) is listed so it isn't lost.

How to read this: every feature is marked with what it does today and, where it matters for a rewrite, a **Note** with a behaviour the new stack must reproduce or a defect worth fixing rather than copying. Anything I did not read line by line is marked **(not fully verified)**.

---

## 0. Current stack (what is being replaced)

| Layer | Today |
|---|---|
| Desktop shell | Electron 31 (`main.js`), loads `http://localhost:8081/login.html` |
| UI | React 18 UMD from unpkg, no build step, no JSX, hand-written CSS, TradingView Lightweight Charts 4.1.3 |
| Login UI | Clerk (`clerk-js` v6 and `@clerk/ui` v1 from Clerk's CDN) |
| API server | Java 17, Spring Boot 3.3.0, Maven; `web`, `websocket`, `jdbc` starters, Jackson |
| Market DB | MySQL (`Stock_market_new_data`), plain JDBC (`JdbcTemplate`), no ORM, Hikari pool of 4 |
| Cloud DB | Supabase (PostgREST) via a hand-written JDK HTTP client, service-role key |
| Broker | Sharekhan Java SDK (`com.acc:sharekhan:0.0.1-SNAPSHOT`, local jar), some of it driven by reflection |
| Crypto | JDK only: AES-256-GCM, PBKDF2, RSA/JWKS verification |
| Launcher | `start.ps1` (PowerShell), `secrets.local.ps1` for secrets |
| Config | `application.properties` + environment variables |

Ports and addresses: backend `8081`; prediction service `http://127.0.0.1:8100`; static files served from `../frontend/` (working-directory relative) then `classpath:/static/`, with caching disabled.

Environment variables read: `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`, `APP_ENCRYPTION_KEY` (base64, 32 bytes), `SHAREKHAN_CUSTOMER_ID`, `BRANCH_A_MYSQL_HOST/PORT/USER/PASSWORD`, `MARKET_DB`. Properties: `clerk.issuer`, `sharekhan.api-key / vendor-key / version-id / state / secret-key / access-token / customer-id`, `app.users-file` (default `data/users.json`), `prediction.service-url`.

---

## 1. Frontend

### 1.1 Files

| File | Role |
|---|---|
| `main.js` | Electron main process |
| `login.html` | Sign-in page (Clerk) |
| `index.html` | App shell and session guard |
| `dashboard.js` | The whole application (React, ~540 lines, very long lines) |
| `sharekhan.html` | Broker connection page |
| `package.json` | Only dependency: `electron ^31.7.7` |

### 1.2 Electron shell (`main.js`)
- Window 1200×800, `nodeIntegration:false`, `contextIsolation:true`, `no-sandbox` switch set.
- User data folder forced to `frontend/.electron-data`.
- Loads `http://localhost:8081/login.html` (over HTTP, not `file://`). **Note:** Clerk refuses to start on `file://`, and `sessionStorage` is per-origin, so login and dashboard must share one HTTP origin. Any new shell must keep that.
- If the backend is down or the load fails, shows an inline "Backend not running" page with the start command and a Retry button.
- Forwards renderer `console-message` events and load failures to the main-process console.
- macOS re-activate behaviour; quits on all windows closed (except macOS).
- `start.ps1` can alternatively open the app in Chrome instead of Electron (default) or launch Electron with `-Desktop`.

### 1.3 Sign-in page (`login.html`)
- Brand header ("StockPulse — Market intelligence"), dark theme.
- **Animated background:** canvas of randomly generated candlesticks scrolling across the screen, plus a vignette. Purely decorative.
- **Fake ticker strip** at the bottom (NIFTY 50, SENSEX, RELIANCE, ... with hard-coded values), each labelled "demo".
- **Clerk widget:** waits up to ~10s for Clerk to load, then up to ~6s for the Clerk UI constructor, then `Clerk.load`. Mounts the Clerk sign-in component (dark theme).
- **Returning user:** if a Clerk session already exists, shows "Signed in with Clerk as NAME" with **Continue** and **Use another account** buttons instead of auto-signing in. **Note:** this is deliberate, so that "Sign out" in the dashboard doesn't bounce straight back in.
- **Token exchange:** on sign-in, gets the Clerk JWT, POSTs `{token, displayName, email}` to `/api/auth/clerk`, stores the returned app token in `sessionStorage` (`authToken`, `authUser`), then calls `POST /api/sharekhan/restore` (errors ignored), then redirects to `index.html#dashboard`.
- **Bounce-reason banner:** reads `?reason=` and shows an explanation, then strips it from the URL. Three reasons:
  - `session-expired` (backend restarted, sessions are in memory)
  - `backend-unreachable` (backend stopped)
  - `server-error` (backend error while checking the session)
- Fallback to `Clerk.redirectToSignIn` if mounting fails. Clear error text if Clerk cannot be loaded (offline) or the origin is not allowed.
- **Note:** the Clerk publishable key and instance (`loved-orca-28.clerk.accounts.dev`, a `pk_test_` key) are hard-coded in the HTML, and the backend `clerk.issuer` must match.

### 1.4 App shell and session guard (`index.html`)
- Title "Live Indian Stock Market". Loads React, ReactDOM, Babel-standalone (unused, no JSX), Lightweight Charts from unpkg.
- **Guard script** runs before the app: no token → `login.html`; otherwise `GET /api/auth/me`. On failure it clears `sessionStorage` and redirects with the matching `?reason=`. Only after `/me` succeeds does it inject `dashboard.js`.
- Contains a small inline stylesheet that is mostly superseded by the CSS in `dashboard.js`.

### 1.5 Dashboard (`dashboard.js`): global behaviour
- **Single-page, four views** switched by state, never by navigation: `dashboard`, `watchlist`, `holdings`, `positions`. The active view is mirrored to `location.hash` and read back on load. **Note:** this is what keeps the price WebSocket, chart and running downloads alive across tab switches.
- **Header:** title, feed-status text with a live dot, "Login to Demat Account" / "Demat connected" button, user avatar (first letter), username, **Sign out**.
- **Sign out:** calls `POST /api/auth/logout`, clears `sessionStorage`, redirects to login. Redirects even if the logout call fails.
- **Demat button:** disabled and green ("Demat connected") when a non-expired broker session exists; otherwise navigates to `sharekhan.html`. Tooltip shows the session detail text.
- **Indices strip (four tiles):** NIFTY 50 and SENSEX are **hard-coded** (`24,671.35 +0.42%`, `80,449.61 +0.36%`). "WATCHLIST" shows `N / 4 symbols streaming` (hard-coded 4). "MARKET STATUS" compares to the string `'Live demo feed'`, which the app never sets, so it always reads "Offline". **Note:** three of the four tiles are placeholders or buggy.
- **Universe load:** `GET /api/companies` replaces the four seeded symbols (RELIANCE, TCS, INFY, HDFCBANK) with the full company table (~519). Falls back silently to the four if the call fails.
- **Live price WebSocket** to `ws://<host>/ws/prices`:
  - Status messages (`source:"status"`) map to text: `no_broker_session`, `no_instruments`, `feed_down`, `no_ticks`, `ticks_unmatched`.
  - Price messages update a per-symbol quote and append to a per-symbol candle array (last 200).
  - Also handles `type:"snapshot"` batches (the server does not currently send one).
  - Status text: "Connecting to broker feed", "Feed disconnected", "Feed unavailable", "Live market data".
  - **Note:** no reconnect logic. A dropped socket stays dropped until the page reloads.
- **Broker session poller:** reads `GET /api/sharekhan/session` on load and every 60s. If there is no live token, calls `POST /api/sharekhan/restore` to reload the stored one, so midnight rollover and restarts are handled without a reload.
- **Responsive CSS:** breakpoints at 1120px (side panel hides) and 700px (single column).

### 1.6 Dashboard view
- **Watchlist side panel:** search box (symbol or company name), shows the first 60 matches with last price and % change (change is computed against `previousClose`), click to select. A "+" button exists but does nothing.
- **Chart:** Lightweight Charts candlestick (450px, dark theme, time axis with seconds). On symbol change it loads `GET /api/history/{symbol}?interval=1m&limit=120`, then live ticks are appended. **Note:** that history endpoint returns **fake random data** for only four symbols (see 2.14). The chart is therefore not real history for anything.
- **Selected-symbol header:** name, price and change (partly in truncated lines; **not fully verified**).
- **Prediction panel:** timeframe dropdown (3m, 5m, 15m, 45m, 1h, 1d) and a **Predict** button. Calls `GET /api/prediction?symbol&timeframe`. Shows direction (BULLISH / BEARISH / NEUTRAL), confidence %, three probability bars, pattern name, horizon in bars, as-of time. Carries the note "Confidence is uncalibrated — treat as a ranking, not a probability". On demand only, never polled. **Depends on the ML service, which is out of scope.**
- **News & Events panel:** three static placeholder items ("Coming soon"). No data source.
- **Broker session panel:** shows session detail text (green when live, red when missing or expired) and a Connect / Manage connection button.
- **Historical data panel:** "Download historical data" button (disabled without a live broker session). Starts the equity download (`interval=auto`), polls progress every 2s while running, shows a progress bar, `completed / total symbols`, bars added, current symbol, failure count, first failure message, and last-run summary. Includes a start-race guard (ignores a stale "not running" reading for 15s after the click).
- **Macro data panel:** same pattern for commodities, currencies and indices ("Download macro data").
- **Universe panel:** three buttons: **Scan NSE** (report only), **Add to database**, **Check coverage**. Shows results inline: candidates found, already held, with industry; companies and tables added; symbols with data vs empty.
- **Activity panel:** two static lines ("WebSocket price feed active", "Prediction integration pending").
- **Removed but still wired:** `runDiscovery` (segment discovery report) and `runBse` (BSE code matching) functions and state remain in the code with no button. The backend endpoints still exist.

### 1.7 Watchlist view
Full-width table of the filtered universe (all matches, no cap): Symbol, Company, Last, Change, Open, High, Low. Search box, row click selects, "No symbols match" empty state. Prices only fill for symbols the live socket is sending (the socket only sends five, see 2.5), so most rows show "-".

### 1.8 Holdings view (the most complex screen)
- Fetches `GET /api/portfolio/holdings` when the tab opens, then every 60s. First load shows "Loading…"; later refreshes update in place. Polling pauses when the window is hidden and refreshes on becoming visible.
- **Columns** follow Sharekhan's DPSR statement: Scrip Name, Exchange, Receivable, Available Qty, Pledge Qty, Hold Price, Hold Value, BSE LTP, NSE Price, Mkt Value, Today's P/L, Today's % Change, Total P/L, Total % Change, MTF Margin Value, MTF Funded Qty, MTF Collateral Qty, Today's MTF P/L, Comm Pledge Margin.
- **Field matching by normalised name** (lowercase, letters and digits only) plus an alias table, because the broker's field names are undocumented. A `HOLDING_HIDDEN` set drops meaningless fields. Any other field the API returns is **appended as an extra column** rather than hidden.
- **Derived values** when the broker omits them: hold value, market value, today's P/L, today's %, total P/L, total %. Priced on the exchange the holding is on (NSE or BSE), falling back to the other venue. A missing input yields "-", never 0.
- **Live prices:** `POST /api/live/watch` with `{symbols, exchanges:["NC","BC"]}` every 2s (skipped when hidden). Flattened to `{ltp, bseLtp, previousClose, asOf, source}` per symbol.
- **Summary tiles:** Holdings count, Invested, Current value, Today's P/L, Total P/L, Total % change. Portfolio % is weighted (total P/L over total invested), not an average of row percentages.
- **Status line:** "● LIVE · N streaming · time" when the feed is connected; "Market closed · showing closing prices" when every price came from a completed bar; otherwise the feed error or "Feed connecting…".
- Empty states: not connected (with Login button), loading, error text, no holdings.
- Formatting: Indian digit grouping (`en-IN`), signed colouring (green / red) for P/L and %.

### 1.9 Positions view
Generic table: columns are whatever keys the broker's first row has (camelCase and snake_case prettified). Refreshes every 15s. Same not-connected / loading / error / empty states. **Note:** unlike Holdings, no live-price overlay and no derived columns.

### 1.10 Broker connection page (`sharekhan.html`)
Redirects to login if there is no token. Back button to the app. Sections:
1. **Step 1, Customer ID:** save (to Supabase via `/api/broker/customer-id`) and apply to the live session (`/api/portfolio/customer-id`) in parallel. Reports whether cloud save succeeded.
2. **Step 2, API credentials:** API key and secret key. Prefilled from the account on load (secret fetched separately from `/api/broker/secret`). A blank secret means "keep the stored one".
3. **Step 3, Generate token:** "Open Sharekhan login" (gets the URL from `/api/sharekhan/login-url`), then a paste box accepting either the bare RequestToken or the whole redirect URL, then **Connect**. Token is sent in a JSON body, never a query string (a `+` in the token would corrupt).
4. **Optional, second API key:** the same flow against `/api/sharekhan/secondary/*`, for splitting subscription load.
5. **Session status:** refreshes every 30s; plus a cloud-storage status line (Supabase configured / encryption configured, green or red).
- **Note:** `frontend/sharekhan.html` and `backend/src/main/resources/static/sharekhan.html` are **different files** (241 vs 274 lines). Because static-locations lists `../frontend/` first, the frontend copy is the one served. The backend copy is a stale duplicate.

---

## 2. Backend

### 2.1 Application bootstrap
- `@SpringBootApplication` + `@EnableScheduling` (without it the three scheduled jobs silently never run).
- **Headless mode:** running with `--repair-dates` starts the app as a non-web application, so it doesn't clash with a running instance on port 8081.
- Boots **without** MySQL, Supabase or the encryption key. Missing pieces degrade to "not configured" responses instead of crashing (added in the recent commit `0f5571bc`). **Note:** the new stack must keep this property. It was a real outage.

### 2.2 Authentication and sessions (`/api/auth`)
| Endpoint | Behaviour |
|---|---|
| `POST /clerk` | Verify a Clerk JWT, exchange for an app session. Mirrors the user into Supabase (best effort). |
| `GET /status` | `{firstRun, userCount}` (count only, no usernames). Also used by `start.ps1` as the readiness probe. |
| `POST /register` | Local account: username 3+ chars `[a-z0-9._-]`, password 10+ chars. Auto-login. |
| `POST /login` | Local username/password login. |
| `POST /logout` | Invalidate the token server-side. |
| `GET /me` | Username for the token, or 401. |

- **Clerk verification, hand-written:** RS256 only (rejects `none` and HS256), keys from the instance's JWKS endpoint cached by `kid`, one refetch on an unknown `kid` (key rotation), `exp`/`nbf` with 5s skew, issuer must equal `clerk.issuer`.
- **App session:** random 32-byte token, **in memory**, 12-hour TTL, expired tokens evicted on use. A backend restart logs everyone out (by design, and the login page explains it).
- **Local accounts:** PBKDF2-HMAC-SHA256, 600,000 iterations, per-user salt, iteration count stored per user, constant-time compare, dummy hash for unknown users (no username-existence timing leak). Stored in `data/users.json`, written via temp file + atomic move; refuses to start on a corrupt file.
- **Note:** the frontend only uses the Clerk path. `/register` and `/login` are live in the backend but unused by any page.

### 2.3 Sharekhan broker session (`/api/sharekhan`)
| Endpoint | Behaviour |
|---|---|
| `POST /configure` | Set API key (and secret only if supplied; blank keeps the old one). |
| `GET /login-url` | Sharekhan login URL (empty strings, not nulls, for optional SDK args). |
| `POST /connect` | Body `{requestToken}` (bare token or full redirect URL). Generates the session, stores the access token encrypted in Supabase (best effort, reports `tokenSaved`), captures the customer id from the response by scanning for any key containing "cust". |
| `POST /restore` | Reload the user's saved keys, token and customer id from Supabase. Refuses (410) a token issued on an earlier IST day. |
| `GET /session` | `{present, issuedAt, expiredLikely, minutesRemaining, detail}`. Tokens expire at midnight IST; the text says how long is left. |
| `GET /history` | Raw Sharekhan history for `exchange`, `scripCode`, `interval`. |
| `GET /instruments` | Instrument master as symbol → scrip code, cached; `refresh=true` refetches. |
| `GET /scrip-codes` / `POST /scrip-codes` | Resolve tickers to scrip codes. Reports both resolved and missing. POST exists because ~529 symbols overflow Tomcat's 8KB header limit. |

- Two SDK variants for session generation, chosen by whether a `versionId` is configured (they use different Base64 alphabets and are not interchangeable).
- Underscore→ampersand fallback (`M_M` → `M&M`), reported back in `matchedViaAmpersand`, used only when the `&` form exists.
- SDK stdout is suppressed during calls (a single history call prints ~34,000 lines), using a global lock on `System.setOut`.
- **Note:** `configure`, `login-url`, `history`, `instruments`, `scrip-codes`, `session` on this controller do **not** check the caller's app session. Only `restore` and `connect` do. This is probably an oversight and should be closed in the rewrite.

### 2.4 Second broker session (`/api/sharekhan/secondary`)
`configure`, `restore`, `login-url`, `connect`, `status`. All authenticated. Persists to Supabase alongside the primary. Feeds `LiveFeedService.setSecondaryToken`, which then streams BSE on a second socket. Purely a subscription-slot workaround, since Sharekhan caps ~1000 live subscriptions per key.

### 2.5 Live feed and price WebSocket
- **`LiveFeedService`:** Sharekhan WebSocket client bound by **reflection** (the jar's class is `com.sharekhan.Ticker.SharekhanWebsocket`, not where the docs say, and constructors are inspected at runtime). Unwraps the `{data, message, status}` envelope, keeps the latest tick per instrument in memory, reconnects when the daily token changes. Dumps the first raw ticks to `data/live-ticks-sample.json` for diagnosis.
- **Subscription leases:** each caller (price socket, quotes, bar aggregator) declares only its own set; the broker is kept subscribed to the **union**. This fixed a bug where callers cancelled each other every second.
- **`FeedRouter`:** logic (not fully wired, **not fully verified**) for splitting NSE / MCX / currency on key 1 and BSE on key 2, 1000 slots per key at 95% fill, with failover and a plain-language note when degraded; holdings on key 1, positions on key 2.
- **`PriceWebSocketHandler` at `/ws/prices`** (any origin allowed, **no authentication**): broadcasts once a second to all clients. Watches a **fixed list of five symbols** (RELIANCE, TCS, INFY, HDFCBANK, AXISBANK). Message per symbol: `{symbol,time,open,high,low,close,previousClose,source:"live",receivedAt}`. When there is no price it instead sends `{source:"status", state, detail}`; the four states tell "no broker session", "no instruments", "feed down", "connected but no ticks", and "ticks not matching" apart. Does not hold broker subscriptions when nobody is connected.
- **Note:** previous close falls back to "first price seen this session" when the tick lacks one, which is approximate.
- **`POST /api/live/watch`** (authenticated): body `{symbols, exchanges}`, default NC. Resolves feed keys (BSE codes from `company.bse_scrip_code`, else the master), sets this caller's lease, returns prices per symbol per exchange. **Fills gaps outside market hours** from the last completed minute bar (marked `source:"close"`, cached 60s), and guarantees a per-exchange previous close from the daily bar (cached per day). Returns `{prices, watching, feed}`.
- **`GET /api/live/status`:** feed status.
- **`POST /api/bse/resolve`:** adds `company.bse_scrip_code` if missing, matches every company to BSE codes, reports matched / missing counts (first 40 missing names).

### 2.6 Market clock and session lifecycle (`/api/session`)
- **`MarketClock`:** single authority for market state. IST. Open 09:15, close 15:30, settled 15:40. States: `BEFORE_OPEN, OPEN, CLOSING, CLOSED, HOLIDAY`. Weekends and rows in `market_holiday` count as holidays (the table is auto-created and is **empty by default**, so exchange holidays are not known until someone fills it). `lastCompletedBar(minutes)` and `minutesRemaining()`.
- **`LiveBarAggregator`:** samples the feed every second (after a 5s delay), builds **1-minute bars** for watched symbols, and upserts them into the MySQL table `live_bars_today` with a `tick_count` per bar. Flushes partial bars on shutdown. Retries table creation, so a database that comes up later still works. Only runs while `useLiveData()`.
- **`SessionConsolidator`** (scheduled, IST, Mon-Fri):
  - 09:10: clear stale buffered bars.
  - 15:40: log how many bars were buffered.
  - 18:00: fetch **official** historical bars, compare with the live buffer (5 basis-point tolerance), store the official ones, write a daily feed-quality report to `data/reconciliation/<date>.json`, then clear the buffer. If the fetch fails, the buffer is **kept** (it is the only copy).
  - **Design decision to preserve:** the live buffer is a witness, never promoted to permanent data.
- Endpoints: `GET /status` (clock, buffer, `dataSource` = `"live"` or `"Stock_market_new_data"`), `POST /watch` (choose buffered symbols), `POST /consolidate` (manual run; needed because the 18:00 job can fail and the token dies at midnight).
- The two existing reconciliation files both say `nothing_buffered` (2026-08-07, 2026-09-04), i.e. the buffering path has not yet produced a real report.

### 2.7 Historical ingestion (`/api/ingest`)
| Endpoint | Behaviour |
|---|---|
| `POST /probe-interval` | Re-run interval discovery; returns each candidate tried. |
| `GET /interval` | The stored interval, if discovered. |
| `POST /historical?interval=auto` | Start the background download (409 if one is running). |
| `GET /progress` | Live progress. |
| `GET /coverage` | Companies, table count, approximate rows (from `information_schema`). |

- **Interval discovery (`IntervalProbe`):** tries 15 candidate spellings against RELIANCE (`daily` as a control first), keeps the one that returns minute bars, stores it in `app_settings` (`sharekhan.minute.interval`).
- **Download (`HistoricalIngestService`):** one background thread, 120 ms between symbols. Runs **macro first** (~60 instruments), then every company. For each: fetch 1-minute bars, sanity-filter, `INSERT IGNORE` into the per-symbol table (unique on `date`, so re-runs fill gaps and never duplicate). Progress payload: running, phase, total / completed symbols, bars inserted, failed count, current symbol, first failures (capped), error. Progress is set synchronously **before** the thread starts (the UI polls immediately).
- **Date sanity:** drops only bars dated in the future; **weekend bars are kept and counted** (Muhurat, Saturday sessions and Budget days are real). **Note:** this rule came from a data-corruption incident, see 2.13.
- Sharekhan serves only ~7-10 trading days of intraday, so history builds only by running daily.
- Tolerant bar parser, shared by everything else (`tradeDate` + `tradeTime`, `qty` for volume, day-first `d/M/yyyy`).

### 2.8 Macro instruments (`/api/macro`)
| Endpoint | Behaviour |
|---|---|
| `POST /refresh` | Resolve today's instrument set without downloading. |
| `GET /instruments` | The `instrument` registry table. |
| `GET /probe?exchange&scrip&interval` | Fetch one instrument and report bars, first/last date, API message. |
| `POST /download` | Start the macro download. |
| `GET /progress` | Progress. |

- **Instruments tracked:** MCX futures CRUDEOIL, GOLD, SILVER, NATURALGAS; currency futures USDINR, JPYINR; **every index** on the cash segments (NIFTY, sector, thematic, strategy including India VIX).
- **Contract selection:** skips contracts inside a roll buffer before expiry; picks the **last expiry within the earliest eligible month** so NSE currency picks the monthly, not a thin weekly. Exact-symbol match (CRUDEOIL vs CRUDEOILM).
- **Tables prefixed by category** (`SILVER` is both an MCX commodity and an NSE ETF ticker). The `instrument` registry stores category, exchange, type, group, scrip code, expiry, table name, updated time.
- 250 ms between instruments.
- **Note:** the dashboard text says "four currency pairs" but the code carries only two (USDINR, JPYINR); GBPINR and EURINR were removed because they returned empty bodies.

### 2.9 Segment discovery (`/api/discovery`)
`GET /segments` (profile NC, BC, RN, NF, MX: instrument counts, field names, sample rows, expiry fields; optional `dump=true` writes raw masters to `data/instruments/*.json`), `GET /sdk` (lists every method on the Sharekhan SDK class by reflection), `POST /report` (full sweep to `data/discovery-report.json`), `GET /find?terms=` (substring search across all segments to locate an instrument such as NIFTY 50). Developer diagnostics; changes nothing except writing files. The dumps are large: `NF.json` ~1.2M lines, `MX.json` ~600K.

### 2.10 Universe management (`/api/universe`)
- `POST /scan` (writes nothing): classifies the NSE master and reports `excludedByReason`, counts, sample, how many candidates lack an industry.
- `POST /add?limit=` (rescans server-side, never accepts symbols from the client): inserts into `company` (upsert with `COALESCE`) and creates each price table (`id, company_id, date, open, high, low, close, volume`, unique on `date`, index on `company_id`).
- `GET /coverage`: symbols with data vs empty tables.
- **Classification rules to preserve:** ISIN prefix is authoritative (`INE` equity, `INF` fund, `IN00`/`IN9` government); name markers only where ISIN can't decide, word-bounded; excluded instrument types GB, SM, ST, BE, BZ, GS, MF (SME and trade-for-trade can't be squared off intraday). Two bugs the scan-first design caught: asset managers wrongly excluded on "AMC", and BRAINBEES (FIRSTCRY) excluded on "BEES".
- **Table naming** is `symbol.lower()` with `&` removed and non-alphanumerics stripped, and must match ingestion exactly. It is **not reversible**, which is why every row carries `company_id`.

### 2.11 Company list, quotes, portfolio
- `GET /api/companies` (authenticated): `company_id, symbol, company_name, sector, industry, scrip_code` for the whole universe; 503 with the reason if the table can't be read.
- `GET /api/quotes?symbols&exchange`: latest 1-minute bar per symbol from the broker (open/high/low/ltp/previousClose/asOf), 10s cache, missing prices omitted rather than zeroed. **Not used by the current frontend**.
- `GET /api/portfolio/holdings` and `/positions`: call `getHolding(customerId)` / `getPosition(customerId)`; return `{rows, customerId, apiMessage}`; 428 with an actionable message when no customer id is known; 502 on broker failure; an empty broker body is treated as "nothing to show".
- `POST /api/portfolio/customer-id?value=` sets the id by hand.
- **Note:** the holdings/positions split across the two keys (`FeedRouter.forHoldings/forPositions`) is described but the controller calls the primary session only. **(not fully verified)**

### 2.12 Credential storage (`/api/broker`, `storage/`)
| Endpoint | Behaviour |
|---|---|
| `GET /storage-status` | `{supabaseConfigured, encryptionConfigured}`. No auth (used by `start.ps1`). |
| `GET /credentials` | Summary: stored?, API key, customer id, has-secret, has-token, token-issued-at. Never the secret. |
| `GET /secret` | The decrypted secret key, for the caller's own row only. **Note:** this hands a trading-capable secret back to the browser by design so the form can prefill it. Worth reconsidering. |
| `POST /credentials` | Save API key, optional secret (encrypted), optional customer id. 503 with a specific reason when encryption or Supabase isn't configured (this replaced a silent false success). |
| `POST /access-token` | Store the daily token (encrypted). |
| `POST /customer-id` | Save the customer id alone (step 1 comes before the keys exist). |
| `POST /secondary` | Save the second key set. |
| `DELETE /credentials` | Remove the row. |

- Owner is always taken from the session token, never from a parameter, so there is no way to request another user's row.
- **`CredentialCipher`:** AES-256-GCM, fresh random 96-bit IV per encryption prepended to the output, key from `APP_ENCRYPTION_KEY`. API key stored in clear (it appears in the login URL anyway).
- **`SupabaseClient`:** PostgREST over the JDK HTTP client, `service_role` key (bypasses RLS; the browser never talks to Supabase). Operations: `selectOne`, `upsert`, delete.
- **`UserDirectory`:** upserts into `app_users` (Clerk id, display name, email, last seen, sign-in count; `first_seen_at` left to the column default). Never blocks a login.
- Supabase tables: `app_users`, `user_broker_credentials` (incl. `sharekhan_api_key`, `sharekhan_secret`, `sharekhan_customer_id`, `access_token`, `token_issued_at`, secondary-key columns).

### 2.13 Maintenance tool
`DateRepairTool` (`--repair-dates`, headless, dry run by default, `--apply` to commit, `--tables=` to limit). One-time repair of the inherited price tables in which ~40% of rows had day and month transposed by a pandas load ("12/3/2026" read as 3 December). Four passes (swap `day<=12` → un-swap weekend landings → un-swap pre-series landings → delete leftover weekend rows), verifies afterwards and **rolls back** on failure. **Note:** the git status shows a `stock_data.CORRUPT-DO-NOT-RESTORE-2026-08-07.sql` in `branch-a/`, consistent with this incident.

### 2.14 Other endpoints
- **`GET /api/history/{symbol}?interval&limit`** (**no auth, `@CrossOrigin *`**): **synthetic data.** A seeded random walk around hard-coded base prices for RELIANCE, TCS, INFY, HDFCBANK only (404 for anything else). Intervals 1m, 5m, 15m, 1h, 1d; limit clamped 1-500. **Note:** this is what the dashboard chart loads. The real bars are in MySQL and are not served by this route, so it needs replacing with a real history endpoint.
- **`GET /api/prediction/status`** and **`GET /api/prediction?symbol&timeframe&asOf`**: authenticated **proxy** to the Python model service at `:8100` (`/health`, `/predict`). Passes the model's error text through, strips the 128-d `embedding` field, 3s connect / 30s read timeout. Exists so the page needn't call a second origin and the model service stays unreachable from the network. **Out of scope for the rewrite but the route and response shape must be kept if the UI keeps the panel.**

### 2.15 Data stores summary
| Store | Contents |
|---|---|
| MySQL `Stock_market_new_data` | `company`; one OHLCV table per symbol; `instrument` (macro registry) and category-prefixed price tables; `app_settings`; `market_holiday`; `live_bars_today` |
| Supabase (Postgres) | `app_users`, `user_broker_credentials` |
| Local files | `data/users.json`, `data/discovery-report.json`, `data/instruments/*.json` (huge), `data/reconciliation/*.json`, `data/live-ticks-sample.json`, `backend.log`, `backend.err.log` |
| Memory only | app sessions, Sharekhan token/keys, instrument-master cache, live ticks, subscription leases, close and previous-close caches |

---

## 3. Cross-cutting behaviours the new stack must not lose

1. **Same-origin serving:** login and dashboard share one HTTP origin (Clerk and `sessionStorage` both require it).
2. **Boot without dependencies:** backend must start with no MySQL, Supabase or encryption key, and report "not configured".
3. **Token lifetime is midnight IST**, not a fixed duration. Restore logic rejects yesterday's token; the UI polls and self-heals.
4. **Actionable errors reach the UI** (`server.error.include-message=always`). Several screens depend on the precise message text.
5. **No fabricated prices:** missing data shows "-", never 0; status messages say *why* there is no price; `source:"close"` vs `"live"` is carried to the UI.
6. **Bearer token in the `Authorization` header**, never a query string. Secrets and request tokens go in JSON bodies.
7. **Start-race handling** on long jobs (progress set before the worker thread starts; UI ignores a stale "not running" for 15s).
8. **Idempotent ingestion** (unique key on `date` + `INSERT IGNORE`); never delete or overwrite bars in the normal path.
9. **Live buffer is a witness, not the record;** official data replaces it after the close.
10. **Subscription leasing** (union of owners) so independent screens cannot cancel each other.
11. **Time zone is IST throughout** (`serverTimezone=Asia/Kolkata` on the JDBC URL, cron zones, holiday and token logic).
12. **Launcher behaviour:** `start.ps1` loads secrets, frees port 8081, builds if the jar is missing (`-Rebuild` forces it), starts the backend hidden with logs to `backend.log`/`backend.err.log`, polls `/api/auth/status` for up to 30s, reports cloud-storage status, then opens Chrome (default), Electron (`-Desktop`), or nothing (`-BackendOnly`).

---

## 4. Defects and placeholders found while reading (fix, don't copy)

| # | Where | Issue |
|---|---|---|
| 1 | `HistoricalDataController` | Chart history is random synthetic data for 4 symbols only. No real history route exists. |
| 2 | `dashboard.js` indices strip | NIFTY 50 / SENSEX hard-coded; WATCHLIST hard-codes `/ 4`; MARKET STATUS compares to a string that is never set. |
| 3 | `PriceWebSocketHandler` | Streams a fixed five symbols, so the Watchlist tab is blank for the other ~514; no auth on the socket; `allowedOrigins("*")`. |
| 4 | `SharekhanController` | Most endpoints lack the session check. |
| 5 | `GET /api/broker/secret` | Returns the decrypted broker secret to the browser. |
| 6 | Login page | Clerk **test** key and instance hard-coded; fake demo ticker and canvas. |
| 7 | Frontend | React **development** build from a CDN; unused Babel; requires internet to run at all. No reconnect on the price socket. |
| 8 | `sharekhan.html` | Two diverging copies (frontend and backend static). |
| 9 | Dashboard | "+" add-symbol button and the News and Activity panels are non-functional placeholders; discovery and BSE functions are dead code. |
| 10 | Macro panel text | Says four currency pairs; code carries two. |
| 11 | `market_holiday` | Empty by default, so exchange holidays are treated as trading days. |
| 12 | Live sessions | Sessions are in memory only, so every restart signs everyone out (documented as intentional). |
| 13 | Reflection over the SDK | Live feed and portfolio bind to the Sharekhan jar by reflection because the jar has no docs; fragile across jar versions. |
| 14 | `FeedRouter` / `Secondary` | Two-key routing is written but wiring into holdings/positions is unconfirmed. |
| 15 | Local `/register` and `/login` | Live endpoints with no UI. |

---

## 5. Not covered by this inventory
- `branch-a` to `branch-e`, `assembler`, `tools`, `scratch`, `data/` at repo root, and all training / model code (out of scope by request).
- Line-by-line internals of `LiveFeedService` reflection code, `HistoricalIngestService.run/ingestSymbol`, `MacroInstrumentService.discover`, `SessionConsolidator` reconciliation maths, and the full CSS of `dashboard.js`. Their behaviour is summarised above from the headers and structure; read them before porting.
- Whether the running app matches the checked-in source (a rebuilt jar `backend/target/backend-1.0.0.jar` exists; I did not diff it).
