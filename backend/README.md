# StockPulse backend (Python)

FastAPI + asyncio. Replaces the old Java/Spring backend (kept as
`backend-OLD-BACKUP-2026-09-21/`). The full feature list being ported is in
`../FRONTEND_BACKEND_FEATURE_INVENTORY.md`.

## Run

```powershell
..\start.ps1                # from the repo root: loads secrets, starts, waits, opens the app
..\start.ps1 -BackendOnly   # API only
```

or by hand, from this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
. ..\secrets.local.ps1                       # or copy .env.example to .env
.\.venv\Scripts\python -m app                # http://127.0.0.1:8081  (docs at /api/docs)
.\.venv\Scripts\python -m pytest
```

Binds **127.0.0.1 only**, port **8081** (same origin Clerk already allows).

## Configuration

Environment variables or `backend/.env`; see `.env.example`. All optional: the
server always boots and `GET /api/health` reports what is missing.

## Layout

```
app/
  main.py          app factory, wiring, static frontend mount
  config.py        settings (env / .env)
  errors.py        one error shape: {"message", "status"}
  db.py            lazy MySQL pool (never connects at boot)
  auth/            clerk.py (JWT/JWKS), sessions.py (12h, in-memory), deps.py
  storage/         cipher.py (AES-256-GCM), supabase.py, users.py, credentials.py
  broker/          handshake.py (login token crypto), client.py (REST), session.py (daily token, IST),
                   instruments.py (ticker <-> scrip code), tick.py, router.py (two-key split), feed.py (WebSocket)
  market/          timeframes.py (session + bar maths), candles.py (tick -> candle builder), clock.py (market state,
                   holidays), history.py (stored bars from MySQL), service.py (stored + live merge), hub.py (push to screens)
  ingest/          bars.py (payload -> bars), store.py (every MySQL write), probe.py (interval discovery),
                   historical.py (the download), macro.py (futures contract choice, indices), universe.py,
                   livebars.py (persist live bars), reconcile.py (end of day), jobs.py (background job + progress)
  api/             health.py, auth.py, broker.py, sharekhan.py, live.py, market.py, portfolio.py, ingest.py
tests/             pytest, no network needed (a mock stands in for Sharekhan; the feed is tested against a
                   local WebSocket server that speaks Sharekhan's protocol)
```

## Endpoints

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/api/health` | no | cheap; configured flags only |
| GET | `/api/health/dependencies` | yes | probes MySQL |
| POST | `/api/auth/clerk` | no | exchange Clerk JWT for an app session |
| GET | `/api/auth/me` | yes | |
| POST | `/api/auth/logout` | – | revokes the token |
| GET | `/api/broker/storage-status` | no | Supabase / encryption configured? |
| GET/POST/DELETE | `/api/broker/credentials` | yes | secret is write-only |
| POST | `/api/broker/access-token` `/customer-id` `/secondary` | yes | |

| POST | `/api/sharekhan/configure` | yes | arm the login flow with an API key (+ secret) |
| GET | `/api/sharekhan/login-url` | yes | where to send the user to sign in to Sharekhan |
| POST | `/api/sharekhan/connect` | yes | `{requestToken}`: a bare token or the whole redirect URL |
| POST | `/api/sharekhan/restore` | yes | reload saved keys and today's token from Supabase |
| GET | `/api/sharekhan/session` | yes | token state, time left until midnight IST |
| POST | `/api/sharekhan/customer-id` | yes | set by hand if the login response omits it |
| GET | `/api/sharekhan/instruments?exchange=NC` (or BC) | yes | symbol to scrip code (public data, no broker login needed) |
| GET, POST | `/api/sharekhan/scrip-codes` | yes | resolve tickers; reports the ones not found |
| POST, GET | `/api/sharekhan/secondary/{configure,connect,restore,login-url,status}` | yes | optional second key, splits subscription slots |
| POST | `/api/live/watch` | yes | `{symbols, exchanges}`: lease instruments, return the latest ticks by symbol |
| GET | `/api/live/status` | yes | feed state per connection, routing, leases |
| GET | `/api/candles/{symbol}?exchange=NC&timeframe=15m&limit=300` | yes | stored history merged with today's live candles, oldest first |
| GET | `/api/market/status` | yes | market state, hub and feed counters |
| GET | `/api/portfolio/holdings`, `/api/portfolio/positions` | yes | broker rows; 428 with a `code` says what to fix (no key / no customer id / not connected) |
| GET | `/api/companies` | yes | the symbol universe from the `company` table |
| GET | `/api/config` | no | the public Clerk publishable key (one place to configure it) |

| POST | `/api/ingest/probe-interval` | yes | re-run interval discovery; lists what every candidate returned |
| GET | `/api/ingest/interval` | yes | the stored minute interval, if found |
| POST | `/api/ingest/historical?interval=auto` | yes | start the download (macro first, then every company); 409 if one is running; 428 without a live broker session |
| GET | `/api/ingest/progress` | yes | polled progress of that job |
| GET | `/api/ingest/coverage` | yes | companies, tables, approximate bars |
| POST | `/api/macro/refresh` | yes | resolve today's commodity / currency / index set into the `instrument` registry |
| GET | `/api/macro/instruments` | yes | the registry |
| GET | `/api/macro/probe?exchange&scrip&interval` | yes | fetch ONE instrument and report bars, first/last, API message |
| POST | `/api/macro/download`, GET `/api/macro/progress` | yes | macro download alone |
| POST | `/api/universe/scan` | yes | classify the live NSE master, writes nothing |
| POST | `/api/universe/add?limit=` | yes | re-scans server-side (never takes symbols from the client) and inserts |
| GET | `/api/universe/coverage` | yes | symbols with data vs empty tables |
| GET | `/api/session/status` | yes | clock, buffer, recorder and last reconciliation |
| GET, POST | `/api/session/watch` | yes | the symbols recorded all day (persisted; comes back after a restart) |
| POST | `/api/session/consolidate?date=` | yes | run the end-of-day reconciliation by hand |
| GET | `/api/prediction/status` | yes | is the prediction service reachable; never raises, reports the fact |
| GET | `/api/prediction?symbol&timeframe&asOf` | yes | proxied model output, `embedding` stripped |

**Serving the UI.** `frontend/dist` (built by `npm run build`, or automatically by `start.ps1`) is served at `/`.
The UI uses real URL paths (`/login`, `/holdings`, Clerk's `/login/factor-one`), so any path that is not a file
gets `index.html`. Missing files (anything with an extension), and everything under `/api` and `/ws`, stay honest 404s.
| WS | `/ws/market` | first message | the screen's live connection (protocol below) |

## Live screen protocol (`/ws/market`)

JSON text frames. The session token goes in the FIRST message, never in the URL (URLs end up in logs).

| Client sends | Server replies |
|---|---|
| `{"type":"auth","token":"..."}` (within 10s) | `ready` (market state, timeframes, limits) or `error` + close 4401 |
| `{"type":"subscribe","symbol":"RELIANCE","exchange":"NC","timeframe":"5m","limit":300}` | `snapshot`: history + live candles + current quote, then `update` frames |
| `{"type":"unsubscribe","symbol":"RELIANCE","exchange":"NC","timeframe":"5m"}` | `unsubscribed` |
| `{"type":"watch","symbols":[...],"exchanges":["NC","BC"]}` (quotes only; replaces the list) | `watching`, then `update` frames |
| `{"type":"ping"}` | `pong` |

Any message may carry an `id`, echoed on its reply. Server-initiated frames: `update` and `status`.

- **`update` is one frame with everything that changed** (`{"quotes":[...],"candles":[...]}`). Each client has an
  outbox holding only the LATEST state of every quote and candle, drained at most every 100 ms, so a burst of 500
  ticks is one frame and a slow client skips intermediate states instead of queueing them. The screen changes together.
- **Snapshots are gated:** updates are held back until the snapshot has been sent, so a chart never sees an older
  bar replace a newer one.
- **`status`** (sent only when it changes) says WHY there is or is not a price: `no_broker_session`, `feed_down`,
  `market_closed`, `no_ticks`, `ticks_unmatched`, `waiting`, `live`, `no_instruments`, `idle`.
- **Candle `time` is a chart convention, not an epoch:** India wall-clock time encoded as UTC, so the chart axis
  reads 09:15 rather than 03:45. `iso` carries the plain string.
- Limits: 20 chart subscriptions and 1000 watched symbols per connection; 64 KB per message. A stalled client is
  closed. A browser page may only connect from the app's own origin.
- Timeframes: `1m 3m 5m 15m 30m 45m 1h 1d`, bars anchored to the 09:15 open (a 1h bar is 09:15-10:15, and the last
  bar of the day can be partial). Candles are NSE/BSE cash only (NC, BC): MCX and currency sessions differ.

## How candles are built

Everything is built from **1-minute candles from live ticks**; every other timeframe is an exact aggregation of those
(verified against a brute-force computation on random trading days, all 8 timeframes).

- A tick is a trade only when the cumulative day volume (`qty`) rose; the rise is that trade's volume. A tick that
  only moved the order book must not touch a candle. Instruments with no volume (indices) count a changed price.
- Trades are placed by the **exchange timestamp** (`ltt`, read day-first), not by arrival time.
- The first tick after (re)connecting is a **snapshot**: it sets the baseline and moves the current bar only if it is
  fresh (<= 90 s). Stale snapshots create no bar, and volume traded while disconnected is left out rather than
  dumped into one bar.
- Pre-open and the close auction are excluded; trades older than the bar being built are dropped and counted.
- **Stored vs live:** for any bar that has finished, the official stored bar wins; the bar still forming, and bars
  only seen live, come from the builder (`market/service.py`).
- **Today's opening gap (`market/catchup.py`):** live ticks only cover the time since THIS PROCESS started watching
  a symbol -- if the backend starts at 13:30, nothing built from ticks can ever cover 09:15-13:30, and Sharekhan does
  not serve today's minute bars through the historical endpoint until after the close. Except that endpoint's
  *trailing window* of intraday data (documented elsewhere as ~7-10 sessions) is rolling, not a fixed set of past
  days, so it already includes today up to now. The first subscriber to a symbol each day borrows that window
  (`TodayCatchup`, at most one Sharekhan call per key per day) and merges it into the builder via
  `CandleBuilder.preload`, which only ever adds candles STRICTLY EARLIER than the earliest one already tracked --
  so a bar the live feed has already built for a given minute is never touched or replaced, and this still helps a
  process that has been running (and building some of today from ticks) for hours: whatever is missing is only ever
  the stretch before it started. Skipped without a network call once the earliest tracked candle already reaches the
  09:15 open (nothing left to fill). Needs a live broker session and the minute interval to already be discovered
  (run the historical download once); a missing session or interval is retried on the next subscribe rather than
  cached for the rest of the day, so browsing before connecting the broker does not lock the catch-up out once you do.

Replaces the old aggregator, which sampled once a second (missing intra-second highs and lows) and stored the DAY'S
CUMULATIVE volume as each bar's volume.

Errors are always `{"message": "...", "status": N}` (plus `"code"` where the UI should branch, for example
`broker_token_rejected` or `broker_not_connected`); the UI shows `message` verbatim.

## Sharekhan: what was verified, and how

Built against the vendor's Python SDK (Sharekhan-API/shareconnectpython) as a *spec*, not as a dependency. It is
unmaintained since 2024, synchronous, pins dead crypto packages, prints request data to stdout, its README constructs
the client so the access token is silently dropped, and it disables TLS certificate checks.

- **Login handshake** is byte-identical to the vendor SDK (`tests/fixtures/handshake_vectors.json` was produced by
  running the SDK itself), in both the versioned and unversioned alphabets.
- **Checked live against api.sharekhan.com with no credentials:** the instrument master is public; a bad token on a
  private route answers with a **302 redirect**, not a 401; the stream refuses a bad token by answering the upgrade
  with **HTTP 200**. The client and feed are built around those behaviours. TLS verifies normally.
- **Real captured ticks and master rows** are the test fixtures. `close` in a tick is the *previous* close (checked
  against `perChange` on every sample).
- **Not verifiable without a login** (the first real login will confirm): the shape of the access-token response
  (extraction is tolerant, and errors list field *names* only), whether the stream answers protocol-level pings (the
  SDK relies on it), and that positions come from `/skapi/services/trades/{customerId}` (the SDK's own label).

## Deliberately different from the old backend

- **No `GET /api/broker/secret`.** The decrypted broker secret no longer goes back to the browser.
- **No local `/register` / `/login`.** No page used them; Clerk covers sign-in.
- **Loopback only.** The old server listened on every interface.
- **JWKS refetch is rate-limited** (once per 30s), so bogus key ids cannot make the server hammer Clerk.
- **`exp` and `iss` are required** in Clerk tokens (the old check skipped a missing `exp`).
- Display names are sanitised (control characters stripped, 80 chars max).
- **Every `/api/sharekhan/*` endpoint now needs a session.** The old ones for instruments, scrip codes, history and
  configure were open to anyone who could reach the port.
- **`restore` returns 200 with `{"restored": {"keys", "token"}, "session": ...}`** instead of a 410 for a stale token,
  and still restores the *keys* so login works without retyping them.
- **Symbol lookup is cash-only (NC, BC).** On RN/MX/NF one symbol has many contracts (RN: 11,106 rows but 22
  symbols), so a symbol-to-code map would return an arbitrary contract. It is refused with an explanation.
- The feed **re-subscribes after every reconnect** and backs off after a refused token (the SDK's resubscribe hook
  is an empty stub).

- **The database layer has a circuit breaker:** after a connection failure it fails fast for 5 s instead of every
  caller waiting out its own connect timeout (about 2 s each on Windows), and a missing table is reported as "no
  data" rather than as an outage.

## Downloads, recording and reconciliation (step 5)

**Historical download.** Sharekhan serves end-of-day bars since inception but only the last ~7-10 sessions of
one-minute bars, so depth builds by running the download regularly. Every price table has `UNIQUE KEY (date)` and
inserts are `INSERT IGNORE`: the database does the gap filling, a re-run never duplicates or overwrites, and an
interrupted run continues where the gaps are. The minute interval Sharekhan accepts is undocumented, so it is
discovered once (a control `daily` call, then candidates; the first with a real time of day wins) and stored in
`app_settings`. Only ONE hard date rule: a bar dated in the future is dropped. Weekend bars are kept and counted
(Muhurat, disaster-recovery Saturdays, a Budget Saturday are real).

**Macro instruments.** MCX (CRUDEOIL, GOLD, SILVER, NATURALGAS) and currency (USDINR, JPYINR) FUTURES are re-selected
from the live master on every run: skip contracts within 3 days of expiry, then take the LAST expiry in the EARLIEST
month (a weekly is thin and answered with an empty body). Exact symbol match (`CRUDEOILM` is a different market).
Every cash index (including INDIAVIX) is tracked. Tables are prefixed by category (`com_`, `cur_`, `idx_`) because
`SILVER` is both an MCX commodity and an NSE ETF. Each macro bar records its `contract_expiry`, so a roll is detectable.
Checked against the real public masters: 4 commodities, 2 currencies, 62 indices.

**Universe.** ISIN prefix decides (INE equity, INF fund, IN00/IN9 government); name markers apply only where the ISIN
cannot, and are word-bounded (BRAINBEES is not an ETF; asset managers such as HDFCAMC are not funds). SME and
trade-for-trade series are excluded. `sector` is left NULL, never invented.

**Live recording.** Chosen symbols (up to 500, via `/api/session/watch`) are subscribed all day; their 1-minute
candles (built by the same `CandleBuilder` the screens use) are mirrored into `live_bars_today` every 5 s, forming bar
included, and reloaded into the builder after a restart. This is the only copy of the session until the close, because
Sharekhan does not serve today's bars until after it.

**End-of-day reconciliation** (18:00 IST on trading days, retried every 5 minutes until 23:45, or by hand):
the OFFICIAL bars are fetched and stored through the normal download path; the live buffer is only compared with them
(close agreement within 5 basis points, and *feed completeness*: of the minutes the exchange recorded, how many the feed
saw). The report is written to `data/reconciliation/<date>.json`. The live buffer is a witness, never the record.

Differences from the old backend (all deliberate):
- The old "store the official bars" step was an empty stub, so the official data was never stored. It is now.
- Only symbols whose official data actually landed are cleared; the old code cleared or kept the whole buffer.
- Nothing is deleted at 09:10: a day that could not be reconciled can be reconciled later (the official window covers
  ~7-10 sessions), so old rows are reported, not thrown away.
- A dead token stops a run with one clear message instead of recording a failure for each of ~2,000 symbols.
- A run with no usable interval aborts before the first symbol (the old fallback guessed and sent 519 doomed requests).
- `/api/live/watch` fills a symbol with no live tick from its last stored bar, labelled `source: "close"` (capped at
  60 symbols per call: each is one query, the price tables being per symbol).

## Known limits

- **Sharekhan's one-minute history is only ~7-10 sessions deep**, and stored history currently ends 2026-09-03: run
  the download to fill the gap up to that window. Older gaps cannot be recovered through this API.
- **Not verifiable without a broker login:** the exact history response shape on today's account, the accepted minute
  interval spelling, live ticks on a trading day, and the access-token response shape. The parser and the interval
  probe are tolerant and explain themselves (they name the fields they saw), and the first real run is the acceptance test.
- `market_holiday` is empty, so exchange holidays count as trading days (a holiday only produces no ticks).
- Candles are NSE/BC cash only; MCX/currency sessions differ.
- Previous close on `/api/live/watch` for a stored fill is not computed (the live path carries it from the tick).

## Prediction panel (step 6): plumbing only, no model chosen

`GET /api/prediction/status` and `GET /api/prediction?symbol&timeframe&asOf` proxy whatever service
`PREDICTION_SERVICE_URL` names (default `http://127.0.0.1:8100`), the same shape as the old backend's
`/api/prediction/*`: a session-guarded bridge so the model service can stay unauthenticated and bound
to loopback, and the browser never needs a second origin. The model's own response is passed through
unchanged apart from stripping `embedding` (for a future decision layer, not the browser), and its own
error text/status is passed through too (e.g. `insufficient_data`, `model_missing`).

**No model is wired in.** Of the three branches in this repo: Branch C's own final-status doc says
"no reliable out-of-sample signal... nothing usable" and should not be surfaced as a real signal.
Branch A's configured experiment (`branch_a_axisbank_full`) has no trained model file in this repo.
Branch B has a real, documented positive result, but it is a daily cross-sectional ranking across the
whole universe, not a single-symbol live prediction, and would need a different screen, not this panel.
So `/api/prediction/status` reports "not reachable" until a real service is pointed at, which the UI
shows as an ordinary, expected state, not an error.

## Not yet built

Everything in the old backend's feature list is now ported. What's left is entirely on the model side:
designating a production-ready model and pointing `PREDICTION_SERVICE_URL` at it.

## Compatibility that must not break
- Cipher wire format is `base64(IV12 || ciphertext || tag)`, identical to the Java backend, so credentials already in
  Supabase still decrypt **as long as `APP_ENCRYPTION_KEY` is unchanged** (verified against real stored rows).
- Supabase table and column names are unchanged (`user_broker_credentials`, `app_users`).
