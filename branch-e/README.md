# Branch E — Sentiment (FinBERT + Off-Policy PPO)

Reads NSE corporate announcements with FinBERT and learns to flag the rare ones followed by
a crash (the stock falling 5 %+ more than the market in its next session). An off-policy PPO
step penalises missed crashes, as the synopsis describes. Judged by
[`BRANCH_E_PREREGISTERED_GATE.md`](BRANCH_E_PREREGISTERED_GATE.md), frozen before training.

```
nse_scraper.py         NSE announcements API (BSE's blocks automated clients: HTTP 403)
backfill.py            announcement history, one CSV per month -> data/nse/ (gitignored)
main.py                scrape a few days to CSV (--source nse|bse)
branch_e/
  settings.py          every number that decides the result
  prices.py            NSE bhavcopy (stock_data.nse_bhavcopy_daily) -> returns, market, liquidity
  announcements.py     reaction-day timing rule, crash labels, splits
  finbert.py           ProsusAI/finbert probabilities + [CLS] vectors, cached
  heads.py             plain and Combo Loss classifiers
  ppo.py               off-policy PPO with crash-miss penalties
  metrics.py, gate.py  event-level scoring, the pre-registered gate
  pipeline.py          end to end
run_branch_e.py        runs the gate experiment
tests/                 leak guards and a synthetic end-to-end run
```

Run (uses the shared `../branch-c/.venv`, torch + CUDA + transformers):

```bash
python backfill.py                       # announcements (resumable)
python ../tools/fill_bhavcopy.py --start 2021-01-01   # daily prices into stock_data
python -m pytest -q tests
python run_branch_e.py
```

Outputs (gitignored): `artifacts/gate_run/{results.json, scores.parquet}`, FinBERT cache in
`artifacts/finbert/`, models in `models/current/` with `CHECKSUMS.sha256`.

---

The original BSE announcement tool this branch started from follows (its Gemini, Sheets
and Telegram files are kept; `main.py` was reduced to scraping).

## BSE Announcement Impact Pipeline (original tool)

Scrapes every corporate announcement from BSE, scores its likely share-price impact with
Gemini, logs the lot to Google Sheets, and pushes the material ones to Telegram.

```
BSE JSON API → dedupe → triage (Flash, batched, all items)
                          → deep analysis (Pro, survivors only, reads the PDF)
                             → Google Sheets (everything)
                             → Telegram (only |score| ≥ 3)
```

## Why two models

BSE publishes a lot — 1,462 announcements on 3 Aug 2026, and results season is heavier
still. The overwhelming majority are compliance noise: trading window closures, newspaper
publication copies, board meeting *intimations*. Sending all of that to a frontier model is
expensive and pointless. So every item gets a cheap batched triage pass; only items scoring
±2 or worse get the full treatment with the attached PDF pulled in.

Budget by measuring your own first week rather than trusting an estimate — volume swings
several-fold between quiet days and results season.

## Setup

### 1. Install

```bash
cd "D:\Coding\Scrap the announcement"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

### 2. Gemini key

Get one at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). Paste into
`GEMINI_API_KEY` in `.env`.

Defaults are `gemini-3.6-flash` for triage and `gemini-3.1-pro-preview` for deep analysis.
Two things to know about that Pro default: it is a *preview* model, so it carries tighter
rate limits and only two weeks' notice before it changes, and at the time of writing there
is no stable Pro tier. If preview rate limits bite during a backfill, `gemini-3.5-flash` is
a stable alternative with strong reasoning. For cheaper triage at high volume, try
`gemini-3.5-flash-lite`.

### 3. Google Sheets

Two ways in. Use **OAuth** if your organisation blocks service-account keys — the
error reads *"Service account key creation is disabled …
`iam.disableServiceAccountKeyCreation`"*. OAuth creates no key, so the policy does not
apply and you need nothing from your admin.

#### Option A — OAuth login (works under the org policy)

1. [console.cloud.google.com](https://console.cloud.google.com) → new project.
2. APIs & Services → Library → enable **Google Sheets API**.
3. APIs & Services → **OAuth consent screen**. If your account is a Workspace one,
   choose **Internal** — no verification, and the refresh token does not expire.
   Personal Gmail can only pick **External**; add yourself under **Test users**, then
   **Publish app** so the token lasts beyond 7 days.
4. Credentials → Create credentials → **OAuth client ID** → application type
   **Desktop app** → create → **Download JSON**.
5. Drop that file in the project folder. Any name starting `client_secret` is found
   automatically; otherwise point `GOOGLE_OAUTH_CLIENT_JSON` at it.
6. Create a Google Sheet and copy its URL into `GOOGLE_SHEET_ID` in `.env`. Because
   you are signing in as yourself, no sharing step is needed.
7. Sign in once:

   ```bash
   python main.py --google-login
   ```

   A browser opens, you approve, and the refresh token is cached in
   `.state/google_token.json`. Later runs — including scheduled ones — reuse it
   silently. Treat that file like a password; `.gitignore` already excludes it.

#### Option B — Service account

1. Steps 1–2 above, and also enable the **Google Drive API**.
2. Credentials → Create credentials → **Service account** → create → Keys → Add key →
   **JSON**. Download it.
3. Save that JSON next to this README as `service_account.json` and set
   `GOOGLE_SERVICE_ACCOUNT_JSON` to its path.
4. Open the JSON, copy the `client_email` (looks like
   `something@project.iam.gserviceaccount.com`).
5. Create a new Google Sheet, click **Share**, paste that email, give it **Editor**.
6. Copy the sheet URL into `GOOGLE_SHEET_ID` in `.env` (the full URL is fine).

If `GOOGLE_SERVICE_ACCOUNT_JSON` points at a file that exists, that is used; otherwise
the OAuth path runs. The `Announcements` tab and its header row are created
automatically on first run either way.

### 4. Telegram

1. In Telegram, message **@BotFather** → `/newbot` → follow the prompts → it gives you a
   token. Paste into `TELEGRAM_BOT_TOKEN`.
2. Send any message to your new bot (it can't message you first).
3. Visit `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser and read the
   `"chat":{"id":123456789}` value. Paste into `TELEGRAM_CHAT_ID`.

For a group: add the bot to the group, send a message, then read the id from `getUpdates`
— group ids are negative, keep the minus sign.

### 5. Verify

```bash
python main.py --self-test
```

Checks all four legs (BSE, Gemini, Sheets, Telegram) and sends you one test message. It
spends nothing on the API.

## Running

```bash
python main.py                  # today, full pipeline
python main.py --days 3         # backfill last 3 days
python main.py --dry-run        # analyse and preview, write nothing, send nothing
python main.py --no-llm         # scrape into Sheets only, zero API spend
python main.py --limit 25       # cap items — use this on your first real run
python main.py --scrip 500325   # one company only (500325 = Reliance)
python main.py --google-login   # re-do the Google sign-in if the token expires
```

First real run, do this:

```bash
python main.py --dry-run --limit 15
```

You'll see the scores and the Telegram message preview without touching your sheet.

**`--dry-run` writes nothing.** The sheet stays empty — header row only — no matter how many
dry runs you do, and nothing is marked as seen. That is the point of it. To actually populate
the sheet, drop the flag. The first non-dry run is also the first one that sends Telegram
messages for real and records ids in `.state/seen_newsids.txt`.

## The prompt

`prompts.py` is the part worth tuning — everything else is plumbing. Two prompts live there:

**Triage** answers *does this matter?* It carries an explicit list of ~18 filing types that
should score 0 no matter how urgent they sound, and a −5..+5 scale anchored with concrete
examples at each level. The score-0 list is what stops your phone buzzing forty times a day.

**Deep analysis** answers *how much, which way, and why?* It forces a reasoning order
(economic event → hard numbers → is it incremental → read-across → what would make me wrong)
and hard-bans inventing figures, issuing recommendations, or giving point-estimate price
moves. It also requires a `counter_case` on every call, which is the single most effective
guard against the model talking itself into a thesis.

When alerts feel wrong, edit the calibration text — not the code. Add the filing type to the
score-0 list if it's noise, or to the "real signals" list if it's being missed.

## Tuning

| `.env` | Effect |
|---|---|
| `ALERT_MIN_SCORE` | Telegram threshold. `4` = only big stuff, `2` = chatty. Default `3`. |
| `DEEP_MIN_SCORE` | Triage bar for escalation. Lower = better analysis, higher cost. |
| `TRIAGE_BATCH_SIZE` | Items per triage call. Higher = cheaper, slightly less careful. |
| `DEEP_CONCURRENCY` | Parallel deep-analysis calls. Default `2`. Raise once billing is enabled. |
| `ONE_ALERT_PER_COMPANY` | Collapse a company's filings to one alert per run. Default `true`. |
| `FETCH_PDF` | Set `false` to skip PDF downloads — much faster, noticeably shallower. |

## Scheduling (Windows)

Task Scheduler → Create Task:

- **Trigger:** Daily, repeat every 30 minutes for 12 hours, starting 09:00
- **Action:** Start a program
  - Program: `D:\Coding\Scrap the announcement\.venv\Scripts\python.exe`
  - Arguments: `main.py`
  - Start in: `D:\Coding\Scrap the announcement`

Announcements cluster right after market close and late evening, so a 30-minute cadence
between 09:00 and 21:00 covers almost everything. Deduplication is handled by
`.state/seen_newsids.txt` plus the sheet itself. The seen-file is kept in chronological
order and trimmed from the oldest end at 50,000 ids, so long-running installs keep the
history that actually matters.

Note that the sheet's id list is read once at the start of a run, so two runs that
genuinely overlap in time can still both write the same row. Keep the cadence longer
than a run takes.

## Design notes

[`DESIGN.md`](DESIGN.md) covers why it is built this way — the two-tier model split, the
failure modes the code defends against, what the undocumented BSE endpoint actually
does, and known limitations.

## Files

| File | Role |
|---|---|
| `prompts.py` | **The analysis prompts.** Tune here first. |
| `bse_scraper.py` | BSE JSON API client, pagination, PDF text extraction |
| `analyzer.py` | Gemini client, batched triage, deep analysis, JSON recovery |
| `debug_bse.py` | Diagnostic for when the scraper returns 0 rows |
| `sheets_writer.py` | Google Sheets append + dedupe |
| `telegram_alert.py` | Message formatting and chunked sending |
| `main.py` | Orchestration and CLI |
| `config.py` | `.env` loading, credential discovery |
| `DESIGN.md` | Architecture, failure modes, API findings, limitations |

## Notes and caveats

- **The BSE endpoint is undocumented.** It works, but BSE has renamed response fields before.
  `bse_scraper.normalise()` tries several field names for each value, so a rename degrades
  gracefully rather than crashing. If a column comes through blank, run
  `python bse_scraper.py` and check what keys the raw rows actually carry.
- **Date ranges must be fetched one day at a time.** Passing a `strPrevDate`/`strToDate`
  window wider than a single day makes the endpoint return a bare `{}` with HTTP 200 —
  no error, just nothing. `fetch()` therefore walks the window day by day and merges.
  This is why `--days 3` works; do not "optimise" it back into one call.
- **Rate limiting.** There's a 0.6s pause between pages and between days. Don't remove
  it; BSE will start returning empty bodies, which looks exactly like a quiet day.
- **Single-scrip queries return differently-cased fields.** A `--scrip` query came back
  with `BSENewsid` and `Investor_Presentation` where the all-company query uses
  `BSENEWSID` and `INVESTOR_PRESENTATION`, and omits `TotalPageCnt` entirely. `_pick()`
  and the pagination fallbacks absorb this, but it is a good illustration of why they
  exist.
- **The scores are not investment advice.** The model reads a filing and no price, no
  financials, no consensus. It's a triage tool for deciding what to read yourself, not a
  signal to trade on.
- **Attachment text quality varies.** Many BSE PDFs are scans. `pdfplumber` returns nothing
  useful for those, and the model is instructed to lower its confidence and say so rather
  than guess.
