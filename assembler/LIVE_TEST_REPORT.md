# Live Test — the whole system on data after every model's training

Run 2026-10-16 (prices through the 2026-10-15 close). Nothing was retrained: every branch
model and the saved decision-layer models scored data they had never seen.
Outputs: `assembler/artifacts/live/` (`live_report.json`, today's picks, equity curves).

## What ran

| part | live input | coverage |
|---|---|---|
| prices | NSE bhavcopy (`stock_data.nse_bhavcopy_daily`), through 2026-10-15 | 512 stocks |
| Branch A | intraday only; the live 1-minute capture stopped on 2026-09-24 | not used for daily |
| **Branch B** | local 1d TFT `branch-b/models/tf_1d_ret.ckpt` on a corpus extended with bhavcopy from 2025-07 (`branch-b/data/live_corpus_2026-10-15.parquet`) | 462 stocks (89 % of rows) |
| Branch C | none (closed; its feature stays missing) | — |
| **Branch D** | deployable 1d model on bhavcopy daily bars (`branch-d/score_live_daily.py`) | 512 stocks (98 %) |
| **Branch E** | deployed Combo Loss heads on 31,437 announcements since 2026-07-01 (`branch-e/score_live.py`) | news on 55 % of stock-days |
| short-term layer | `models/short_term` (trained to 2026-04-07) | every day 2026-07-01 → 2026-10-15 |
| long-term layer | `models/long_term` (trained to 2026-07-01) | decision 2026-10-01 |
| intraday layer | not run — no live minute data after 2026-09-24 | — |

**Branch B caveat:** the production Branch B model (`model_518_relative.ckpt`) is only on
the training server, which could not be reached (`100.78.76.96` timed out;
`100.123.112.36` is not a known host on this PC). The local `tf_1d_ret.ckpt` is a Branch B
daily TFT of the same design but predicts plain (not market-relative) returns; the layer
uses only its within-day ranks, so the market part cancels.

## Short-term: 65 decision days with known 10-day outcomes (2026-07-01 → 2026-09-30)

| | rank IC, 10 days | t (overlap-adj.) | days IC > 0 | rank IC, 5 days | top decile, 10 days, net of 0.30 % |
|---|---|---|---|---|---|
| **decision layer** | **0.034** | 2.18 | **80 %** | 0.033 | **+0.50 %** |
| Branch B alone | 0.011 | 0.69 | 58 % | 0.013 | +0.24 % |
| Branch D alone | 0.033 | 1.25 | 66 % | 0.044 | +0.38 % |

The ranking holds up on new data: 0.034, close to the 0.051 seen in testing, positive on 4
days out of 5, and its best-ranked tenth of stocks beat the market by 0.5 % per 10 days
after costs.

**Portfolio (₹10 lakh, ≤ 20 positions, S ≥ 0.55, stops/targets, 0.30 % costs):**

| | return | max drawdown | trades | hit rate |
|---|---|---|---|---|
| fuzzy sizing | −6.9 % | −9.9 % | 171 | 39 % |
| fixed sizing | −8.3 % | −10.8 % | 171 | 39 % |
| *market, every stock equal weight* | *−3.2 %* | *−8.2 %* | | |

In a falling market the long-only portfolio lost money and did worse than the market,
although its ranking was right: 52 of 171 trades were stopped out (2 × ATR), and the
portfolio buys every stock above 0.55, not only the best-ranked tenth. Fuzzy sizing again
lost less than fixed sizing with the same trades.

## Today's picks (decision at the 2026-10-15 close, ₹10 lakh fund)

**Short-term (hold up to 10 sessions):** 15 stocks, ₹6.99 lakh invested — see
`artifacts/live/short_term_picks_today.csv` (shares, stop, target, risk-reward each). Top
by confidence: ABDL, SHYAMMETL, MEESHO, LTTS, SUMICHEM, PTCIL, AXISBANK. HCLTECH's size is
halved by a high news-risk flag (Branch E).

**Long-term (monthly, decided 2026-10-01, hold up to 3 months):** 20 stocks capped to the
₹10 lakh fund — `artifacts/live/long_term_picks.csv`. Top: TRIVENI, LATENTVIEW, ZEEL,
SUZLON, BSE, HAPPSTMNDS. (The long-term layer failed its gate; momentum ranked better.)

The two books are each sized against the whole fund; split the fund between them before
acting.

**Not investment advice.** These are the outputs of a research system whose gates mostly
failed; use them for paper trading and evaluation only.

## Fixes made during this run

- `branch-b/branch_b/predict.py` read every checkpoint's output as price levels (a fixed
  module setting); a returns model came out as ≈ −100 %. It now follows the loaded
  checkpoint's own target.
- `branch-e/branch_e/finbert.py` kept the feature cache open while replacing it (Windows
  error); it now closes the file first. No result changes.
- `assembler/decision/live.py` scales a day's picks down together when their sum would
  exceed the fund.
