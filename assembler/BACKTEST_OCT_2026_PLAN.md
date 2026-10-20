# Real-world accuracy of the app's predictions, October 2026 — Plan

**Status: FROZEN before any result is computed (sha256 in the activity log).**

Not a test of the branches. A test of the **final output the app shows** in the Prediction panel —
direction, confidence, suggested buy, stop-loss and target — against what prices actually did.

The deployed models were trained on data up to **24 Sep 2026**; October is unseen. They are used
exactly as saved: no retraining, no tuning, no change to thresholds.

## 1. Replay

For every stock and every bar, rebuild the answer the app **would have shown** at that moment,
using the live loop's own code (the same readers, Branch D / E scoring, features, models and
Fuzzy Logic sizing) and only data available before that bar closed.

| prediction | when the app would have answered | checked against |
|---|---|---|
| Intraday 5 min | at every 5-minute bar close | the price 5 minutes later |
| Intraday 15 min | at every 15-minute bar close | the price 15 minutes later |
| Intraday 45 min | at every 15-minute bar close | the price 45 minutes later |
| Short Term | at each daily close whose 10-session window has ended (decisions up to 1 Oct; needs the 16 Oct bhavcopy) | the price 10 sessions later |

Period: intraday **5 – 19 Oct 2026**; last week (12 – 19 Oct) also shown on its own. A session is
used if ≥ 200 stocks have bars (the training rule); 16 and 19 Oct are still downloading, so the
stock count per day is reported and the test can be re-run when the download ends. Branch E news:
announcements refreshed through 19 Oct and scored by the deployed heads. Stocks: the
502 in the app's watchlist. Long Term cannot be checked yet (needs months of future prices).

## 2. What is measured (the app's own words)

1. **Direction accuracy.** When the app said **UP** (confidence ≥ 55 %): how often the price was
   actually higher at the end of the window. When it said **DOWN** (≤ 45 %): how often it was lower.
   NEUTRAL answers are counted but not scored.
   - Compared with the **base rate**: how often *any* stock went up in the same windows. Being
     right 52 % of the time means nothing if prices rose 52 % of the time anyway.
   - Also reported against the market (did the stock beat the day's typical stock), because that
     is what the models were trained to predict.
2. **Does confidence mean anything?** Accuracy by confidence band (55–60 %, 60–65 %, > 65 %).
3. **Suggested buys.** For every answer with a suggested buy: target hit first / stop-loss hit
   first / neither by the end of the window; average result per trade after the 0.10 % round-trip
   cost.
4. **Following the app with ₹1 lakh** (owner's choice). A paper account that starts with
   ₹1,00,000 and takes the app's suggested buys, highest confidence first: the Fuzzy Logic
   controller's fraction of the account's current value, **whole shares only** (a stock too
   expensive for its allotment is skipped), limited by free cash, ≤ 20 positions, one position per
   stock. Entry at the bar's close; exit at the stop-loss or target if a later bar's low / high
   touches it (both in one bar → the stop, the worse case), else at the close at the end of the
   window. 0.10 % round-trip cost. One account per intraday prediction (5, 15, 45 min). Reported:
   final value, profit in rupees, worst drawdown, trades, % winning trades, per day.

## 3. Pass rules, decided before running (per prediction)

| id | question | YES if |
|---|---|---|
| **R1** | is the direction right more often than chance? | UP accuracy ≥ base rate + 2 points, and significant: one-sided t ≥ 1.65 on the per-bar differences (UP accuracy − that bar's base rate; one bar = one observation; 45 min ÷ √3 for overlapping windows) |
| **R2** | does higher confidence mean more correct? | accuracy in the highest band with ≥ 100 UP calls > accuracy in the 55–60 % band |
| **R3** | do the suggested buys make money after costs? | average trade > 0 after 0.10 % |
| **R4** | does following the app grow the paper account? | final value > ₹1,00,000 |

Expected from the earlier test: R1 maybe for 5 and 15 minutes, R3 and R4 no (the moves are smaller
than the trading cost). Every result is reported as found.

## 4. Output

`artifacts/backtest_oct2026/` (every replayed answer with its real outcome, per-day tables, equity
curves) and `BACKTEST_OCT_2026_RESULT.md` in plain words. Nothing deployed changes.
