# Trade only the app's most confident calls (≥ 65 %) — Plan

**Status: FROZEN before any result is computed (sha256 in the activity log).**

Follows `BACKTEST_OCT_2026_RESULT.md`: the 5-minute UP calls were right 61 % of the time above 65 %
confidence, but every account lost money because it traded too often for its costs. The owner
asked to test trading **only** the calls with confidence ≥ 65 %.

## Honest caveat, stated first

The 65 % level was chosen **after** seeing October's results. A test on October alone would
therefore flatter it. So the rule is tested on two periods, and only the first is clean:

| test | period | predictions | clean? |
|---|---|---|---|
| **A** | 25 Aug – 24 Sep 2026 (16 sessions) | the walk-forward predictions of the gate run: each session scored by a model trained only on earlier sessions (`artifacts/intraday_multi/<h>/predictions.parquet`) | **yes** — these numbers played no part in choosing 65 % |
| **B** | 5 – 19 Oct 2026 | the deployed models, replayed exactly as in the October test | no — optimistic |

## The rule

Identical to the October test (₹1,00,000, Fuzzy Logic fraction of current value, whole shares,
≤ 20 positions, one per stock, entry at the bar's close, stop 1 × / target 1.5 × the
√look-ahead-scaled ATR, exit at stop / target / end of window, both in one bar → stop, never
overnight, 0.10 % round trip) **except: a buy is taken only when confidence S ≥ 0.65.**
Run for 5, 15 and 45 minutes; the same accounts with every call ≥ 0.55 are run alongside on the
same data for comparison.

## Pass rule (per horizon)

**YES** only if, in **both** A and B: the ₹1 lakh account ends above ₹1,00,000 **and** the average
trade after 0.10 % is above 0. A horizon with fewer than 30 trades in a period is reported as
"too few trades to judge".

## Reported, not judged

Trades, % winning, UP accuracy vs chance, profit before costs, costs paid, per day; and the same
accounts at **0.05 %** and **0.03 %** round-trip cost (closer to some discount brokers' intraday
charges; slippage not modelled).

## Output

`artifacts/backtest_65plus/` and `BACKTEST_65PLUS_RESULT.md`. Nothing deployed changes.
