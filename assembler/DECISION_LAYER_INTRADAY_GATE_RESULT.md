# Decision Layer (intraday) — Gate Result

**Verdict: FAIL.** On data no intraday model had seen, the assembler ranks stocks for the
next hour (IC 0.023, real and steady), but **Branch D alone ranks them slightly better**
(I1), and the edge is far smaller than intraday trading costs, so the portfolio loses money
(I3). The GA earns its place (I2) and fuzzy sizing loses less than fixed sizing (I4).

The most important finding: **Branch A has no skill on new data** (IC −0.003).

Run 2026-10-16 09:55–10:05 IST, as registered in
[`DECISION_LAYER_INTRADAY_PREREGISTERED_GATE.md`](DECISION_LAYER_INTRADAY_PREREGISTERED_GATE.md)
(hashes in the activity log). Numbers from `artifacts/intraday/results.json`.

## Data

Live 1-minute capture, 25 sessions 2026-07-27 → 2026-09-24, 519 stocks, 15-minute bars;
265,925 rows. Branch A scored 468 companies with their own 15m models (41 have no 15m
model); 16 sessions tested (2026-08-25 → 2026-09-24), each trained only on earlier ones.

## Gate

| criterion | required | result | |
|---|---|---|---|
| **I1** beats the best single branch (D) | IC gain ≥ +0.005, t ≥ 2 | **−0.0060**, t −0.93 | FAIL |
| **I2** GA earns its place | GA IC ≥ branch-only + 0.003 | 0.0226 vs 0.0160 (+0.0066) | PASS → deployed with GA |
| **I3** profitable after costs | top decile net > 0, fuzzy portfolio > 0 | top decile **+0.03 %** gross per hour vs 0.10 % cost; portfolio **−6.6 %** | FAIL |
| **I4** fuzzy beats fixed sizing | return / \|drawdown\| ≥ fixed | −0.97 vs −0.98 (loses slightly less) | PASS |

## Ranking skill (per-bar rank IC vs the next 4 bars)

| variant | IC | t | bars with IC > 0 |
|---|---|---|---|
| XGBoost + GA indicators (the system) | 0.0226 | 3.5 | 66 % |
| XGBoost, all indicators | 0.0270 | 3.9 | 68 % |
| XGBoost, branch outputs only | 0.0160 | 2.6 | 62 % |
| **Branch D alone** | **0.0277** | 3.8 | 67 % |
| Branch A alone | **−0.0031** | −0.5 | 49 % |

## Backtest (₹10 lakh, 16 sessions, 0.10 % round trip, no overnight positions)

| | return | max drawdown | trades | hit rate |
|---|---|---|---|---|
| system + fuzzy sizing | −6.6 % | −6.8 % | 1,358 | 35 % |
| system + fixed sizing | −7.8 % | −8.0 % | 1,396 | 35 % |

Most trades ended at the 1-hour time limit (1,161 of 1,358). The average trade lost 0.11 %,
almost exactly the cost: the ranking is right more often than not, but the move it
predicts in an hour is about 0.03 % — a third of what a round trip costs.

## What it means

- **Branch A's models do not work on unseen data.** Their training reports looked good
  (e.g. RELIANCE 15m: 71 % accuracy), but on the live period they rank no better than a
  coin. This matches the Branch A audit: the training/test splits leaked, so those reports
  were optimistic. Branch A needs retraining on a clean split before it can be used.
- The intraday signal that exists comes from **Branch D** (and the news risk from E); the
  assembler adds nothing on top of D here.
- A one-hour edge of 0.03 % cannot pay 0.10 % costs. Intraday trading on these signals
  would need a much stronger signal, lower costs, or longer holds.

## Saved (this PC)

`models/intraday/`: XGBoost × 3 seeds (branch outputs + GA's 4 indicators), `CHECKSUMS.sha256`
(verified). Branch A's live scores: `branch-a/artifacts/live_scores/15m/`.
