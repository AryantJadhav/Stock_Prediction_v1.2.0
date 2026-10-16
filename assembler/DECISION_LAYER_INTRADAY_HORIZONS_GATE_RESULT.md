# Decision Layer (intraday: next 5, 15 and 45 minutes) — Gate Result

Gate: `DECISION_LAYER_INTRADAY_HORIZONS_PREREGISTERED_GATE.md` (frozen before the run; doc sha256
`bf92f62b7f3cbcc3…`, code `049300a5b8e46c8f…`). Run 2026-10-16 15:25 → 15:51,
`python -m assembler.decision.intraday_multi 15m 45m 5m`. Raw numbers:
`artifacts/intraday_multi/<h>/results.json`, per-bar predictions in `predictions.parquet`.

## Verdict: all three horizons FAIL (M1 and M3)

| | 5 min | 15 min | 45 min |
|---|---|---|---|
| test sessions / scored bars | 16 / 1,184 | 16 / 384 | 16 / 352 |
| **M1** IC gain over Branch D alone (t, ÷ √look-ahead) | −0.0045 (t −7.3) ✗ | −0.0014 (t −1.0) ✗ | −0.0049 (t −0.9) ✗ |
| **M2** GA − branch-only (need ≥ +0.003) | +0.0095 ✓ | +0.0103 ✓ | +0.0039 ✓ |
| **M3** top decile, net of 0.10 % | −0.076 % ✗ | −0.076 % ✗ | −0.067 % ✗ |
| **M3** fuzzy portfolio (₹10 lakh) | −58.2 % ✗ | −25.7 % ✗ | −6.5 % ✗ |
| **M4** fuzzy return / \|drawdown\| vs fixed | −1.00 vs −1.00 ✓ (tie) | −1.00 vs −1.00 ✓ (tie) | −0.98 vs −0.98 ✓ |
| **verdict** | **FAIL** | **FAIL** | **FAIL** |

## Ranking skill (per-bar rank IC, mean over test bars)

| score | 5 min | 15 min | 45 min |
|---|---|---|---|
| deployed (XGBoost + GA indicators) | 0.108 (90 % of bars > 0) | 0.058 (82 %) | 0.028 (66 %) |
| branch inputs only | 0.099 | 0.048 | 0.024 |
| all 17 indicators (no GA) | 0.122 | 0.064 | 0.034 |
| Branch D alone | 0.120 | 0.059 | 0.031 |

## What this means

1. **The signal is real and large in rank terms, and it is Branch D's.** At 5 minutes the ranking is
   right on 90 % of bars. But Branch D's percentile alone ranks as well or better at every horizon;
   the layer adds nothing (M1). The GA indicator choice mostly picks short-term reversal (`rev_1`),
   volatility (`vol_60`) and range — the same reversal effect D already carries.
2. **The moves are smaller than the costs.** Gross top-decile excess over the look-ahead is
   +0.024 % (5 min), +0.024 % (15 min), +0.033 % (45 min) against a 0.10 % round trip. Every
   horizon loses on every trade on average; the more trades, the bigger the loss (5 min: 16,545
   trades, −58 %).
3. **The GA beats branch inputs alone (M2) but not "all indicators".** Using all 17 indicators
   would have ranked better at all three horizons (reported, not a gate criterion — the GA stays
   deployed as the frozen rule says).
4. **M4 passes only as a tie:** both sizing rules lost steadily, so return = drawdown for both.
   It is not evidence that fuzzy sizing helps here.
5. The 45-minute horizon is the least bad (−6.5 %), consistent with the cost being a smaller share
   of a longer move; the 1-hour layer earlier was also below costs.

## Deployment

As with the earlier intraday layer, the three models are deployed for live paper use:
`models/intraday_5m`, `intraday_15m`, `intraday_45m` (3 seeds each, `CHECKSUMS.sha256`). The app
labels each answer with this FAIL, and none of them should be traded with real money.

## Limits

16 test sessions with capture gaps (6–21 Aug, 4–14 Sep); long only; no slippage beyond the
0.10 % cost; Branch A excluded.
