# Trade only the app's most confident calls (≥ 65 %) — Result

Plan: `BACKTEST_65PLUS_PLAN.md` (frozen before the run). Run 2026-10-20 15:03 → 15:09,
`python -m assembler.decision.backtest_65`. Raw output: `artifacts/backtest_65plus/<h>/`.
Deployed models checked against their checksums; nothing retrained.

## Verdict

| | 5 min | 15 min | 45 min |
|---|---|---|---|
| **trade only ≥ 65 %** | **NO** — still loses after 0.10 % costs in both periods | too few trades to judge (19 in Aug–Sep, 0 in October) | too few trades to judge (5 and 0) |

The 15- and 45-minute models almost never reach 65 % confidence, so the rule is really about the
5-minute prediction.

## 5 minutes, ₹1,00,000, 0.10 % round-trip cost

| | A: Aug–Sep (clean, 16 days) | B: October (optimistic, 11 days) |
|---|---|---|
| all calls ≥ 55 %: final value | ₹42,034 (19,710 trades) | ₹55,349 (13,865 trades) |
| **only ≥ 65 %: final value** | **₹90,369** (1,526 trades) | **₹85,528** (2,550 trades) |
| only ≥ 65 %: UP right / chance | 53.8 % / 45.5 % | 61.9 % / 46.0 % |
| only ≥ 65 %: winning trades | 24 % | 29 % |
| only ≥ 65 %: average trade after cost | −0.076 % | −0.069 % |
| only ≥ 65 %: profit **before** costs | +₹3,055 | +₹6,621 |
| only ≥ 65 %: costs paid | ₹12,686 | ₹21,092 |
| days the account grew | 0 | 0 |

Trading only the confident calls **cuts the loss by two-thirds to four-fifths** (−₹9,631 instead of
−₹57,966 in the clean period; −₹14,472 instead of −₹44,651 in October) but does not turn it into a profit. In the clean period the
confident calls are right 53.8 % of the time, much less than the 61.9 % seen in October — that
October figure was partly luck of the period it was picked from.

## What if trading were cheaper? (reported, not judged)

5 minutes, only ≥ 65 %:

| round-trip cost | A: Aug–Sep | B: October |
|---|---|---|
| 0.10 % | ₹90,369 | ₹85,528 |
| 0.05 % | ₹96,546 | ₹95,665 |
| 0.03 % | ₹99,149 | ₹1,00,093 |

Even at 0.03 % — cheaper than most real intraday costs once taxes and slippage are counted — the
account roughly breaks even. **The edge before costs is about +0.02 % to +0.03 % per trade;** any
realistic cost is larger.

## Conclusion

The 5-minute direction signal is real (right 54 % vs 46 % by chance on unseen days), but each move
is too small to pay for a trade, even when trading only its most confident calls. **Not tradeable
with real money as it stands.** Making it tradeable would need a larger move per trade (a longer
holding period, or combining several signals per trade), not a different confidence filter.

Note: October data changed slightly since the first October test (more of the 16 and 19 Oct
download had arrived: 4.93 M vs 4.85 M minutes); the ≥ 55 % account is ₹55,349 here vs ₹55,272
then.
