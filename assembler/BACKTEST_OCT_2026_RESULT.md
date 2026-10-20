# Real-world accuracy of the app's predictions, October 2026 — Result

Plan: `BACKTEST_OCT_2026_PLAN.md` (frozen before the run, sha256 `3cec0c022d34c152…`). Run
2026-10-20 14:48 → 14:52, `python -m assembler.decision.backtest_oct`. Models checked
byte-for-byte against their deployment checksums (trained on data up to 24 Sep 2026); nothing was
retrained or tuned. Raw output: `artifacts/backtest_oct2026/<h>/` (every answer with its real
outcome, every suggested buy, every account trade, the account's value bar by bar).

Days: 5 – 19 Oct 2026, 11 sessions. 499 stocks on 5 – 15 Oct; **383 on 16 and 19 Oct** (still
downloading at run time). Intraday only — the Short Term check needs the 16 Oct bhavcopy.

## Verdict

| | 5 min | 15 min | 45 min |
|---|---|---|---|
| **R1** direction right more often than chance | ✅ YES | ✅ YES | ✗ no |
| **R2** higher confidence = more correct | ✅ YES | ✗ no | ✗ no |
| **R3** suggested buys profitable after costs | ✗ no | ✗ no | ✗ no |
| **R4** ₹1 lakh account grew | ✗ no | ✗ no | ✗ no |

## 1. Direction accuracy (every stock, every bar)

| | 5 min | 15 min | 45 min |
|---|---|---|---|
| answers checked | 381,448 | 126,150 | 115,637 |
| said UP | 69,249 (18 %) | 5,812 (5 %) | 635 (0.5 %) |
| **UP was right** | **52.4 %** | **50.5 %** | 45.2 % |
| any stock went up (chance) | 46.0 % | 45.9 % | 44.9 % |
| edge over chance (t) | **+6.8 points (t 29.5)** | **+4.3 points (t 5.9)** | +0.1 (t 0.0) |
| said DOWN / DOWN was right / chance | 94,654 / 55.5 % / 50.0 % | 11,225 / 55.4 % / 51.7 % | 2,346 / 55.6 % / 53.9 % |
| UP stock beat the typical stock | 57.9 % (chance 49.7 %) | 54.4 % (49.8 %) | 52.1 % (49.9 %) |

"Chance" is below 50 % because in October prices more often fell or stayed flat over a few
minutes than rose (4 % of 5-minute windows end unchanged).

**Confidence does mean something at 5 minutes:** UP right 51.3 % at 55–60 % confidence, 54.1 % at
60–65 %, **61.4 % above 65 %**. The 15- and 45-minute models almost never go above 60 %.

## 2. Suggested buys (stop-loss 1 × / target 1.5 × the expected move)

| | 5 min | 15 min | 45 min |
|---|---|---|---|
| suggested buys | 63,962 | 5,293 | 588 |
| target hit first | 5.4 % | 4.7 % | 4.9 % |
| stop-loss hit first | 11.8 % | 11.0 % | 13.6 % |
| neither (closed at end of window) | 82.8 % | 84.3 % | 81.5 % |
| average trade after 0.10 % cost | −0.09 % | −0.09 % | −0.16 % |

## 3. ₹1,00,000 following the app

| | 5 min | 15 min | 45 min |
|---|---|---|---|
| final value | **₹55,272** | **₹84,754** | **₹97,267** |
| profit / loss | −₹44,728 (−44.7 %) | −₹15,246 (−15.2 %) | −₹2,733 (−2.7 %) |
| trades | 13,846 | 4,318 | 467 |
| winning trades | 27 % | 33 % | 36 % |
| trading costs paid | ₹60,403 | ₹15,870 | ₹1,777 |
| **result before costs** | **+₹15,675** | **+₹624** | −₹955 |
| last week alone (12 – 19 Oct) | ₹76,517 → ₹55,272 | ₹91,241 → ₹84,754 | ₹98,513 → ₹97,267 |

The 5- and 15-minute accounts lost money on **every one of the 11 days**; the 45-minute account
gained on 3 days (6, 13 and 16 Oct, by ₹16 – ₹47) and lost on 8 (chart:
`artifacts/backtest_oct2026/account_value.png`).

## What this means

1. **The 5-minute prediction really works as a direction call** on days it never saw: UP is right
   52 % of the time against 46 % by chance, and 61 % when the app is more than 65 % confident.
   The 15-minute one has a smaller real edge; the 45-minute one has none.
2. **It still loses money, because of costs.** Before costs the 5-minute account *made* ₹15,675;
   the 0.10 % charged on each of its 13,846 trades cost ₹60,403. A 5-minute move is a few
   hundredths of a percent; the cost of a round trip is a tenth of a percent.
3. **Stops and targets are too tight to matter:** 4 out of 5 trades end at the window's close
   without touching either, and when one is touched the stop comes first twice as often.
4. This matches the earlier test on Aug–Sep data: real ranking skill, below trading costs.
   **Do not trade these suggestions with real money.**

Ways the edge could become tradeable, none tested here: trade far less often (only the > 65 %
answers), hold longer than the window, or a broker with much lower costs.
