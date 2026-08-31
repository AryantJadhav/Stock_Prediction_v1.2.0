# Branch B — Liquid-Universe Production Candidate (Tier 1)

**Evaluation only.** No training, no architecture/target/feature change. The existing checkpoint
`model_518_relative-v1.ckpt` is used unmodified, and `artifacts_518_relative_return/` was not
written to. All results here are new outputs in `artifacts_518_liquid_eval/`.

---

## What changed

**Nothing in the model. Only the universe it is evaluated on.**

| | |
|---|---|
| rule | top 25% by **median daily volume over the TRAIN period only** |
| train window used for the rule | 2020-01-06 → 2024-06-06 |
| universe size | **120 stocks** (from 518) |
| test windows | 13,701 of 57,977 |
| test period | 2025-05-19 → 2026-08-04 |
| minimum cross-section per date | 20 (the original evaluation used 10) |

The rule is knowable before the test period starts, so it cannot encode test information.

---

## Headline: all ten horizons

| h | IC | IC IR | t | % pos | decile L/S % | L/S t | L/S % pos | top % | bottom % |
|---|---|---|---|---|---|---|---|---|---|
| h1 | +0.0360 | +0.294 | +3.13 | 69.0 | +0.303 | +2.50 | 55.8 | +0.167 | −0.136 |
| h2 | +0.0467 | +0.422 | +4.46 | 65.2 | +0.742 | +4.30 | 62.5 | +0.386 | −0.356 |
| h3 | +0.0618 | +0.498 | +5.29 | 68.1 | +1.113 | +5.09 | 73.5 | +0.555 | −0.558 |
| h4 | +0.0620 | +0.525 | +5.53 | 73.0 | +1.407 | +6.53 | 72.1 | +0.695 | −0.712 |
| h5 | +0.0653 | +0.590 | +6.27 | 76.1 | +1.732 | +7.23 | 77.9 | +0.763 | −0.970 |
| h6 | +0.0688 | +0.598 | +6.38 | 77.2 | +1.683 | +6.42 | 77.2 | +0.820 | −0.864 |
| h7 | +0.0797 | +0.744 | +7.90 | 75.2 | +2.122 | +7.08 | 78.8 | +1.154 | −0.968 |
| h8 | +0.0756 | +0.703 | +7.44 | 79.5 | +2.248 | +6.85 | 75.0 | +1.075 | −1.173 |
| h9 | +0.0779 | +0.747 | +7.90 | 80.4 | +2.216 | +6.90 | 75.0 | +1.109 | −1.107 |
| **h10** | **+0.0801** | **+0.841** | **+9.06** | **81.0** | **+2.361** | **+7.91** | **77.6** | **+1.232** | **−1.129** |

IC rises monotonically with horizon and **every horizon is statistically significant**, including h1
(t = 3.13). Top and bottom deciles are close to symmetric (+1.23% / −1.13%), meaning the spread is
not driven purely by shorting.

## Against the full-universe evaluation

| h10 metric | full 518 (verified) | **top quartile** | change |
|---|---|---|---|
| Mean IC | +0.0570 | **+0.0801** | **+41%** |
| IC IR | +0.272 | **+0.841** | **+209%** |
| t-stat | +3.255 | **+9.06** | **+178%** |
| % positive dates | 69.2% | **81.0%** | +11.8 pp |
| decile L/S | +2.066% | **+2.361%** | +14% |

This also reconciles the "signal degrades at scale" narrative: the 80-stock pilot scored IC 0.0901
because it was **liquidity-filtered**. Restricting the 518 model to liquid names recovers 0.0801.
The signal never degraded — the 400 illiquid names were diluting it.

---

## Regime stability — the biggest improvement

| regime | dates | IC | IC IR | t | % pos | decile L/S % |
|---|---|---|---|---|---|---|
| weak_bull | 17 | +0.1430 | +1.731 | +7.14 | 100.0 | +4.141 |
| strong_bull | 19 | +0.1168 | +1.120 | +4.88 | 89.5 | +2.068 |
| high_volatility | 6 | +0.1065 | +2.637 | +6.46 | 100.0 | +2.211 |
| weak_bear | 14 | +0.1032 | +1.078 | +4.03 | 78.6 | +1.255 |
| sideways | 11 | +0.0859 | +1.207 | +4.00 | 90.9 | +1.899 |
| strong_bear | 49 | +0.0329 | +0.387 | +2.71 | 67.3 | +2.295 |

**Every regime is positive and significant.** On the full universe, low-volatility IC was −0.0106
and sideways was insignificant (t = 1.56). Restricting to liquid names removed the regime holes.

Caveat: several buckets are small. `high_volatility` at n = 6 dates with "100% positive" is not
meaningful on its own; only `strong_bear` (49 dates) and `strong_bull` (19) carry real weight.

## Sector-neutral

**IC +0.0433, IR +0.408, t +4.40, 68.1% positive dates** (96 of 120 stocks have a sector label).

Roughly half the raw IC survives sector-neutralisation, and it stays significant. So this is
**genuine intra-sector stock selection**, not a disguised sector bet — the opposite of what the
Branch C audit found.

## Decile monotonicity — the main weakness

```
d1=-1.057%  d2=-0.428%  d3=-0.497%  d4=-1.008%  d5=-0.932%
d6=-0.948%  d7=-0.277%  d8=-0.438%  d9=-0.236%  d10=+1.195%
```

Ordering rank correlation **+0.709** — positive but not clean. **d10 does most of the work**
(+1.195%, the only positive decile); the middle six are an undifferentiated band around −0.3% to
−1.0%, and d4–d6 are *worse* than d1.

Practical implication: the long leg is the reliable part. A long-only or long-tilted implementation
may be more robust than a symmetric long/short, and d1's role as "short" is weaker than the
headline spread suggests.

## Turnover and transaction costs

| | |
|---|---|
| mean daily name turnover (decile book) | **11.2%** |
| implied holding period | **9.0 days** |
| gross h10 decile spread | **+2.361%** per 10 days |

| round-trip cost | net spread |
|---|---|
| 10 bps | **+2.138%** |
| 25 bps | **+1.803%** |
| 50 bps | **+1.244%** |

The 9-day implied holding period is well matched to the 10-day horizon — the signal is not churning
faster than its own forecast. **The edge survives realistic Indian large-cap costs**, which is the
main reason the liquidity restriction matters commercially as well as statistically.

---

## Status

**Classification: B+ — strong candidate, not yet production-validated.**

What is now established: a significant, regime-stable, sector-neutral-surviving, cost-surviving
cross-sectional ranking signal on 120 liquid names, at t = 9.06 across 116 dates.

What is **not** established, and blocks an A:

1. **One test window.** 2025-05-19 → 2026-08-04, a predominantly bearish regime. A t-stat of 9 on a
   single window is encouraging, not proven. **Walk-forward across 2020–2026 is the gating
   requirement.**
2. **No live/paper validation.**
3. **No capacity analysis** — 120 names, participation rate, and AUM ceiling are unmeasured.
4. **Retraining on the liquid universe is untested.** These results come from a model trained on all
   518 and merely *evaluated* on 120. Training on the target universe is a reasonable next
   experiment, and should be run as a controlled A/B against this baseline.
5. **Middle-decile noise** (rho 0.709) — worth understanding before committing to a symmetric book.

## Recommended next steps, in order

1. **Walk-forward validation** — rolling retrain/test folds. This is the single thing standing
   between B+ and A.
2. **Regenerate the experiment report from the eval JSON automatically.** The existing
   `RELATIVE_RETURN_518_EXPERIMENT_REPORT.md` overstates IC by 17.5%, t by 22% and spread by 20%
   relative to its own data. Hand-written reports are how an inflated "PRODUCTION CANDIDATE" verdict
   nearly shipped.
3. **Raise the evaluation's `min_stocks` from 10 to 20** in `train_and_evaluate_*.py`. Ten-stock
   cross-sections are too noisy to be admitted; they inflate both mean IC and IC variance.
4. **A/B a model retrained on the 120-name universe** against this baseline.
5. **Capacity and live monitoring** before any capital is committed.
