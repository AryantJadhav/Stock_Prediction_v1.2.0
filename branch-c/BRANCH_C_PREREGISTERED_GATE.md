# Branch C — Pre-Registered Decision Gate

**Status: FROZEN 2026-09-02. Approved as drafted, before any training run.**
**No criterion in this document may be changed. A revision is a new experiment.**

This document fixes what counts as success *before* the model is trained, and is not to be
edited once training begins. Its purpose is narrow: remove the room to rationalise a weak
result after seeing it.

That precaution is not hypothetical here. This project has already produced an experiment
report that overstated IC by 17.5%, an evaluator that returned `0.0` for metrics it had never
computed, a walk-forward design too underpowered to detect anything, and a target normaliser
that scrambled every company's scale. Each was found *after* the numbers were in hand.

---

## 1. What is being tested

**One run. Not a search.** If it fails, Branch C is settled the way Branch B is settled.

| item | value |
|---|---|
| config | `configs/tlstm.yaml` (`tlstm_prod_v1`), unmodified |
| architecture | transductive LSTM, 7 timeframes, locality_eta 10.0 |
| horizon | 5 trading days, `R5 = (close_{t+5} - close_t) / close_t` |
| seed | 42 |
| epochs | max 50, patience 10 |
| checkpoint selection | best **validation** IC (val set only; test is never consulted) |
| train / val / test | 2020-04-01→2024-06-30 / 2024-07-15→2025-06-30 / 2025-07-15→2026-04-08 |
| embargo | 10 days |
| data | the verified 7-timeframe build, 529 stocks, cross-check PASS 529/529 |

**Why a retrain is justified at all.** V1's Category C verdict came from a model trained on data
that carried the duplicate-session defect and the dropped opening bars, evaluated by a broken
evaluator, with its best checkpoint at epoch 2. Branch C has not yet had a fair test. This run
is that test.

**What is realistic.** Branch B concluded the binding constraint is *information, not
modelling*. Branch C reads the same price-and-volume source, only at seven timeframes. Multi-
timeframe structure is a real difference but not new information, so a modest result is the
expected outcome. The gate is set accordingly — it asks whether Branch C is *useful*, not
whether it is spectacular.

---

## 2. Rules binding this run

1. **The test set is touched once**, after the checkpoint is chosen on validation. No
   threshold, no rank cut, no calibration, no feature choice is fitted on test.
2. **Metrics come only from** `branch_c/evaluation/cross_sectional_metrics.py`. It never
   returns `0.0` for something it did not compute — it returns an explicit not-computed reason.
3. **Realised returns** come from the verified dataset, forward bar taken strictly after the
   prediction timestamp. Lookahead violations must be **0**.
4. **Rows that cannot be scored are excluded and counted**, never silently absorbed.
5. **No hyper-parameter search, no architecture change, no target change.** Any of these makes
   it a different experiment requiring a new gate.

---

## 3. Overlap adjustment — stated before the numbers

Predictions are daily; the horizon is 5 trading days. Consecutive dates therefore share four
fifths of their return window, and the naive t-statistic is inflated by roughly **√5 ≈ 2.24**.

**All t-statistics below are overlap-adjusted:** `t_adj = t_raw / √5`.

This is fixed now precisely because it is the number most easily argued away later. For
reference, Branch B's h10 IC carried a raw t of +4.94, which is **+1.56 adjusted**.

---

## 4. PRIMARY criteria — all four must hold

Computed per prediction date (minimum 20 stocks), summarised over the date-level series.

| # | criterion | threshold |
|---|---|---|
| P1 | mean cross-sectional IC | **≥ +0.010** |
| P2 | overlap-adjusted IC t-statistic | **≥ +2.00** (raw ≥ +4.47) |
| P3 | share of test dates with IC > 0 | **≥ 53%** |
| P4 | sign consistency: mean IC > 0 in **both** halves of the test period | both positive |

**Why these levels.** P1 sits just below Branch B's pooled IC (+0.0150 to +0.0187) — Branch C
need not beat Branch B, but a signal materially weaker adds nothing the assembler does not
already have. P2 demands significance that survives the overlap correction, which is the check
this project has repeatedly failed to apply. P3 and P4 exist because a mean can be carried by a
handful of dates; V1's spread was positive while its median sat far below its mean, and its
positive-date share was 47.89% — below half.

**V1's corrected baseline, for contrast:** mean IC **−0.0093**, raw t **−1.107**, positive dates
**47.89%**. Every primary criterion currently fails.

---

## 5. SECONDARY criteria — reported, not pass/fail

These do not gate the decision but must be reported in full. A primary pass with poor secondary
results is a narrower finding, not a broader one.

| # | measure | note |
|---|---|---|
| S1 | direction head **balanced** accuracy | 3-class chance is 33.3%; V1 scored **32.09%** |
| S2 | does the head ever predict NO_TRADE? | V1: **zero times in 88,990 samples** |
| S3 | decile long/short spread + adjusted t | V1: +0.787%, and driven by the bottom decile alone |
| S4 | rank correlation with Branch B on shared dates | **additivity** — low correlation means Branch C contributes something Branch B does not |
| S5 | mean predicted vs mean actual return | V1 predicted +0.34% into a −0.30% market |

S1 and S2 matter because the direction head has never been honestly measured — the old
evaluator reported regression *sign* accuracy under the name "directional accuracy" and hid the
fact that the classifier had collapsed to two classes.

S4 is the one result that could rescue a marginal primary outcome: a signal no stronger than
Branch B's but genuinely uncorrelated with it still has assembler value. **That argument is
only admissible if S4 is measured — it may not be asserted from a failing primary result.**

---

## 6. Outcomes

| outcome | condition | consequence |
|---|---|---|
| **PASS** | all four primary criteria | Branch C proceeds: walk-forward validation across folds, then cost and capacity analysis on the same terms Branch B faced |
| **PARTIAL** | P1 and P4 hold, P2 or P3 fails | signal plausible, underpowered. **One** permitted follow-up: walk-forward for more independent dates. No architecture or feature changes. |
| **FAIL** | anything else | Branch C is concluded as a Category C component. Written up like Branch B, no further runs. |

**A FAIL is a real result, not a setback.** Branch B's honest negative economics is the most
useful thing that project produced. The failure mode to avoid is not a negative outcome — it is
a positive one that does not reproduce.

---

## 7. Deliverable

A report stating every primary and secondary number, the checkpoint epoch, the excluded-row
counts, and the verdict — with the metrics JSON alongside so the report can be checked against
its own source. The 518 report was inflated relative to its own evaluation JSON; that check is
now mandatory.

---

**Approved by:** Aryant (approved as drafted, P2 kept at +2.00)
**Date frozen:** 2026-09-02, prior to the training run
**Frozen against:** config `configs/tlstm.yaml`, data cross-check PASS 529/529,
feature cache key `6bc1d508b01427af`, corpus sha `c94348d8aefdc7d7e6ee...`
