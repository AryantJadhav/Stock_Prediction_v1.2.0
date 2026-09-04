# Branch C — Final Status

**Status:** closed. No further work planned.
**Role:** none. Branch C does not feed the assembler.
**Model:** `tlstm_prod_v1` — transductive LSTM over 7 timeframes, 5-day horizon.
**Verdict:** **Category C — no reliable out-of-sample signal, and not additive.**

---

## 1. What is delivered and working

Everything below functions correctly. The negative result is a finding, not a
failure of the machinery that produced it.

| component | state |
|---|---|
| 7-timeframe dataset build (529 stocks × 7 = 3,703 files, 7.0 GB) | ✅ |
| Data verified against Branch B — 529/529 stocks, 679,676 dates | ✅ |
| Duplicate-session repair (253,261 rows across 366 stocks) | ✅ |
| OHLC envelope repair (72 wrongly-deleted bars recovered) | ✅ |
| Memmap feature cache — makes the corpus trainable in 17 GB RAM | ✅ |
| Training pipeline (CUDA, 4090 and 3050) | ✅ |
| Corrected cross-sectional evaluator | ✅ |
| Pre-registered decision gate, frozen before training | ✅ |
| Gate evaluation + additivity measurement | ✅ |

---

## 2. What the model does

**Nothing usable.** Scored once against criteria frozen in commit `3799ef44`
before training began:

| # | criterion | threshold | result | |
|---|---|---|---|---|
| P1 | mean cross-sectional IC | ≥ +0.010 | **−0.010868** | ❌ |
| P2 | overlap-adjusted IC t | ≥ +2.00 | **−0.5320** | ❌ |
| P3 | % test dates with IC > 0 | ≥ 53% | **42.63%** | ❌ |
| P4 | IC > 0 in both halves | both positive | **−0.0059 / −0.0158** | ❌ |

190 usable dates, 469.7 stocks per date, 89,340 test rows. Mean IC is negative
and negative in *both halves* — this is not a marginal miss.

The direction head never predicts `NO_TRADE` in 89,340 samples despite 10,033
true cases, and scores 32.89% balanced accuracy against 33.33% chance.

---

## 3. What it also does not do

**It is not usable as a diversifying input either.** This was the last remaining
argument for keeping it, and it was measured rather than assumed:

| | mean IC | t (overlap-adj) | positive dates |
|---|---|---|---|
| Branch C alone | −0.025083 | −1.154 | 36.6% |
| Branch B alone | +0.031243 | +1.834 | 65.4% |
| 50/50 blend | −0.001650 | −0.082 | 39.2% |

Rank agreement between them is +0.0229 — nearly independent. But independence is
not value: **blending costs −0.0329 IC** and drops positive dates from 65.4% to
39.2%. Including Branch C is actively worse than excluding it.

---

## 4. Explanations ruled out

Each of these was the obvious suspect, and each was eliminated with evidence:

| suspect | ruled out by |
|---|---|
| Bad data | Verified 529/529 against Branch B, 679,676 dates, close and volume |
| The known data defects | Repairing them made the result *marginally worse*, not better |
| Broken evaluation | Corrected evaluator; returns explicit not-computed reasons, never `0.0` |
| Truncated training | Ran to early stopping; weights and full history retained |
| Environment difference | Identical torch / numpy / pandas on both machines |
| Post-hoc criteria | Gate frozen and committed before training |

Validation IC peaked at 0.0847; test IC came in at −0.0109. Ordinary overfitting
to the validation window.

### Corroborating evidence from the V1 run

V1 was a separate model — different checkpoint, trained on the *uncorrected*
data — so it is independent of the run above. Three of its diagnostics pointed
the same way, and are recorded here because the V1 reports have since been
removed as superseded:

- **Sector-neutral IC −0.0243, t −3.472 (n = 180).** Once sector exposure is
  removed the ranking is *significantly inverted*. Whatever positive structure
  the raw long/short showed was a sector bet, not stock selection. This was the
  single most adverse V1 result.
- **IC is most negative in the most liquid names** (high-liquidity tercile
  −0.0369 vs low −0.0034). A real signal degraded by microstructure noise would
  show the opposite.
- **No regime shows consistent skill.** Across six volatility and trend regimes
  the sign of IC flips with no coherent pattern.

The underlying numbers remain in `artifacts/evaluation_repair/`
(`breakdowns.json`, `daily_ic.csv`, `corrected_metrics.json`).

---

## 5. Errors found and corrected during development

Recorded because each would have produced a false or unverifiable result:

1. **Duplicated sessions.** 366 stocks held 2025-01-02 and 2026-01-02 twice with
   different prices, doubling volume on naive resample. The naive keep-first rule
   is wrong — about 37% of cases need the lower, split-adjusted copy.
2. **A filter that deleted real bars.** The extract dropped any bar whose
   high/low envelope missed its own open or close, discarding the 09:15 bar of 72
   stocks on 2024-06-25 — a genuine bar whose pre-open auction price sat two
   paise below the session low. Now repaired rather than deleted.
3. **22.7 GB of feature arrays against 17 GB of RAM.** The in-memory path could
   not start. Memmapped `.npy` moved it into the page cache; verified
   byte-identical to the computed path.
4. **V1 had no weights.** Only `.meta.json` sidecars survived, so its conclusions
   could not be re-derived. This run's checkpoint is kept for that reason.
5. **A silent evaluator.** The original reported `0.0` for metrics it had never
   computed, and reported regression *sign* accuracy under the name "directional
   accuracy", hiding a direction head that had collapsed to two classes.
6. **My own key-name bug** in the gate script printed `None` for two secondary
   metrics that had in fact been computed correctly. Corrected before reporting.

---

## 6. Conclusion

Branch C is a **complete, correctly-executed experiment that returned a negative
result.**

- **Do not use it in the assembler**, as a ranking input or a minor one.
- **Do not retrain this configuration.** It has now been run twice — once on
  defective data, once on verified data — with the same outcome.

The limiting factor is information, not architecture. Branch C reads the same
price-and-volume source as Branch B, at seven timeframes: a different view of the
same information, not new information. Branch B reached the same ceiling
independently and concluded IC would need to roughly triple. Any future attempt
should start from a **new input**, not a new model.

The pre-registration is what makes this trustworthy. The criteria were fixed and
committed before any number existed, so nothing here was chosen after seeing the
outcome — which is how this project previously produced an experiment report that
overstated IC by 17.5%.

---

## 7. Key artifacts

```
models/                                  archived checkpoint + checksums + README
models/branch_c_v2_failed.ckpt           sha a4b3327110fae8be… (epoch 6)
BRANCH_C_PREREGISTERED_GATE.md           frozen criteria, commit 3799ef44
BRANCH_C_GATE_RESULT.md                  full result, commit 718b2fba
artifacts/gate_run/gate_evaluation/      metrics, predictions, per-date IC
artifacts/gate_run/additivity/           S4 measurement, commit 5d46a8c6
evaluate_gate.py                         scores a checkpoint against the gate
measure_additivity.py                    S4 comparison
cross_check_branch_b.py                  the 529-stock data verification gate
data_pipeline/build_feature_cache.py     memmap cache builder
data_pipeline/dedupe_and_resample.py     duplicate-session repair
data_pipeline/rebuild_stocks.py          targeted rebuild from MySQL
data/                                    verified 7-timeframe dataset (7.0 GB)
```

The 22 GB feature cache was deleted after closure; it rebuilds in about five
minutes from `build_feature_cache.py`.
