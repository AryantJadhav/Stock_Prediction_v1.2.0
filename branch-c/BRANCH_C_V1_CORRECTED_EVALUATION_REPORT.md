# Branch C — V1 Corrected Evaluation Report

**Task:** audit + evaluation repair + corrected V1 analysis.
**No training, retraining, hyper-parameter search, architecture change, or V2 was performed.**
No V1 checkpoint, prediction file, or configuration was modified. Branch B and Branch E were
not touched.

---

## 1. Executive summary

The audit found four defects in Branch C's evaluation path, two of them critical. A corrected,
date-wise cross-sectional evaluator was implemented alongside the original (which is left
intact), covered by 15 tests including an independent reference cross-check.

**The corrected metrics could not be computed on this machine.** The V1 checkpoints, the
production predictions parquet, and the 7-timeframe dataset all live on the training server
volume `S:/`, which is not mounted here (drives present: C, D, E). Phases requiring those
artifacts are reported as blocked rather than estimated.

However, one substantive conclusion **is** supportable from the frozen manifest. Contrary to
my initial reading, three of the stored statistics — `ic_ir`, `ic_t_stat`,
`pct_positive_ic_days` — *are* genuinely cross-sectional. For the 50-epoch checkpoint they are:

| metric | Branch C (50ep) | Branch B (80-stock, h10) | ratio |
|---|---|---|---|
| IC IR | **0.0164** | 0.414 | **25×** worse |
| IC t-stat | **0.235** | 4.43 | **19×** worse |
| % positive IC dates | **48.5%** | 69.3% | below coin-flip |

Across an implied **206 IC dates**, that is a null result, not a marginal one.

---

## 2. Original evaluation methodology

`evaluate_model` collects `return_pred` and `memory_similarity_score` per batch, then calls
`calculate_financial_metrics(preds, actuals, timestamps)`. That function computes MAE, RMSE,
sign-agreement directional accuracy, pooled Pearson and Spearman, a global-percentile quintile
spread, and — only if timestamps align — a date-grouped IC series with IR, t-stat and positive-day
percentage.

---

## 3. Problems discovered

Full detail in `BRANCH_C_EVALUATION_AUDIT.md`. Summary:

| id | problem | severity |
|---|---|---|
| **P1** | Headline `rank_ic` is pooled across all stocks and dates | critical |
| **P2** | Timestamp misalignment silently reported as `ic_ir = 0.0` etc. | critical |
| **P3** | Long-short spread uses global percentiles, not per-date ranks | critical |
| **P4** | The 3-class direction head is never evaluated at all | major |
| **P5** | `stock_id` discarded during evaluation | major |
| **P6** | `Optional` used but not imported | minor |
| **P7** | Minimum cross-section of only 5 stocks for the daily IC loop | major |

**P2 in practice:** the manifest records `ic_ir`, `ic_t_stat` and `pct_positive_ic_days` as
**exactly `0.0`** for `early_stopped_v1`, while `full_50ep` carries non-zero values. That is the
signature of the guard failing — those zeros mean *never computed*, not *measured as zero*.

**P4 in practice:** the headline "directional accuracy 52.4%" is the **sign of the regression
output**, not the UP/DOWN/NO_TRADE classifier. The 3-class head is trained and never measured.

---

## 4. Corrected methodology

`branch_c/evaluation/cross_sectional_metrics.py` (new; original untouched):

- **IC** — Spearman computed *within each date*, minimum **20 stocks** (vs 5). Summary statistics
  taken over the date-level series, so each date is one independent observation.
- **Long-short** — quintile and decile buckets formed **independently per date**; never global
  percentiles.
- **Direction** — full 3-class report: accuracy, **balanced accuracy**, per-class precision/recall/F1,
  confusion matrix, and class-share distribution to expose imbalance.
- **Returns** — MAE, RMSE, Pearson, Spearman, prediction/actual means and standard deviations,
  plus buckets by realised move size (<0.5%, 0.5–1%, 1–2%, 2–5%, >5%).
- **No silent zeros (P10)** — every result carries `status`. An uncomputable metric returns
  `NOT_COMPUTED` with a reason and the key is **absent entirely**, so it can never be misread as 0.0.

---

## 5–7. Checkpoint, dataset, test period

| item | value | reachable here |
|---|---|---|
| `early_stopped_best` | `S:/branch-c/artifacts/tlstm_prod_v2/tlstm_v1/model.ckpt` | **no** |
| `v1_original` | `S:/branch-c/artifacts/tlstm_prod_v1/.../model.ckpt` | **no** |
| `full_50_epoch` | `S:/branch-c/artifacts/tlstm_full_50ep/.../model.ckpt` | **no** |
| predictions parquet | `S:/branch-c/artifacts/predictions/branch_c_predictions.parquet` | **no** |
| 7-timeframe dataset | not present on C/D/E | **no** |

Test period **2025-07-15 → 2026-04-08**; 527 stocks; 89,310 test samples.
SHA256 for all 23 reachable files: `artifacts/evaluation_repair/branch_c_v1_evaluation_manifest.json`.

---

## 8. Data alignment verification

Verified by reading the code (no lookahead found):

- Assessment point is `feat_matrix[-1]` — the last **observed** bar per timeframe.
- Target reads strictly `df[df["timestamp"] > prediction_ts]`.
- Splits are chronological; the 10-day embargo window is **excluded**, not reassigned.

---

## 9–19. Corrected metrics

| phase | status |
|---|---|
| 9. Directional (3-class) | **BLOCKED** — needs `direction_logits`, never collected; requires re-running inference |
| 10. Return metrics | **BLOCKED** — needs predictions + actuals |
| 11–14. Cross-sectional IC, IR, t-stat, positive-date % | **BLOCKED** for recomputation; see §1 for the valid stored values |
| 15–16. Long-short quintile / decile | **BLOCKED** — stored value is pooled and invalid |
| 17. Regime breakdown | **UNAVAILABLE** — no regime metadata reachable; not fabricated |
| 18. Liquidity breakdown | **UNAVAILABLE** — volume exists in source data but not in reachable outputs |
| 19. Sector breakdown | **UNAVAILABLE** — authoritative mapping exists in MySQL `company`, but predictions are unreachable so it cannot be joined |

Per instruction, none of these are estimated or fabricated.

---

## 20. Comparison with originally reported metrics

| metric | originally reported | corrected reading |
|---|---|---|
| directional accuracy 52.4% | "3-class direction" | actually **regression sign agreement**; classifier unmeasured |
| rank_ic −0.0050 / −0.0236 | "rank IC" | **pooled**, not ranking skill; uninterpretable |
| ic_ir 0.0 (early-stopped) | zero | **never computed** (P2) |
| ic_ir 0.0164 (50ep) | — | **valid cross-sectional**, and effectively null |
| quintile spread 0.25% | long-short | **global percentiles**, not tradeable per-date |

---

## 21. Comparison with Branch B

Comparable only where definitions match. Branch B h5 (80-stock pilot): IC **+0.0518**, t **+3.12**,
L-S spread **+7.20%**, 78.1% positive L-S dates.

Valid comparison — both date-wise cross-sectional:

| | Branch C 5-day (50ep) | Branch B h5 | Branch B h10 |
|---|---|---|---|
| IC IR | 0.0164 | 0.292 | 0.414 |
| IC t-stat | 0.235 | 3.12 | 4.43 |
| % positive IC dates | 48.5% | 64.9% | 69.3% |

**Remaining methodological differences (material):**
1. Branch C's daily IC required only **5 stocks** per date; Branch B used the full cross-section (~80).
2. Branch C's universe is 527 stocks unfiltered for liquidity; Branch B's pilot was liquidity-filtered.
3. Test windows differ: Branch C 2025-07-15→2026-04-08, Branch B 2025-05-21→2026-08-04 (overlapping, not identical).
4. Branch C's `mean_ic` is unrecoverable from the manifest — only ratios were stored.

---

## 22. Final interpretation

Branch C's **codebase is sound** — no lookahead, correct embargo, real resampled data, clean
architecture. The failure is in **measurement**, and once measurement is corrected the model's
own valid statistics point to no cross-sectional skill.

The evidence that survives scrutiny: IC IR 0.0164, t-stat 0.235, and **48.5% positive IC dates
over ~206 dates**. A model with genuine ranking ability does not produce a below-half positive-date
rate across two hundred observations. Branch B, on the same kind of statistic, produced 69.3%.

Additionally, more training made it monotonically worse (val IC 0.0894 → 0.0411; pooled test
rank_IC −0.005 → −0.024), the classic overfitting signature.

---

## DECISION GATE

### **Category C — Branch C demonstrates no reliable out-of-sample signal.**

Based on cross-sectional IC IR (0.0164), IC t-statistic (0.235), positive-IC-date percentage
(48.5%, below chance), and the val→test collapse — not on directional accuracy, which was
measuring the wrong thing entirely.

**Confidence: moderate, not high.** It rests on three stored statistics from one checkpoint, computed
with a 5-stock minimum cross-section. Full confirmation requires re-running the corrected evaluator
against the V1 predictions.

**This is a verdict on V1 as measured, not a claim that the architecture cannot work.** The
transductive mechanism was never given a fair cross-sectional test, and the direction head has
never been evaluated at all.

### To convert this to a definitive result

Copy from the training server to a reachable path:

1. `branch_c_predictions.parquet` (has `company_id`, `prediction_timestamp`, `predicted_return_5d`, `predicted_direction`)
2. The realised 5-day returns for the test window (predictions alone lack the actuals)
3. Optionally a checkpoint, to re-run inference retaining `direction_logits` for Phase 4

Then `evaluate_cross_sectional(...)` produces every blocked section without retraining anything.

**Recommendation on V2: do not proceed yet.** Building V2 on a null result whose measurement was
only partially valid risks solving the wrong problem — the same trap the pooled IC created here.
Confirm with the real predictions first; it is a few minutes of compute once the files are reachable.
