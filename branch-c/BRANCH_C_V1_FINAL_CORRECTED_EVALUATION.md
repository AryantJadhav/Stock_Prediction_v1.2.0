# Branch C V1 — Final Corrected Evaluation

**Evaluation only.** No training, retraining, V2, architecture change, target change, feature
change, or hyper-parameter search. No checkpoint or prediction file was modified. Branch B and
Branch E were not modified.

---

## ⚠ Two blocking caveats, stated up front

### 1. The available predictions are NOT from the requested checkpoint

The task asked for the **early-stopped V1** checkpoint (val IC ≈ +0.0894). The prediction file
carries `model_checksum = 356ef4f769a7…`, which is the **full 50-epoch** run.

| checkpoint on disk | epoch | val IC | val dir acc | weights present | is this the predictions' source? |
|---|---|---|---|---|---|
| `tlstm_prod_v2/tlstm_v1` (**requested**) | 2 | **0.0894** | 0.4811 | ❌ | no |
| `tlstm_prod_v1/tlstm_prod_v1` | 2 | 0.0709 | 0.4561 | ❌ | no |
| `tlstm_full_50ep/tlstm_prod_v2` | 17 | 0.0411 | 0.4666 | ❌ | **yes** |

**No `model.ckpt` weight files are present at all** — only `.meta.json` sidecars. Inference cannot
be re-run, so the requested checkpoint cannot be evaluated. Everything below describes the
**50-epoch model**.

Also note: the "early-stopped" best checkpoint is from **epoch 2**, not the 12 recorded as
`epochs_trained` in the old manifest.

### 2. Realised returns were reconstructed

The prediction file contains no actuals and Branch C's 7-timeframe dataset is absent. Realised
5-day returns were recomputed from the daily corpus resampled from the **same MySQL export**,
using Branch C's own definition `R5 = (close_{t+5} − close_t)/close_t`, forward bar taken strictly
after the prediction timestamp.

**This derivation is validated**, reproducing the original run's own numbers closely:

| | original (50ep) | recomputed | difference |
|---|---|---|---|
| MAE | 0.045858 | **0.045603** | 0.6% |
| RMSE | 0.066581 | **0.066141** | 0.7% |
| directional accuracy | 48.95% | **48.75%** | 0.2 pp |

---

## Steps 1–3 — Artifacts, test period, alignment

| item | value |
|---|---|
| predictions | `branch-c/artifacts/predictions/branch_c_predictions.parquet` |
| predictions sha256 | `17bf88f145c9ca2d5680d226162523b511ded02371e3e6fcd039ab27dc7aea46` |
| documented test period | 2025-07-15 → 2026-04-08 |
| **actual prediction range** | **2025-07-15 → 2026-10-03** |
| prediction dates / companies / rows | 208 / 526 / 89,310 |

**Anomaly:** 483 rows (0.54%) fall **after** the documented `test_end`, and 151 are dated **after
today (2026-08-26)** — future dates that cannot have realised outcomes. These are excluded, not
silently absorbed.

**Alignment audit**

| check | count |
|---|---|
| total predictions | 89,310 |
| no price bar on prediction date | 151 |
| bar present but no +5d forward bar | 169 |
| duplicates (company, timestamp) | **0** |
| NaN / Inf predictions | **0 / 0** |
| **lookahead violations (`date_fwd ≤ date`)** | **0** ✅ |
| **valid matched pairs** | **88,990 (99.64%)** |

Valid range 2025-07-15 → 2026-06-03; 198 dates, 526 companies.

---

## Step 4 — Cross-sectional IC (the headline correction)

Computed **per prediction date**, minimum 20 stocks, summary over the date-level series.

| metric | value |
|---|---|
| **Mean IC** | **−0.009252** |
| Median IC | −0.007953 |
| IC std | 0.115196 |
| **IC IR** | **−0.0803** |
| **IC t-stat** | **−1.1070** |
| IC p-value | 0.2697 |
| **% dates IC > 0** | **47.89%** |
| dates used | 190 (8 skipped as thin) |
| mean stocks per date | 467.8 |

Per-date series saved to `daily_ic.csv`.

Mean IC is **negative but not statistically distinguishable from zero** (p = 0.27). Positive-IC
dates are below half.

---

## Step 5 — Cross-sectional long/short (per-date ranks)

| bucket | top | bottom | mean spread | median | t-stat | % positive dates | n |
|---|---|---|---|---|---|---|---|
| quintile | −0.159% | −0.569% | **+0.410%** | +0.120% | +2.04 | 52.6% | 190 |
| decile | −0.026% | −0.813% | **+0.787%** | +0.273% | +2.61 | 55.8% | 190 |

**This contradicts the IC and deserves care.** The spread is positive and marginally significant,
yet mean IC is negative. Both top and bottom deciles are *negative* — the spread comes almost
entirely from the bottom decile falling harder (−0.813%) rather than the top rising. The model is
weakly identifying **losers**, not winners, and the relationship is non-monotonic (which is why
rank correlation is negative while the extremes separate).

Median spread (+0.273%) is well below the mean (+0.787%), indicating a few dates drive it.

---

## Step 6 — Actual direction head ✅ evaluated

Using the model's **own** `predicted_direction` output, with Branch C's own ±0.5% threshold for truth.

| | value |
|---|---|
| Accuracy | **43.32%** |
| **Balanced accuracy** | **32.09%** |
| Majority class share | 49.70% |

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| DOWN | 0.4781 | 0.5377 | 0.5061 | 44,232 | 49,745 |
| **NO_TRADE** | **n/a** | **0.0000** | **n/a** | 10,009 | **0** |
| UP | 0.3762 | 0.4249 | 0.3991 | 34,749 | 39,245 |

Confusion (rows = truth, cols = predicted DOWN/NO_TRADE/UP):

```
DOWN      [23783,  0, 20449]
NO_TRADE  [ 5977,  0,  4032]
UP        [19985,  0, 14764]
```

**The classifier never predicts NO_TRADE — not once in 88,990 samples**, despite 10,009 true
NO_TRADE cases. Balanced accuracy of **32.09%** is *at* three-class chance (33.3%). The head has
no discriminative ability.

For reference, regression-**sign** accuracy — what the original reported as "directional
accuracy" — is **48.75%**, also below chance.

---

## Step 7 — Return metrics

| metric | value |
|---|---|
| MAE | 0.045603 |
| RMSE | 0.066141 |
| Pearson | +0.011289 |
| Spearman (pooled) | −0.030331 |
| mean predicted | **+0.003363** |
| mean actual | **−0.002960** |
| std predicted / actual | 0.039786 / 0.052909 (ratio **0.752**) |

The model predicts **+0.34%** while the market delivered **−0.30%** — the same bullish location
bias seen in Branch B, in the same bearish regime.

| \|R5\| bucket | n | MAE | RMSE | dir acc |
|---|---|---|---|---|
| <0.5% | 10,006 | 0.024974 | 0.038582 | 48.48% |
| 0.5–1% | 9,598 | 0.025594 | 0.039176 | 48.92% |
| 1–2% | 17,154 | 0.028004 | 0.041328 | 49.28% |
| 2–5% | 32,586 | 0.040798 | 0.053208 | 48.55% |
| >5% | 19,646 | 0.089223 | 0.110094 | 48.67% |

Directional accuracy is ~48.5–49.3% in **every** bucket — no move size where the model performs.

---

## Step 8 — Regime analysis

Causal definition: trailing 20-day cross-sectional median return computed strictly *before* each
prediction date; High Volatility = trailing 20d vol > 1.5× its own trailing 1-year median.

| regime | dates | mean IC | IC IR | dir acc | quintile L/S |
|---|---|---|---|---|---|
| High Volatility | 20 | +0.0311 | +0.210 | 45.61% | +0.900% |
| Sideways | 21 | −0.0322 | −0.277 | 44.92% | −0.129% |
| Strong Bear | 69 | +0.0028 | +0.029 | 49.86% | +0.437% |
| Strong Bull | 34 | +0.0002 | +0.002 | 50.18% | +1.013% |
| Weak Bear | 21 | −0.0709 | −0.588 | 43.62% | −0.517% |
| Weak Bull | 25 | −0.0164 | −0.109 | 52.93% | +0.352% |

No regime shows consistent skill; signs flip across regimes with no coherent pattern.

## Step 9 — Liquidity analysis

Median **daily** volume per stock computed strictly before the test period, split into terciles.

| bucket | stocks | dates | mean IC | IC IR | dir acc | quintile L/S |
|---|---|---|---|---|---|---|
| Low | 175 | 175 | −0.0034 | −0.032 | 49.68% | +0.602% |
| Medium | 173 | 176 | −0.0291 | −0.272 | 48.83% | −0.184% |
| High | 175 | 176 | −0.0369 | −0.285 | 47.80% | −0.006% |

IC is *most negative* in the most liquid names — the opposite of what a genuine signal degraded
by microstructure noise would show.

## Step 10 — Sector analysis

Authoritative mapping from the MySQL `company` table; 413 of 526 stocks mapped.

**Sector-neutral mean IC = −0.024326, IR −0.2588, t = −3.472, n = 180.**

After removing sector effects the ranking is **significantly inverted**. This is the single most
adverse result in the report: whatever weak positive structure exists in the raw long/short is
sector exposure, not stock selection.

## Step 11 — Timeframe analysis

**UNAVAILABLE.** The prediction file contains only aggregate outputs, and no checkpoint weights
exist to re-run inference with per-encoder outputs retained. Not fabricated from aggregates.

---

## Step 12 — Evaluator validation ✅

Independent pandas/scipy reimplementation, agreement to **1e-9 on all eight statistics**:

| statistic | evaluator | independent | match |
|---|---|---|---|
| n dates | 190.00000000 | 190.00000000 | ✅ |
| mean IC | −0.00925159 | −0.00925159 | ✅ |
| IC std | 0.11519566 | 0.11519566 | ✅ |
| IC IR | −0.08031192 | −0.08031192 | ✅ |
| IC t-stat | −1.10702348 | −1.10702348 | ✅ |
| % positive dates | 47.89473684 | 47.89473684 | ✅ |
| quintile L/S | 0.00409661 | 0.00409661 | ✅ |
| decile L/S | 0.00786890 | 0.00786890 | ✅ |

---

## Step 13 — Original vs corrected

| Metric | Original V1 (50ep) | Corrected | Verdict on the original |
|---|---|---|---|
| Rank IC | −0.0236 | — (pooled stat, discarded) | **INVALID** — pooled across dates |
| Mean IC | *not reported* | **−0.009252** | **NEVER COMPUTED** |
| IC IR | 0.016379 | **−0.0803** | valid method, 5-stock minimum too thin |
| IC t-stat | 0.235 | **−1.107** | valid method, thin |
| Positive IC dates | 48.54% | **47.89%** | valid, and closely reproduced ✅ |
| Quintile L/S | 0.00286 | **0.00410** | **INVALID** — global percentiles |
| Decile L/S | *not reported* | **0.00787** | **NEVER COMPUTED** |
| Directional accuracy | 48.95% | **43.32%** (real head) | **MISLABELLED** — was regression sign |
| Balanced accuracy | *not reported* | **32.09%** | **NEVER COMPUTED** |
| F1 (UP / DOWN / NO_TRADE) | *not reported* | 0.399 / 0.506 / **n/a** | **NEVER COMPUTED** |
| MAE | 0.045858 | 0.045603 | **VALID** ✅ |
| RMSE | 0.066581 | 0.066141 | **VALID** ✅ |

---

## Step 14 — Branch B comparison

**Horizon-matched: Branch C 5-day vs Branch B h5.** Both date-wise cross-sectional Spearman IC.

| | Branch C 5-day (50ep) | Branch B h5 (80-stock pilot) |
|---|---|---|
| Mean IC | **−0.0093** | **+0.0518** |
| IC IR | −0.080 | +0.292 |
| IC t-stat | −1.107 | +3.12 |
| % positive IC dates | 47.9% | 64.9% |
| quintile/decile L/S | +0.41% / +0.79% | +7.20% (decile) |

**Remaining methodological differences (material, stated honestly):**

1. **Different universes** — Branch C 526 stocks unfiltered; Branch B's pilot 80 liquidity-filtered.
   Branch C's cross-sections average 468 stocks vs Branch B's ~80, so Branch C's per-date IC is the
   *more* precisely estimated of the two.
2. **Different test windows** — C: 2025-07-15→2026-06-03; B: 2025-05-21→2026-08-04. Overlapping,
   not identical.
3. **Different checkpoints in spirit** — Branch B's is its best; Branch C's available predictions
   are from the *worst* of its three (val IC 0.0411 vs 0.0894).
4. **Reconstructed actuals** for Branch C (validated to within 0.7% on MAE/RMSE).

Caveat 3 matters: this is not Branch C's best foot forward.

---

## Step 15 — Classification

# **C — No reliable out-of-sample signal**

Evidence, weighed together rather than on any single metric:

- **Mean IC −0.0093**, t = −1.107, p = 0.27 — indistinguishable from zero, sign negative.
- **47.9% of dates positive** — below half, across 190 dates averaging 468 stocks.
- **Sector-neutral IC −0.0243, t = −3.472** — significantly *inverted* once sector exposure is
  removed. The long/short spread is sector bet, not selection.
- **Direction head: balanced accuracy 32.09%** = three-class chance; never predicts NO_TRADE.
- **No regime, liquidity bucket, or move-size bucket** shows consistent skill; signs flip without pattern.
- **IC most negative in the most liquid stocks** — inconsistent with a real signal obscured by noise.

The one favourable number — a marginally significant decile spread (+0.787%, t = 2.61) — does not
survive scrutiny: both deciles are negative, the median is a third of the mean, and the effect
disappears under sector neutralisation.

**Confidence: high** for the 50-epoch checkpoint. **Not established** for the early-stopped
checkpoint (val IC 0.0894), which could not be evaluated.

---

## Step 17 — Final answers

**1. Statistically meaningful cross-sectional signal?**
**No.** Mean IC −0.0093, t = −1.107, p = 0.27; sector-neutral IC significantly negative.

**2. Corrected Mean IC:** **−0.009252**

**3. Corrected IC IR:** **−0.0803**

**4. Corrected IC t-stat:** **−1.1070**

**5. % dates with positive IC:** **47.89%** (190 dates)

**6. Corrected long-short spread:** quintile **+0.410%** (t 2.04), decile **+0.787%** (t 2.61) —
both from the bottom bucket falling, and both vanish under sector neutralisation.

**7. Actual direction-head accuracy:** **43.32%**, balanced accuracy **32.09%**. NO_TRADE recall
0.000 — the class is never predicted. (The previously reported 52.4% was regression sign, not the head.)

**8. Does V1 outperform Branch B at the matched h5 horizon?**
**No.** −0.0093 vs +0.0518 mean IC; t −1.107 vs +3.12.

**9. Should we proceed to Branch C V2?**

**Not on this evidence — but the question is not yet fully settled, for one specific reason.**

Against V2: the corrected metrics are decisively null; more training made it monotonically worse
(val IC 0.0894 @ epoch 2 → 0.0411 @ epoch 17); the direction head is degenerate; and the ranking
inverts under sector neutralisation.

The open thread: **the requested early-stopped checkpoint was never evaluated.** It has more than
double the validation IC (0.0894 vs 0.0411) and its weights are not on this machine. It is unlikely
to reverse the verdict — its val IC came at epoch 2, which usually signals noise rather than a
converged signal — but "unlikely" is not "measured".

**Recommendation:** obtain `tlstm_prod_v2/tlstm_v1/model.ckpt`, re-run inference (evaluation only),
and re-run this exact corrected pipeline. That is minutes of work and closes the question properly.
If it also returns null — which I expect — then Branch C's transductive approach has been fairly
tested and failed, and V2 should be justified by a specific diagnosed defect, not by the hope that
more capacity helps.

---

## Machine-readable outputs

`branch-c/artifacts/evaluation_repair/`
- `corrected_metrics.json` — all Step 4–7 results with explicit status fields
- `daily_ic.csv` — the 190-date IC series
- `daily_long_short.csv` — per-date quintile and decile spreads
- `confusion_matrix.json` — full 3-class report
- `breakdowns.json` — regime, liquidity, sector-neutral, evaluator validation
- `matched_predictions_actuals.parquet` — the 88,990 aligned pairs

No existing artifact was overwritten.
