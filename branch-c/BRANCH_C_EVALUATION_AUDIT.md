# Branch C — Evaluation Audit (Phase 1)

**Scope:** audit of the existing evaluation path only. No model, checkpoint, prediction, or
configuration was modified. The original evaluator is left in place and untouched.

**Files audited**

| file | sha256 (first 16) |
|---|---|
| `branch_c/evaluation/metrics.py` | see `artifacts/evaluation_repair/branch_c_v1_evaluation_manifest.json` |
| `branch_c/evaluation/evaluate.py` | ” |
| `branch_c/inference/predict.py` | ” |
| `branch_c/training/dataset.py` | ” |

---

## Answers to the ten audit questions

### 1. How is directional accuracy calculated?

`metrics.py`:

```python
same_sign = (preds * acts) > 0
zero_both = (preds == 0) & (acts == 0)
da = float(np.mean(same_sign | zero_both) * 100.0)
```

It is the **sign agreement of the regression output** against the sign of the realised
return. It is a two-outcome measure with no neutral band.

### 2. How is the predicted return extracted?

`evaluate.py`: `outputs["return_pred"].squeeze(-1)` — the regression head only.

### 3. How is the actual 5-day return calculated?

`sequences.py::_compute_target`:

```python
future = df[df["timestamp"] > prediction_ts]
close_h = future["close"].iloc[horizon_days - 1]
target = (close_h - close_t) / close_t
```

Strictly forward-looking from the prediction timestamp. **Correct — no lookahead.**

### 4. How are timestamps handled?

Collected per batch as strings, then passed only if the length matches the prediction
count; otherwise `None` is passed silently. See problem P2.

### 5. How is IC calculated?

```python
rank_ic, _ = stats.spearmanr(preds, acts)
```

A **single Spearman correlation over the entire pooled test set** — all stocks and all
dates at once. See problem P1.

### 6. How is IC IR calculated?

Only inside the `if timestamps is not None` branch: daily ICs are collected by grouping
on `timestamp.dt.date`, then `ic_ir = mean_ic / std_ic`. The grouping logic here is
correct; the defect is that the branch is skipped silently (P2).

### 7. How is the IC t-statistic calculated?

`t = mean_ic / (std_ic / sqrt(n_days))` over the date-level IC series. Formula is correct.

### 8. How is the positive-IC-date percentage calculated?

`np.mean(np.array(daily_ics) > 0) * 100` — correct, same skipped-branch caveat.

### 9. How is the long-short spread calculated?

```python
q_high_thresh = np.percentile(preds, 80)
q_low_thresh  = np.percentile(preds, 20)
```

**Global percentiles over the whole test set**, not per date. See problem P3.

### 10. How are missing / mismatched timestamps handled?

They are not. The mismatch is swallowed and the affected metrics are reported as `0.0`.
See problem P2.

---

## Problems found

### P1 — The headline `rank_ic` is pooled, not cross-sectional *(critical)*

`spearmanr(all_preds, all_actuals)` mixes two entirely different sources of variation:
whether the model ranks stocks correctly *within* a date, and whether it tracks the
market's level *across* dates. In a trending market a model that merely follows the
market level scores well on pooled IC while having no stock-selection ability at all —
and conversely a genuine ranker can score near zero or negative.

This makes the reported `rank_ic` of **−0.0050** (early-stopped V1) and **−0.0236**
(50-epoch) **uninterpretable as ranking skill**, and **not comparable to Branch B's
date-wise cross-sectional IC**. The same applies to `top_bottom_quintile_spread` (P3).

**Important scope limit on this finding.** The `daily_ics` loop *is* genuinely
cross-sectional — it groups by `timestamp.dt.date` and takes Spearman within each date:

```python
for _, group in df.groupby(df["timestamp"].dt.date):
    if len(group) >= 5 and ...:
        ic_val, _ = stats.spearmanr(group["pred"], group["actual"])
```

So `ic_ir`, `ic_t_stat` and `pct_positive_ic_days` are **valid cross-sectional statistics
whenever they actually run**. P1 applies to `rank_ic` and the quintile spread only.

Two caveats remain on those three: the minimum cross-section is only **5 stocks**, which
is far too thin for a stable per-date rank correlation (the corrected path defaults to
20), and **`mean_ic` itself is never reported** — only its derived ratios — so the raw
effect size is unrecoverable from the stored manifest.

### P2 — Silent metric failure reported as `0.0` *(critical)*

`evaluate.py:53`:

```python
timestamps=all_timestamps if len(all_timestamps) == len(all_preds) else None
```

and `metrics.py` initialises `ic_ir = 0.0`, `t_stat = 0.0`, `pct_positive_ic = 0.0`
before the `if timestamps is not None` guard.

The frozen manifest records **exactly** these three values as `0.0` for
`early_stopped_v1`, while `full_50ep` has non-zero values. That is the signature of the
guard failing: those zeros mean **"never computed"**, not "measured as zero". A reader
concludes the model has no IC stability when in fact the statistic never ran.

### P3 — Long-short spread uses global, not per-date, percentiles *(critical)*

Thresholds are taken across the entire test set, so the "top quintile" can be dominated
by a handful of high-return dates rather than representing a tradeable per-date
selection. The reported spread of ~0.25% is not a cross-sectional long-short result.

### P4 — The 3-class direction head is never evaluated *(major)*

`evaluate_model` collects `return_pred` and `memory_similarity_score` only. It never
reads `outputs["direction_logits"]`, and never reads `batch["direction_target"]`.

Consequently there is **no accuracy, precision, recall, F1, or confusion matrix for
UP / DOWN / NO_TRADE anywhere in the evaluation path**. The headline "directional
accuracy 52.4%" is the *sign of the regression output* (P1's `same_sign`), not the
classifier. The 3-class head is trained but never measured.

### P5 — `stock_id` is discarded during evaluation *(major)*

The dataset emits `item["stock_id"]` and the collate function preserves it, but
`evaluate_model` does not collect it. Per-stock, per-sector and per-liquidity breakdowns
are therefore impossible from the evaluator's output, even though the data is available
one layer down.

### P6 — `Optional` used but not imported *(minor)*

`metrics.py` annotates `timestamps: Optional[...]` while importing only
`Dict, List, Tuple`. Harmless at runtime because `from __future__ import annotations`
defers evaluation, but it would raise under `typing.get_type_hints()`.

### P7 — No minimum cross-section size for the pooled statistics

The daily-IC branch requires `len(group) >= 5`, which is reasonable, but the pooled
`rank_ic` and the quintile spread have no such guard beyond `len(preds) >= 10`.

---

## What the audit does **not** find

The following were checked and are **correct**:

- **No lookahead.** The assessment point is `feat_matrix[-1]` — the last *observed* bar of
  each timeframe. The target reads strictly `timestamp > prediction_ts`.
- **Chronological splits with a real embargo.** `splits.py` assigns train/val/test by date
  and *excludes* the embargo window rather than folding it into a neighbouring split.
- **Real data.** `extract_and_synthesize.py` resamples genuine 1-minute MySQL bars into the
  seven timeframes with session-boundary handling. "Synthesize" is a misleading name for
  resampling; nothing is fabricated.
- **IC IR and t-stat formulas** are correct where they do run.

---

## Consequence

Every headline metric in the V1 freeze manifest is affected by at least one of P1–P4.
The reported figures are not wrong arithmetic — they are **the wrong statistics for the
question being asked**. Branch C's out-of-sample ranking ability is, at present,
**unmeasured** rather than measured-and-poor.
