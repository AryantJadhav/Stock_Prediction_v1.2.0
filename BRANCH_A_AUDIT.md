# Branch A — Audit

**Date:** 2026-09-03 (revised — see §0)
**Scope:** code, data path, artifacts, and evaluation methodology. No training was run
and nothing was modified.

---

## 0. Correction to the first version of this audit

The first version of this document led with "Branch A has never produced a trained model."
**That was wrong.** Branch A completed a full training run:

```
FINISHED: 523 trained, 2551 skipped, 6 failed in 38.7h
disk reclaimed: 762.7 GB of TFRecords
```

The error was one of method, and worth recording. I inspected
`branch-a-artifacts/test_100k/` and found an empty `models/` directory and a log file
containing 203 repeated banners and nothing else, and concluded from that pair that the job
had crash-looped. Two things were true that I did not check:

1. **The empty `models/` directory is the design working.** The per-company cycle is
   build → train → upload to Drive → delete local. Models are *supposed* to leave the
   machine. Emptiness is success, not failure.
2. **The real output went to the container's stdout, not the file.** `docker logs` holds
   34,195 lines including per-model evaluation reports. The 203 banners were early
   restarts before the run that succeeded.

The lesson is narrow and general: an absent artifact is evidence of nothing until you have
checked where the artifact was supposed to go. I had even flagged Docker's root-owned-output
problem earlier in this project and still read a container's file output as if it were the
whole record.

**Everything in §3–§7 below survives the correction, and matters more now** — because
models were trained and 317 of them were declared "usable" on splits that leak.

---

## 1. What Branch A is

A GAF-CNN tactical classifier. A window of 60 completed bars becomes two Gramian Angular
Field channels (GASF/GADF); the model predicts `BEARISH` / `NEUTRAL` / `BULLISH` for a
forward horizon. Six timeframes (3m, 5m, 15m, 45m, 1h, 1d), trained per company from
TFRecord shards built out of MySQL, one company at a time, with models uploaded to
`gdrive:branch-a/models/<SYMBOL>`.

---

## 2. What it actually achieved

| | |
|---|---|
| companies trained | **523** |
| models attempted | 3,138 |
| models skipped (below the 5,000-window floor) | 2,551 |
| failed | 6 |
| wall time | **38.7 h** |
| TFRecords built and reclaimed | 762.7 GB |
| models location | Google Drive, `gdrive:branch-a/models/` |

Aggregate results across the **332 model reports** retained in the container log (the
remainder rotated out):

| metric | median | mean | p10 | p90 |
|---|---|---|---|---|
| test accuracy | 0.6155 | 0.6067 | 0.4935 | 0.7081 |
| **balanced accuracy** | **0.4182** | 0.4255 | 0.3658 | 0.5014 |
| macro F1 | 0.4022 | 0.4041 | 0.3283 | 0.4823 |
| trivial (always-majority) macro F1 | 0.2833 | 0.2835 | 0.2780 | 0.2892 |
| **lift over trivial** | **1.43×** | 1.42× | 1.18× | 1.69× |
| **BEARISH precision** | **0.1815** | 0.2020 | 0.1380 | 0.2990 |
| **BULLISH precision** | **0.2400** | 0.2436 | 0.1550 | 0.3460 |

317 of 332 were labelled `usable`; 15 `UNUSABLE`. Only 7 of 332 scored at or below
three-class chance.

**Read carefully, this is a modest positive with an unusable shape.** Balanced accuracy of
0.42 against 0.33 chance is a real edge and macro F1 beats the trivial baseline by 1.43×.
But the two classes you would actually trade on carry **18% and 24% precision**: when the
model says BULLISH, it is wrong roughly three times in four. The accuracy comes
overwhelmingly from NEUTRAL, the class you do not act on.

---

## 3. Finding 1 — the production path leaks train into validation (CRITICAL)

Two splitters exist:

| file | function | purging | embargo | used by |
|---|---|---|---|---|
| `phase1_tfrecord_builder.py` | `purged_split()` | ✅ | ✅ | **phase1 only** |
| `tfrecord_builder.py` | `split_for_index()` | ❌ | ❌ | **contextual + resumable builders** |

```python
def split_for_index(index: int, total: int) -> str:
    ratio = index / total
    return "train" if ratio < 0.70 else "validation" if ratio < 0.85 else "test"
```

`resumable_contextual_tfrecord_builder.py:39` — the builder that produced the 38.7-hour
run — calls exactly this.

**The codebase diagnoses its own bug.** From `purged_split`'s docstring:

> Windows are built with stride 1, so window i and window i+1 share 59 of 60 bars. A plain
> chronological cut at 70% therefore puts near-identical windows on both sides of the
> boundary. Worse, window i is labelled from bar `i + window_size - 1 + horizon`, so the
> last (window_size + horizon) training windows are labelled using bars that belong to
> validation. The model is scored on data it partly trained on, and every metric is
> optimistic by an unknown amount.

Someone found the leak, wrote the fix, applied it to phase1 — and the path that trained all
523 companies still uses the unpurged splitter. The docstring prices the fix at roughly 250
windows of 37,000 at 15m: **under 1% of the data.**

**Consequence: every number in §2 is optimistic by an unknown amount.** Not necessarily by
a lot — the leak is concentrated at two boundaries — but "unknown" is the operative word,
and 317 `usable` verdicts were issued against it.

---

## 4. Finding 2 — duplicate bars resolved by the rule known to be wrong (HIGH)

`validate_ohlcv()` drops duplicate timestamps with `keep="first"`.

This is the same defect already resolved in Branches B and C: 452 of 529 stocks carry two
complete recordings of 2025-01-02 and 2026-01-02 with **different prices**. Branch B
established that keep-first is wrong — about **37% of cases need the LOWER-priced copy**,
the split/bonus-adjusted one, to keep the series continuous.

For GAF the consequence is sharper than elsewhere:

1. keep-first retains the unadjusted copy for ~37% of affected stocks, creating a **fake
   price discontinuity**;
2. `window_signal()` takes log returns, so that becomes one enormous return;
3. `scale_to_unit_interval()` normalises each window by **its own min and max** — so the
   spurious value sets the scale and compresses every genuine return toward zero;
4. at stride 1, ~60 windows per affected stock per timeframe are corrupted at each date.

The per-window normalisation that makes the encoding leak-safe is exactly what makes it
fragile to a single bad bar.

The current code is a real improvement on its predecessor — the comment records that
raising on duplicates previously "silently discarded the ENTIRE company (all six
timeframes)", biasing the universe toward thinly-covered small caps. The handling is
better; the resolution rule is still wrong.

---

## 5. Finding 3 — the label threshold sits below the cost floor (HIGH)

Every builder defaults to `--threshold 0.001` (10 bps) with `--horizon-bars 1`.

Branch B established realistic NSE all-in costs of **15–30 bps** — the finding that made
Branch B economically sub-marginal despite a statistically real signal.

So `BULLISH` means "moved more than 10 bps", while trading it costs 15–30 bps. Combined
with the measured precision, acting on the signal means: right about **24%** of the time,
and even then the move only clears costs if it happens to be 2–3× the labelling threshold.
On a 3-minute bar with `horizon_bars=1`, a 10 bps move is largely microstructure noise.

The README anticipates this — "tune that only after including your actual costs and
slippage" — but the default was never changed, and the default is what the 38.7-hour run
used.

**This is a design decision, not a bug.** At 10 bps the model is being asked to predict
something that cannot be traded profitably even when it is right.

---

## 6. Finding 4 — no adjustment for overlapping windows (MEDIUM)

Windows are built at stride 1, so consecutive examples share **59 of 60 bars**. Test sets
therefore consist of near-duplicate examples and their **effective sample size is roughly
N/60**.

Nothing in the evaluation adjusts for this. A "15,564 test window" figure is closer to ~260
independent observations. Confidence intervals are understated by roughly √60 ≈ 7.7×, which
is the difference between a 1.43× lift that means something and one that is noise.

This is the same error corrected in Branch C, where daily predictions over a 5-day horizon
required dividing t by √5. Branch A's overlap is twelve times worse and is unadjusted.

---

## 7. Finding 5 — `liquidity.csv` is stale (LOW)

Generated 2026-08-08. Reports `last_day = 2026-12-03` for hdfcbank and reliance — after
today — while MySQL's actual maximum for reliance is **2026-04-08**, and claims 1,493
trading days against 1,490 in the verified data. Row counts match exactly (557,134), so it
scanned the same table before the future-date cleanup. It feeds universe selection and
should be regenerated.

---

## 8. What Branch A does well

- **The GAF encoding is genuinely leak-safe** — `scale_to_unit_interval` uses only the
  window's own min and max, avoiding the classic global-scaling mistake.
- **Labels are correctly future-dated** — `make_examples` labels window `[start:end]` from
  `closes[end-1]` to `closes[end-1+horizon]`, strictly after the input.
- **A 5,000-window floor skips undersized cells** rather than training them: 2,551 of 3,138
  models were skipped with "a model trained on this would be arbitrary, not merely weak."
  That is real discipline, and rare.
- **Results reporting compares to a trivial baseline** as a *ratio*, with the code
  explaining why an absolute gap misleads across different class balances.
- **The resume design is genuinely good** — disk state as source of truth rather than a
  saved cursor, a subprocess per model to bound TensorFlow's GPU leak, and deletion gated
  on *verified* upload. 38.7 hours of unattended work with 6 failures out of 3,138.
- **`purged_split` is correct and well-reasoned**, with the Lopez de Prado citation.

The engineering here is careful. The gap is between what was worked out and what the
running code calls.

---

## 9. Verdict

**Branch A has a real but weak and unverified signal, and is not tradeable as it stands.**

| | |
|---|---|
| trained models | 523 companies, ~587 models kept |
| balanced accuracy | 0.42 median vs 0.33 chance — a genuine edge |
| lift over trivial | 1.43× median |
| **directional precision** | **18% BEARISH / 24% BULLISH — the classes you would trade** |
| **splits** | **leak; every metric optimistic by an unknown amount** |
| **label threshold** | **10 bps, below the 15–30 bps cost floor** |
| **overlap adjustment** | **absent; effective N is ~1/60 of nominal** |

The measured edge is concentrated in the class you do not act on. Before the leak and
overlap issues are corrected, the size of even that edge is unknown.

---

## 10. What it would take

1. **Point the production builders at `purged_split`.** The fix exists, costs under 1% of
   the data, and is a one-line import plus its call site. Until this is done, no Branch A
   number can be trusted.
2. **Adopt Branch B's `resolve_duplicate_bars`** in place of `keep="first"` — one
   implementation of that rule across all three branches, as Branch C now does.
3. **Decide the threshold on economics.** 10 bps cannot be traded against 15–30 bps costs.
   If it must rise to 30 bps, the label distribution changes completely and the design
   should be re-examined before spending another 38.7 hours.
4. **Report an overlap-adjusted interval**, or subsample windows at stride ≥ 60 so the
   nominal and effective sample sizes agree.
5. **Pre-register a gate and re-run**, as Branch C did — with a decision rule stated in
   terms of directional precision at a tradeable threshold, not macro-F1 lift, since lift
   over a trivial baseline is what 317 `usable` verdicts were issued on.

Items 1–2 are mechanical and cheap. **Item 3 is the decision that determines whether a
re-run is worth 38.7 hours**, and it should be settled before the GPU is booked.

---

## 11. Evidence

```
docker logs branch-a-test-100k                   34,195 lines; 332 model reports;
                                                 "FINISHED: 523 trained ... in 38.7h"
branch-a-artifacts/test_100k/train-all.log       203 early restarts (not the real record)
branch-a-artifacts/test_100k/models/             empty BY DESIGN (upload-then-delete)
gdrive:branch-a/models/<SYMBOL>                  the trained models
branch-a/liquidity.csv                           stale 2026-08-08, future last_day
app/tfrecord_builder.py:150                      split_for_index -- no purge, no embargo
app/tfrecord_builder.py:~85                      duplicates keep="first"
app/phase1_tfrecord_builder.py:55                purged_split -- correct, unused
app/resumable_contextual_tfrecord_builder.py:39  calls the unpurged splitter
app/features.py:50                               per-window normalisation (correct)
app/features.py:88                               labels strictly after window (correct)
```
