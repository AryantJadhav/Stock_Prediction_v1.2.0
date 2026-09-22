# Branch C — Gate Result: FAIL

**Run date:** 2026-09-02
**Gate frozen:** 2026-09-02, commit `3799ef44`, sha256 `67ac1e63164b92bc…` — **before** training
**Verdict:** **FAIL** — all four primary criteria fail. Branch C is concluded as a
Category C component.

---

## 1. Primary criteria — 0 of 4 pass

Test set touched once, after the checkpoint was selected on validation IC.

| # | criterion | threshold | result | |
|---|---|---|---|---|
| P1 | mean cross-sectional IC | ≥ +0.010 | **−0.010868** | ❌ |
| P2 | overlap-adjusted IC t | ≥ +2.00 | **−0.5320** (raw −1.1896 ÷ √5) | ❌ |
| P3 | % test dates with IC > 0 | ≥ 53% | **42.63%** | ❌ |
| P4 | IC > 0 in both halves | both positive | **−0.00590 / −0.01583** | ❌ |

Not a marginal miss. Mean IC is **negative**, and negative in *both* halves of the test
period. P2 fails on sign alone — the overlap adjustment never becomes the deciding factor.

**Supporting detail:** 190 usable dates (8 skipped as thin), 469.7 stocks/date,
89,340 test rows, 0 dropped non-finite. Median IC −0.0181, IC IR −0.0863, p = 0.236.

The signal is not distinguishable from zero, and what tilt exists points the wrong way.

---

## 2. The decisive comparison: clean data did not help

V1 was trained on data carrying the duplicate-session defect and the dropped opening bars,
and evaluated by a broken evaluator. That was the stated reason to rerun. The data is now
verified bar-for-bar against Branch B (529/529, 679,676 dates).

| | V1 (corrupt data) | this run (verified data) |
|---|---|---|
| mean IC | −0.0093 | **−0.0109** |
| raw IC t | −1.107 | **−1.190** |
| % positive dates | 47.89% | **42.63%** |
| direction balanced accuracy | 32.09% | **32.89%** |
| NO_TRADE ever predicted | never | **never** |

**The result is unchanged — marginally worse.** The V1 verdict was not an artifact of the
data defects. Fixing 253,261 duplicate rows and 72 deleted bars moved nothing, which is
itself the cleanest evidence that the ceiling here is informational, not data quality.

---

## 3. Secondary measures — reported in full

| | measure | result |
|---|---|---|
| S1 | direction head balanced accuracy | **32.89%** vs 33.33% three-class chance — below chance |
| S2 | NO_TRADE ever predicted | **0 times in 89,340 samples** (10,033 true cases) |
| S3 | decile long/short spread | mean +0.978%, median +0.037%, raw t +3.26 (**adjusted +1.46**), 51.6% positive dates |
| S5 | mean predicted vs actual | **+0.553%** predicted into a **−0.293%** market |

**S3 contradicts the IC, and the contradiction is instructive.** Top decile +0.105%,
bottom decile −0.873%: essentially all of the spread comes from the bottom decile falling,
not the top rising. The model weakly identifies *losers* while ranking non-monotonically —
which is exactly how a positive extreme spread coexists with a negative rank correlation.
The median spread (+0.037%) sits far below the mean (+0.978%), so a handful of dates carry
it. This is the same pattern V1 showed.

**S2 is the clearest single finding.** The direction head has collapsed to two classes and
never emits NO_TRADE, despite 11.2% of truth being NO_TRADE. Balanced accuracy at chance
follows directly. The old evaluator hid this by reporting regression *sign* accuracy under
the name "directional accuracy"; measured properly, the head has no discriminative ability.

**S4 (additivity with Branch B) — measured 2026-09-03. NOT ADDITIVE.**

This was left uncomputed in the original report and has since been closed. Branch B's h5
predictions were compared against Branch C's on the overlapping universe: **72,090 rows,
185 dates, 518 companies, 2025-07-15 → 2026-05-01**, with 153 dates usable for per-date IC.

| | mean IC | t (overlap-adj) | positive dates |
|---|---|---|---|
| Branch C alone | −0.025083 | −1.154 | 36.6% |
| Branch B alone | **+0.031243** | **+1.834** | **65.4%** |
| 50/50 rank blend | −0.001650 | −0.082 | 39.2% |

Rank agreement between the two models: mean **+0.0229**, median +0.0029.

**Branch C's rankings are indeed nearly independent of Branch B's — and that turns out not
to help.** Independence was the one property that could have rescued a weak signal: a
diversifying input can earn its place beside a stronger one. But low correlation is not
value, because noise is uncorrelated with everything too. The test that decides it is
whether the combination improves, and blending the two **destroys** Branch B's signal:
IC falls +0.031 → −0.002 (**−0.0329**), positive dates 65.4% → 39.2%.

Branch C is not independent information. It is independent noise, and mixing it in dilutes
a signal that was working.

Note this is a like-for-like comparison: identical rows and dates for both models. On that
shared universe Branch B posts IC +0.031 at 65.4% positive dates against Branch C's −0.025
at 36.6%.

Per the frozen gate this could never have overturned the FAIL, and it does not. It closes
the verdict from the one angle that remained open — the "use it as an assembler input
anyway" fallback is unavailable.

Artifacts: `artifacts/gate_run/additivity/additivity.json`, `per_date.csv`;
script `measure_additivity.py`.

---

## 4. What was verified before the run

Recorded so the negative result cannot later be dismissed as a setup problem:

| | |
|---|---|
| data vs Branch B | cross-check **PASS 529/529**, 679,676 dates, close and volume |
| data transfer to server | **byte-identical**, per-file sha256 across 3,703 files |
| feature cache | byte-identical to the computed path across all 7 timeframes |
| cache key | `6bc1d508b01427af`, identical on both machines |
| environment | torch 2.6.0+cu124, numpy 1.26.4, pandas 2.3.3 — identical both machines |
| config | `configs/tlstm.yaml` unmodified: seed 42, batch 256, 50 epochs, patience 10 |
| checkpoint weights | **present** — sha `a4b3327110fae8be…`, epoch 6, val IC 0.0847 |

Training ran 16 epochs before early stopping; the best validation IC was epoch 6. Validation
IC peaked at 0.0847 and test IC came in at −0.0109 — a gap that is itself ordinary
overfitting to the validation window, not a bug.

Unlike V1, **the weights exist**, so this result is reproducible from the checkpoint.

---

## 5. Verdict and consequence

Per the frozen gate, section 6:

> **FAIL** — anything else → Branch C is concluded as a Category C component. Written up like
> Branch B, no further runs.

**Branch C produces no reliable out-of-sample cross-sectional signal.** It should not feed
the assembler as a ranking input, and no further architecture, feature, or hyper-parameter
attempts are authorised under this gate. A new attempt would be a new experiment requiring
its own pre-registration.

The S4 measurement added on 2026-09-03 closes the last route to a softer reading. The
fallback for a failing signal is normally "keep it as a diversifying input" — but blending
Branch C into Branch B costs **−0.0329 IC** and drops positive dates from 65.4% to 39.2%.
Including it is actively worse than excluding it, so there is no version of this model that
belongs in the assembler.

This is a real result, not a setback. The pre-registration is what makes it one: the
criteria were fixed and committed before the numbers existed, so nothing here was chosen
after seeing the outcome. The alternative — tuning until something looked positive — is how
this project previously produced an experiment report that overstated IC by 17.5%.

**Project status:** Branch B complete (real but economically sub-marginal). Branch C
concluded (no signal, and not additive). Branch A audited 2026-09-03 — see
`../BRANCH_A_AUDIT.md`.

---

## 6. Artifacts

```
artifacts/gate_run/tlstm_prod_v1/model.ckpt              epoch 6, sha a4b3327110fae8be…
artifacts/gate_run/train.log                             16 epochs, full validation history
artifacts/gate_run/gate_evaluation/gate_metrics.json     every primary and secondary number
artifacts/gate_run/gate_evaluation/test_predictions.parquet   89,340 rows
artifacts/gate_run/gate_evaluation/per_date_ic.csv       190 per-date IC values
artifacts/gate_run/additivity/additivity.json            S4: agreement, per-model IC, blend
artifacts/gate_run/additivity/per_date.csv               153 per-date agreement + IC values
measure_additivity.py                                    the S4 script
BRANCH_C_PREREGISTERED_GATE.md                           frozen criteria, commit 3799ef44
evaluate_gate.py                                         the scoring script
```

Report figures are taken directly from `gate_metrics.json`; the 518 report was inflated
relative to its own evaluation JSON, so that cross-check is now mandatory.
