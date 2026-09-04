# Branch C — Archived Model (FAILED)

> **This model does not work. It is archived for reproducibility, not for use.**
>
> It failed all four criteria of a decision gate that was frozen before it was
> trained, and a later measurement showed that including it alongside Branch B
> makes Branch B *worse*. Do not deploy it, and do not feed it to the assembler.

The reason it is kept at all is that a negative result is only worth something if
someone can check it. Branch C's first attempt (V1) left no weights behind, so
its conclusions could not be re-derived. These can.

---

## Files

| file | what it is |
|---|---|
| `branch_c_v2_failed.ckpt` | the trained model — **failed**, kept for reproducibility |
| `branch_c_v2_failed.meta.json` | epoch, validation metrics, sha256 |
| `gate_metrics.json` | every primary and secondary number from the gate evaluation |
| `additivity.json` | the S4 measurement against Branch B |
| `training_history.log` | all 16 epochs of training and validation |
| `CHECKSUMS.sha256` | integrity check for every file here |

Verify with:

```bash
sha256sum -c CHECKSUMS.sha256
```

**The `.ckpt` itself is NOT in git.** The repository ignores `*.ckpt` by
convention and is already 2.6 GB, so a 30 MB binary is not committed. The weights
live on disk in this folder and on the training server at
`~/Stock_Predictor/branch-c/artifacts/gate_run/tlstm_prod_v1/model.ckpt`.

Its sha256 is recorded in three committed places — this README, `CHECKSUMS.sha256`,
and `branch_c_v2_failed.meta.json` — so a recovered copy can always be proven to
be the file that produced these results. Everything else here IS committed, so
the numbers stay checkable even if the weights are lost.

---

## Model

| | |
|---|---|
| architecture | transductive LSTM over 7 timeframes (1m, 3m, 5m, 15m, 45m, 1h, 1d) |
| config | `configs/tlstm.yaml` (`tlstm_prod_v1`), unmodified |
| target | `R5 = (close_t+5 − close_t) / close_t` |
| heads | return regression + 3-class direction (DOWN / NO_TRADE / UP) |
| universe | 528 stocks |
| trained | 2020-04-01 → 2024-06-30, seed 42, batch 256 |
| selected | **epoch 6** by validation IC (0.0847), early-stopped at 16 |
| parameters | 2,525,636 |
| sha256 | `a4b3327110fae8be184a8c20c9f878c9174db64060c03991caea077e27aa6a31` |

---

## Why it failed

The gate was frozen in commit `3799ef44` **before** training and scored once
afterwards. All four primary criteria failed:

| # | criterion | threshold | result |
|---|---|---|---|
| P1 | mean cross-sectional IC | ≥ +0.010 | **−0.010868** |
| P2 | overlap-adjusted IC t | ≥ +2.00 | **−0.5320** |
| P3 | % test dates with IC > 0 | ≥ 53% | **42.63%** |
| P4 | IC > 0 in both halves | both positive | **−0.0059 / −0.0158** |

Mean IC is negative, and negative in both halves of the test period. P2 fails on
sign alone, so the strictness of that threshold never mattered.

**The direction head is worse than it looks.** It never predicts `NO_TRADE` —
not once in 89,340 samples, against 10,033 true cases — and its balanced accuracy
of 32.89% sits below three-class chance. The original evaluator concealed this by
reporting regression *sign* accuracy under the name "directional accuracy".

**It is not additive either.** Its rankings are nearly independent of Branch B's
(agreement +0.0229), which is normally the one property that could justify
keeping a weak signal. But blending the two costs **−0.0329 IC** and drops
positive dates from 65.4% to 39.2%. It is independent *noise*, and adding it
dilutes a signal that was working.

---

## What was ruled out

Worth recording, because these are the explanations a future reader would reach
for first:

- **Not a data problem.** The 7-timeframe dataset was verified bar-for-bar
  against Branch B's daily corpus: 529/529 stocks, 679,676 dates, close and
  volume. Repairing 253,261 duplicate rows and 72 wrongly-deleted bars beforehand
  moved the result *marginally worse*, not better.
- **Not a broken evaluator.** Metrics come from
  `branch_c/evaluation/cross_sectional_metrics.py`, which returns an explicit
  not-computed reason rather than `0.0` for anything it cannot calculate.
- **Not a truncated run.** Training ran to early stopping; the weights exist and
  the validation history is included.
- **Not an environment difference.** torch 2.6.0+cu124, numpy 1.26.4,
  pandas 2.3.3 — identical on both machines used.

Validation IC peaked at 0.0847 while test IC came in at −0.0109. That gap is
ordinary overfitting to the validation window, not a defect.

---

## Reproducing the result

The checkpoint plus `evaluate_gate.py` in the branch root regenerate every number
above. It needs the 7-timeframe dataset and a feature cache
(`data_pipeline/build_feature_cache.py`, roughly 5 minutes).

```bash
python evaluate_gate.py --checkpoint models/branch_c_v2_failed.ckpt --feature-cache cache/features
```

`measure_additivity.py` regenerates the S4 comparison.

---

## If Branch C is ever revisited

The frozen gate is explicit: no further architecture, feature, or
hyper-parameter attempt is authorised under it, and a new attempt is a new
experiment requiring its own pre-registration.

The evidence says the limit is informational rather than architectural. Branch C
reads the same price-and-volume source as Branch B at seven timeframes — a
different view of the same information, not new information. Branch B reached
the same ceiling from a different direction and concluded that IC would need to
roughly triple, which no architecture or portfolio change achieved.

A new attempt should therefore begin with a **new input**, not a new model.

Full analysis: `../BRANCH_C_GATE_RESULT.md`. Frozen criteria:
`../BRANCH_C_PREREGISTERED_GATE.md`.
