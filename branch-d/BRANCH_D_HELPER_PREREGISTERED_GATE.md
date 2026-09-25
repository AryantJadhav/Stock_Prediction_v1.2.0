# Branch D as a helper to Branch B — Pre-Registered Gate

**Status: FROZEN before any Branch D score was joined to Branch B.**
**No criterion in this document may be changed. A revision is a new experiment.**

Branch D v2 failed as a stand-alone model ([`BRANCH_D_V2_GATE_RESULT.md`](BRANCH_D_V2_GATE_RESULT.md)).
The question here is different: **does Branch D's score make Branch B's stock ranking
better when the two are combined?** Branch B is the only branch with a working signal and
the only one feeding the assembler ([`../branch-b/BRANCH_B_FINAL_STATUS.md`](../branch-b/BRANCH_B_FINAL_STATUS.md)).
The method is the one Branch C's additivity test used (`branch-c/measure_additivity.py`):
per-date rank IC of an equal-weight rank blend against Branch B alone.
Computed only by `helper_additivity.py`; D's scores come from `export_test_scores.py`.

## 1. What is tested

| item | value |
|---|---|
| Branch B | walk-forward out-of-sample predictions, `branch-b/artifacts_walkforward/fold_{1..4}_scored.parquet` (expanding window, B's headline) — **primary**; `artifacts_walkforward_fixed/` (fixed window) — robustness. Read only. |
| Branch B score | `p{h}`: predicted cumulative return, origin = `date` (last known close) |
| outcome | `a{h}`: realised return from the close of `date` to the close `h` days later (as B's own evaluation) |
| Branch D score | the v2 **1d `full`** model (all relations), 3-seed mean probability, from the saved fold checkpoints `models/v2/branch_d_v2_relational/1d/foldN/` on each fold's own test period. No retraining, nothing fitted here. |
| timing | D's score on day *t* uses bars up to the close of *t* and predicts *t*+1 — the same information set as B's origin *t*. Joined on (company_id, date). |
| rows | dates on Branch D's repaired calendar where both scores exist; rows with `a{h}` exactly 0 dropped (B's placeholder for a missing price); ≥ 20 stocks per date |
| blend | `(rank_pct(B) + rank_pct(D)) / 2` within each date — fixed, no weight fitted |
| horizons | **h1 primary** (D predicts one day ahead); h5 and h10 reported, not gating |
| blocks | Branch B's four test folds (2023-05→12, 2024-05→12, 2025-05→12, 2026-01) |

## 2. Criteria (h1, expanding-window Branch B)

Metric: Spearman IC per date between score and `a1`; averaged over dates.

| id | question | pass condition |
|---|---|---|
| **H1** | does the blend beat B alone? | mean(IC_blend − IC_B) ≥ **+0.002** and paired t-statistic of the per-date difference ≥ **2.0** |
| **H2** | consistently? | blend ≥ B in ≥ **3 of 4** blocks (every block that has ≥ 10 overlap dates counts; if fewer than 4 count, all counted blocks must pass) |
| **H3** | not an artefact of one B run? | the same blend − B difference is > 0 with the fixed-window Branch B |

**PASS only if H1, H2 and H3 all pass.** Only then is Branch D wired into the assembler as
an input.

## 3. Reported, not gating

- The same numbers for the D `no_graph` model and for the reversal rule (−today's abnormal
  return): if those help as much as D `full`, the help comes from short-term reversal,
  not from the relations, and the result will say so.
- h5 and h10; top-liquidity-quartile rows (Branch B's `liq_pct` ≥ 0.75); rank agreement B vs D.

## 4. Known limitations, stated first

- Branch B's `a{h}` comes from B's corpus, which has the date-swap defect; restricting to
  D's repaired calendar removes phantom dates but not every bad price.
- D was designed after looking at these test periods (see the v2 gate disclosure); B was
  not designed with D in mind. A pass would still need confirming on data after 2026-01.
- D's test periods (from 2023-01) and B's (from 2023-05) overlap only partly; fold 4 of B
  overlaps D only up to 2026-01-28.
