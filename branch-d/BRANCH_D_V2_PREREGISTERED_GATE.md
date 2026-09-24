# Branch D v2 — Pre-Registered Decision Gate

**Status: FROZEN 2026-09-24, before any v2 training run on real data.**
**No criterion in this document may be changed. A revision is a new experiment.**

Before this was written, v2 had touched real data only to check that the largest
timeframe (3m) fits in GPU memory and how long a training step takes — 50 steps, loss only,
no evaluation of any kind.

## Disclosure — read this before reading any v2 result

v2's design comes from what v1 and its diagnosis showed on **these same test periods**
(2023 H1 → 2026-01): that up/down is mostly market direction, that short-term reversal is
the one stock-level pattern, that the v1 graph drowned it, and that heavyweight moves spill
over. Those findings were read off the very folds v2 is scored on. There is no clean,
unseen stretch of data left (the macro series end 2026-01-29; stock coverage collapses after
March 2026). **A v2 PASS is therefore weaker evidence than v1's FAIL was**, and should be
confirmed on data collected after 2026-01 before any money relies on it. G3 (must beat the
reversal rule) exists partly for this reason: reversal is the pattern the diagnosis found,
so beating it is the part of a pass the diagnosis could not have handed to v2.

## 1. What is being tested

**One run per timeframe. Not a search.**

| item | value |
|---|---|
| config | `configs/v2.yaml` (`branch_d_v2_relational`), unmodified |
| timeframes | 3m, 5m, 15m, 45m, 1h, 1d — each judged on its own |
| target | next bar's **abnormal** return (stock minus cap-weighted market) > 0; intraday labels never cross the overnight gap |
| model | `RelationalGCN`: 2 layers (16, 32), self path + one weight matrix and one learned gate per relation (`branch_d/model_v2.py`) |
| relations | heavyweight → peers (directed, size-weighted), commodity/currency driver, macro → stock (crude, gold, USDINR; directed), sectoral index (size lists excluded), industry, sector, co-movement — all fixed per fold from training-time data (`branch_d/data/relations.py`) |
| features | last 15 bars of abnormal return and of log relative volume (÷ training volatility, clip ±5) + previous-day industry weight |
| data | repaired calendar 2021-01-01 → 2026-01-29 (`branch_d/data/quality.py`), 13 unreliable companies excluded; bars from `branch-c/data/<tf>/` |
| variants | `full` (all relations) and `no_graph` (self path only), each retrained; plus the reversal rule (score = −current abnormal return), untrained |
| seeds | 42, 43, 44; test scores are the mean of the three |
| training | Adam 1e-3, 64 bars per batch, ≤ 20,000 bars sampled per epoch, ≤ 30 epochs, patience 5 |
| checkpoint | best **validation** cross-sectional AUC (test never consulted) |
| folds | the 6 walk-forward folds of v1: test 2023H1, 2023H2, 2024H1, 2024H2, 2025H1, 2025-07-01→2026-01-28; 6-month validation; 5-trading-day embargo |

**Inputs (gitignored, fingerprinted):**

| input | fingerprint |
|---|---|
| `branch-b/data/full_daily_corpus.parquet` | sha256 `c94348d8…d3145c` |
| `data/macro/{CRUDE_OIL,GOLD,USDINR}.csv` | `a33ea65c…`, `f547b0d9…`, `78d044ad…` (as in v1) |
| `artifacts/relations/shares_outstanding.csv` | sha256 `927143df…56b6b3a8` |
| `artifacts/relations/index_membership.csv` | sha256 `03a1a708…0e93093b` |
| `branch-c/data/{3m,5m,15m,45m,1h,1d}/` | 529 files each; size/mtime manifests `e651570e`, `d5176971`, `f136bd04`, `db5d4e34`, `e9cee52f`, `84e85cd4` |

## 2. Rules binding this run

1. Each fold's test bars are scored once, after checkpoints are chosen on validation.
2. Metrics come only from `branch_d/evaluation/metrics.py` (`xs_auc_per_bar`: NaN, never
   0.5, where a bar has fewer than 20 scored stocks or only one class).
3. The gate is computed only by `branch_d/evaluation/gate_v2.py` with the constants below.
4. No hyper-parameter search, no architecture, relation, feature or target change. A
   timeframe that fails stays failed.
5. `full`, `no_graph` and the reversal rule are scored on identical test bars and stocks.

## 3. Criteria — per timeframe

Metric: **cross-sectional AUC** — for each test bar, the AUC of the score against "beat the
market next bar" across stocks; averaged over bars. Pooled = over all test bars of all folds.

| id | question | pass condition |
|---|---|---|
| **G1** | any stock-ranking signal? | pooled xs-AUC ≥ **0.505** and > 0.500 in ≥ **5 of 6** folds |
| **G2** | do the relations earn their keep? | `full` beats `no_graph` in ≥ **5 of 6** folds and pooled gain ≥ **0.002** |
| **G3** | more than a known one-liner? | `full` beats the **reversal rule** in ≥ **5 of 6** folds and pooled gain ≥ **0.002** |

**A timeframe PASSES only if G1, G2 and G3 all pass.** Six timeframes are tested, so one
pass on its own would not be conclusive; the result document will say how many passed and
whether they cluster (e.g. only the short timeframes, as the spillover study would predict).

Reported, not gating: top-minus-bottom-decile next-bar spread (bps) for `full` and reversal,
set against trading costs; learned relation gates; the xs-AUC drop when each relation (and
the macro inputs) is switched off at inference in the `full` model.

## 4. What is realistic

The spillover study found next-bar effects of 0.5–1.6 bps on 3m–15m and none at 1h/1d;
reversal alone reached xs-AUC ≈ 0.52 on daily data. Several timeframes failing G3 is the
most likely outcome and will be reported as it is.

## 5. Known limitations, stated before the numbers

- Everything in v1's gate §5 still applies (macro coverage only crude/gold/USDINR as price
  series; survivorship in the stock list; `sub_industry` mostly Unknown; static graph per fold).
- Sector, industry and sectoral-index labels are today's snapshot. Sector-index membership is
  mostly stable, and size indices — which are not — are excluded.
- Share counts before 2022-07 are back-filled from the earliest figure (weights only).
- Macro series are daily; on intraday timeframes a macro node's input is constant within a day.
- Missing bars are zero-filled; a stock is scored only when ≥ 80 % of its 15-bar window traded.
