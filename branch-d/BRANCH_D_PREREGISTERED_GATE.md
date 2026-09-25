# Branch D — Pre-Registered Decision Gate

**Status: v2 FROZEN 2026-09-23, before any v2 training run. v1 was frozen at 18:27 IST
and aborted minutes later before producing any result (see Amendment 1).**
**No criterion in this document may be changed. A revision is a new experiment.**

Only synthetic data had touched the code when v1 was written (the unit and smoke tests).
The real corpus had been profiled for coverage and integrity only — no model had been
fitted to it and no test-period number had been seen.

## Amendment 1 — v1 aborted, v2 registered (before any result)

The v1 run was stopped during its first fold. Its log and checkpoints were moved, unread,
to `*_ABORTED_calendar_defect_UNREAD/`. No fold metric was printed to or read by anyone.

**Why.** Its load step warned about gaps, which led to three defects in the shared daily
corpus (and in the `stock_data` minute tables it was built from). All three are also present
in the data Branches B and C used:

1. **177 phantom dates** — mostly weekends, bars for ~3 % of companies. v1 built its calendar
   as the union of all dates, so every other stock looked missing on each one and almost
   every 15-day window was broken.
2. **Day/month-swapped sessions.** Minute-bar counts in six reference stocks show sessions
   stamped on their day/month mirror: onto non-trading days (2020-05-02, 2020-05-03,
   2020-08-01, 2024-02-03) or merged into a real day (2023-12-11 = 435 bars, 2025-01-02 and
   2026-01-02 = 750 bars; the last holds 2026-02-01 prices, i.e. the *future* relative to test
   fold 6). In 2020 many swaps overwrote a real session outright, detectable only by price:
   21 dates in 2020 have a cross-stock median move above 6 %, all on day-of-month ≤ 12.
3. **13 unreliable companies** with ~170 bars each on phantom dates: the five `&` tickers
   (M&M, M&MFIN, J&KBANK, GVT&D, ARE&M), their duplicate `_new` re-ingests (return
   correlation 1.00 with the originals), AKZOINDIA (returns align with the previous day's
   market), GUJGASLTD, LTIM.

**Changes in v2 — data only; model, target, graph rules, splits and criteria are unchanged:**

| change | rule |
|---|---|
| trading calendar | dates with bars for ≥ 50 % of already-listed companies (`branch_d/data/quality.py`) |
| quarantined dates | the swapped/merged sessions above, listed with evidence in `QUARANTINED_DATES` |
| excluded companies | more than 20 bars on phantom dates (exactly the 13 above) |
| window start | **2021-01-01** (was 2020-04-02): 2020's overwritten sessions cannot be repaired structurally. From 2021 every day with a median move > 4 % is a named real event (2021-04-12, 2022-02-24, 2024-03-13, 2024-06-04, 2024-08-05, …) |
| graph returns | `pct_change(fill_method=None)` — a missing day stays missing instead of becoming a zero return |

**Disclosure:** locating defect 2 meant looking at cross-stock price moves on the real
corpus. No model was fitted, no label was compared with any prediction, and every repair
rule is structural (coverage, bar counts, calendar). Result after repair: 515 stocks,
1,253 dates, remaining in-span gaps 0.6 %, largest cross-stock median move 6 % (2024-06-04).

---

## 1. What is being tested

**One run. Not a search.**

| item | value |
|---|---|
| config | `configs/default.yaml` (`branch_d_trnet_macro_v2`), unmodified |
| data window | 2021-01-01 → 2026-01-29, repaired calendar (Amendment 1) |
| architecture | TRNet-style 2-layer GCN, 16 → 32 units, FC head (`branch_d/model.py`) |
| input | per node, the last 15 daily log returns ÷ training-period volatility (clip ±5) |
| target | next-session direction: 1 if `close[t+1] > close[t]`, 0 if lower, unchanged = unlabelled |
| nodes | stocks that traded by the fold's last training date, plus crude oil, gold, USDINR |
| macro timing | macro value on Indian date *t* = last macro close dated strictly before *t*; >7 days stale = missing |
| graph | sector/industry/sub_industry edges; train-only \|corr\| edges (stock–stock ≥ 0.5, any macro pair ≥ 0.15, min overlap 120); curated macro links (weight 0.5) from `branch_d/data/macro_links.py`; Kipf-Welling normalised |
| variants | `full` (as above) · `stock_graph` (no macro nodes) · `no_graph` (identity adjacency) — each retrained, not zeroed |
| seeds | 42, 43, 44; test probabilities are the mean of the three |
| training | Adam 1e-3, no weight decay, 32 dates/batch, max 60 epochs, patience 10 |
| checkpoint selection | best **validation** AUC (validation set only; test is never consulted) |
| folds | 6 walk-forward folds, expanding train, 6-month validation, 5-trading-day embargo |
| test blocks | 2023H1, 2023H2, 2024H1, 2024H2, 2025H1, 2025-07-01→2026-01-29 |

**Inputs (gitignored, so fingerprinted here):**

| file | sha256 |
|---|---|
| `branch-b/data/full_daily_corpus.parquet` | `c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c` |
| `data/macro/CRUDE_OIL.csv` | `a33ea65c9325bbeca587b64223917681290492d06185848b509ceafc895362c9` |
| `data/macro/GOLD.csv` | `f547b0d9f5fd09796be7d157fba39f50493886a7fd01c547f7ac6c4b1ef8335b` |
| `data/macro/USDINR.csv` | `78d044ad98858be798fe938f5b6e7421886061d735dc2604e23b72875ce257c6` |

## 2. Rules binding this run

1. Each fold's test block is scored once, after its checkpoints are chosen on validation.
2. Metrics come only from `branch_d/evaluation/metrics.py`, which returns `None` with a
   reason for anything it cannot compute — never `0.0`.
3. The gate is computed only by `branch_d/evaluation/gate.py` with the constants below.
4. **No hyper-parameter search, no architecture change, no target change, no change to
   the curated links or thresholds.** Lags 7 and 30 (also in TRNet) are not run.
5. All three variants are scored on identical (date, stock) samples; the run aborts if not.

## 3. Criteria

All AUCs are test-set AUCs of the seed-ensembled probability.

| id | question | pass condition | gates? |
|---|---|---|---|
| **G1** | Does the full model carry any signal? | pooled AUC ≥ **0.505** and fold AUC > 0.500 in ≥ **5 of 6** folds | yes |
| **G2** | Do the relations earn their keep? | `full` beats `no_graph` in ≥ **5 of 6** folds and pooled AUC gain ≥ **0.002** | yes |
| **M** | Do the macro nodes add anything? | `full` beats `stock_graph` in ≥ 5 of 6 folds and pooled gain ≥ 0.002 | reported only |

**Verdict: PASS if G1 and G2 both pass, else FAIL.**
- FAIL with G1 failing → *no usable signal*.
- FAIL with G1 passing and G2 failing → *signal, but not from relations* — the same
  network without the graph does as well.

Reported, not gating: TRNet's own accuracy / F-score / MCC at a 0.5 threshold, the
majority-class accuracy beside them, and **cross-sectional AUC** (mean of per-day AUC
across stocks), which separates ranking stocks against each other — what relations should
help — from calling the whole market's direction.

## 4. What is realistic

TRNet's own result, on NIFTY-50 with a single split, was 51.4–51.5 % accuracy, MCC ≈ 0.03.
Branch B concluded that the binding constraint on this price data is information, not
modelling. A FAIL is a plausible outcome and will be reported as one.

## 5. Known limitations, stated before the numbers

- **Macro coverage:** crude oil, gold and USDINR only. Silver, natural gas and JPYINR have no
  history on this machine (the live database holds them from 2026-07 only). The series are
  international USD-denominated futures (WTI, COMEX gold), not MCX INR contracts.
- **Survivorship:** the stock corpus is today's universe (515 companies after repair). Earlier
  folds miss companies that delisted, which flatters absolute numbers (G1) in the early folds.
  All three variants share this, so the comparisons (G2, M) stay fair.
- **Residual data risk:** a swap between two real trading days after 2020 that happened to
  land on a quiet, similar-price day would not be caught by any rule here. The evidence
  above suggests few if any remain.
- **Fold 1 is short:** 351 training dates (2021-01 → 2022-06).
- **Metadata:** `sub_industry` is 97.5 % "Unknown" and contributes almost no edges;
  `industry` (6 % Unknown) carries most of the structure.
- **Static graph per fold:** relations are fixed at training time and do not adapt within a
  test block.
