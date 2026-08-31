# Branch B — Final Status

**Status:** development complete. No further work planned.
**Role:** cross-sectional ranking component feeding the assembler.
**Model:** `518-relative-v1` — Temporal Fusion Transformer, relative-return target,
518-stock universe, horizons 1/2/5/10 trading days.

---

## 1. What is delivered and working

| component | state |
|---|---|
| Daily corpus build (529 companies, 2020-01 → 2026-08) | ✅ |
| Training pipeline (TFT, purged splits, 5-day embargo) | ✅ |
| Production inference — 2,249,560 rows, 529 companies | ✅ |
| `INSUFFICIENT_HISTORY` handling — 518 served, 11 reported with reasons | ✅ |
| Assembler schema validation | ✅ passing |
| Walk-forward harness (expanding + fixed-window) | ✅ |
| Cross-sectional evaluation (per-date IC, decile spreads) | ✅ |
| Cost and capacity modelling | ✅ |
| Point-in-time `fundamentals` table, synced across both machines | ✅ |
| Test suite | 134 passed, 3 skipped |

Production output: `production/predictions/2026-08-26/`

---

## 2. What the model actually does

**It ranks stocks cross-sectionally, and that ranking is real.**

| metric | value |
|---|---|
| pooled IC (h10) | **+0.0187** expanding · **+0.0150** fixed-window |
| IC t-statistic | **+4.94** / **+4.16** |
| folds positive | 3/4 expanding · **4/4** fixed-window |
| independent dates | 465 |
| top liquidity quartile IC | **+0.0549** expanding · **+0.0353** fixed |

The top-quartile result is positive in **every fold under both experimental designs** — the
most robust finding in the project.

---

## 3. What it does not do

**It is not a standalone trading strategy.**

| metric | value |
|---|---|
| mean 10-day decile spread | +0.2465% |
| spread t-statistic (overlap-adjusted) | **+0.26** |
| turnover per rebalance | 33% |
| **breakeven cost** | **24.5 bps** |
| realistic NSE all-in cost | **15–30 bps** |
| Sharpe at 25 bps | **0.12** |

The edge and the transaction cost are the same size.

The decisive evidence: the identical strategy measured **+0.247%** using all dates and
**−0.195%** sampling every tenth date. A genuine edge does not flip sign on sampling choice.

---

## 4. Attempts to close the economic gap — all four failed

| attempt | result |
|---|---|
| Restrict to liquid universe | IC 3× better, but spread still sub-economic |
| Longer horizons (h20/h30/h40) | signal gone by day 20; spread turns **negative** |
| No-trade band (hysteresis) | turnover 33% → 14%, but gross return negative |
| Fundamental features (value/quality) | **+0.003 IC** on the only fold that could test it fairly |

---

## 5. Errors found and corrected during development

Recorded because each one would have produced a false positive:

1. **Scrambled target normaliser** — `company_id` encoded with `add_nan=True` while it was also
   the `GroupNormalizer` group, so every company was normalised by the *preceding* company's
   price level. Correlation between scale and own price: **−0.01 before, +0.99 after**.
2. **Inflated experiment report** — the 518 report overstated IC by 17.5%, t by 22%, spread by
   20% versus its own evaluation JSON. Verified by recomputing from the checkpoint.
3. **Underpowered walk-forward** — 6-month test windows yielded only 25–32 usable dates per fold
   (a window needs 100 trading days). Redesigned to 12-month windows: 465 dates.
4. **Impossible fold** — the 2026 fold had 78 trading days against a 100-day requirement; it
   could never have produced output.
5. **Wrong annualisation** — an early economics pass annualised a 10-day return 252 times over
   overlapping books, overstating returns ~10×.
6. **Silent metric failure** — evaluation reported `0.0` for metrics that had never been computed.

---

## 6. Conclusion

Branch B is a **complete, validated component that produces a statistically real but
economically sub-marginal ranking signal**.

- **Use it as an assembler input**, contributing percentile ranks and uncertainty alongside
  other signals, where it does not have to cover transaction costs alone.
- **Do not allocate capital to it standalone.**

The limiting factor is information, not modelling: IC ≈ 0.035 needs to roughly triple, and no
architecture or portfolio-construction change reached that. The feature set is entirely
price-and-volume derived. Untested candidates, should this ever be revisited, are NSE delivery
percentage, F&O open interest, promoter pledging, and analyst revisions.

---

## 7. Key artifacts

```
models/                                THE PRODUCTION MODEL + checksums + README
production/predictions/2026-08-26/     production inference (529 companies)
artifacts_518_relative_return/         evaluation + experiment report (weights moved to models/)
artifacts_518_liquid_eval/             liquid-universe analysis
artifacts_walkforward/                 expanding-window walk-forward (4 folds)
artifacts_walkforward_fixed/           fixed-window walk-forward + economics
artifacts_wf_fundamentals/             fundamentals experiment
walk_forward_validation.py             walk-forward harness
branch_b/predict.py                    production inference
data/full_daily_corpus.parquet         sha256 c94348d8… (unchanged throughout)
stock_data.fundamentals                19,952 point-in-time facts (both machines)
```
