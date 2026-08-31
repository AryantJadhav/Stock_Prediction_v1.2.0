# Branch B — Production Model

Self-contained copy of the deployable Branch B model and its provenance.

---

## Files

| file | what it is |
|---|---|
| `branch_b_production_v1.ckpt` | **the production model** — use this one |
| `branch_b_production_v1_best_epoch.ckpt` | best-epoch checkpoint from the same run (epoch 5) |
| `training_summary_518_relative.json` | loss curve, split boundaries, dataset sizes |
| `eval_518_relative_full.json` | full evaluation: per-horizon IC, subgroups, regimes |
| `CHECKSUMS.sha256` | integrity check for every file here |

Verify with:

```bash
sha256sum -c CHECKSUMS.sha256
```

---

## Model

| | |
|---|---|
| architecture | Temporal Fusion Transformer (pytorch-forecasting) |
| version | `518-relative-v1` |
| target | `relative_return` = stock return − equal-weighted market proxy return |
| horizons | 1, 2, 5, 10 trading days |
| quantiles | 0.10, 0.25, 0.50, 0.75, 0.90 |
| universe | 518 stocks (of 529; 11 lack the 100 bars a window needs) |
| encoder / decoder | 90 days / 10 days |
| trained | 2020-01-06 → 2024-06-06, best epoch 5, seed 42 |
| sha256 | `313729366140844fbdc6fd02ab113527393878171acb752e88d7a0cb8a43ff10` |

---

## How to run inference

From the `branch-b` directory:

```bash
python -m branch_b.predict --model models/branch_b_production_v1.ckpt --data data/full_daily_corpus.parquet --output production/predictions/<date>/branch_b_predictions.parquet
```

Add `--start-date YYYY-MM-DD` to bound the window. Omit it for the full history,
which needs ~16 GB RAM (it materialises ~2.25M rows).

Required dataset: `data/full_daily_corpus.parquet`,
sha256 `c94348d8aefdc7d7e6eeb770230e57e7b8a7b039fc32ffbd8be939cee6d3145c`.

---

## What this model is for

**It is a cross-sectional ranking component, not a standalone trading strategy.**

Validated performance (walk-forward, 4 folds, 465 independent dates):

| metric | value |
|---|---|
| pooled IC (h10) | +0.0150 to +0.0187 |
| IC t-statistic | +4.16 to +4.94 |
| folds positive | 4/4 (fixed-window design) |
| top liquidity quartile IC | +0.0353 to +0.0549 |

The ranking signal is statistically real and reproduces across independent folds
and two experimental designs.

**It is not economically viable alone.** Breakeven transaction cost is 24.5 bps
against 15–30 bps of realistic NSE cost, and the decile spread's overlap-adjusted
t-statistic is +0.26. Use it as a ranked input to the assembler alongside other
signals, where it does not have to cover trading costs by itself.

Full analysis: `../BRANCH_B_FINAL_STATUS.md`

---

## Output contract

Predictions carry 21 columns including per-horizon quantiles, `uncertainty_iqr`,
`cross_sectional_rank`, `cross_sectional_percentile`, `liquidity_tercile`, and
`market_regime`, plus provenance (`model_checksum`, `dataset_checksum`).

Every company in the universe is reported. Stocks that cannot be served carry
`status = "INSUFFICIENT_HISTORY"` with a reason string and NULL forecasts —
never a sentinel value that could be mistaken for a real prediction.
