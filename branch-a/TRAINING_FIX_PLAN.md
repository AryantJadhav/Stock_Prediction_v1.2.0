# Branch A — Training Fix Plan

**Written:** 8 August 2026
**Status:** proposed, not yet executed

---

## The short version

The training run is working mechanically, but it is producing worthless results
for three reasons, and it is losing the results it does produce.

1. It trains on stocks that barely trade. Nothing can be learned from them.
2. It trains one model per company, which throws away the data advantage the
   model was designed to use.
3. Every company writes its score to the same filename, so all but the last are
   overwritten and lost.

The plan below fixes the losses first, then measures cheaply, then decides
whether the expensive run is worth doing at all.

**Nothing here trains a final model.** The point is to find out, in one
afternoon rather than three months, whether Branch A can work.

---

## Evidence this is based on

Two real results from the current run:

| Company | Frame | Test size | Macro F1 | Trivial baseline | Verdict |
|---|---|---:|---:|---:|---|
| AADHARHFC | 3m | 7,967 | 0.3695 | 0.2904 | weak but real signal |
| 3MINDIA | 1h | 162 | 0.0922 | 0.2711 | **worse than guessing** |

The 3MINDIA model predicted BEARISH for all 162 test cases — a complete
collapse. 3M India trades roughly 4,500 shares a day at ~₹35,805 a share, about
12 shares a minute. Most of its 1-minute bars contain no trade at all, so an
hourly candle is built from a handful of prints. There is no price path in it
for the GAF to encode, and the volatility estimate that sets the label band is
measuring bid-ask bounce rather than information.

That model did not fail to learn a pattern. It was asked to learn a labelling
that had no content in it.

---

## Phase 0 — Stop the run

Press Ctrl-C once in the training window. `train_all` finishes the model it is
on and exits cleanly. Nothing is lost: resume is judged from what is on disk,
not from a saved cursor, so re-running the same command later continues from
here.

**Time:** 1 minute.

---

## Phase 1 — Fix what is silently losing data

Five changes. None of them touch the model architecture.

### 1.1 Stop results overwriting each other

`phase1_training.py` writes the model per company but the results per timeframe:

```python
checkpoint = output.with_name(output.stem + ".checkpoint.keras")   # AADHARHFC_3m  ✓
output.parent / f"{args.timeframe}{suffix}-report.json"            # 3m-report.json  ✗
output.parent / f"{args.timeframe}{suffix}-history.csv"            # append=True     ✗
output.parent / f"{args.timeframe}{suffix}-defa.json"              #                 ✗
```

`suffix` distinguishes the model head, not the company. Every company writes to
the same three files. The history CSV is worse than the JSON: it appends, so 519
companies' epoch logs interleave into one file with no symbol column.

**Fix:** use `output.stem` for all three, exactly as the checkpoint already does.

**Why first:** this is the only change that is destroying information right now.
Everything else costs time; this costs results.

### 1.2 Refuse to train on too little data

The 3MINDIA 1h model trained on roughly 2,400 windows. A multi-channel GAF CNN
with six embedding tables cannot learn from that.

**Fix:** count training windows before `fit`. Below a floor, write a progress
file with `status: "skipped-insufficient-data"` and exit successfully.

`train_all` already skips a timeframe with *zero* shards. This extends the same
idea to "too few to mean anything".

The floor itself is set in Phase 2, from the measured distribution — not guessed
now.

### 1.3 Treat a degenerate model as a failure

3MINDIA 1h scored macro F1 0.0922 against a trivial baseline of 0.2711. It lost
to always-guessing-the-majority-class, and was saved and logged as `done`.

**Fix:** after evaluation, mark the run degenerate when either holds:

- `macro_f1 <= trivial_macro_f1`, or
- any class has `predicted == 0` (the model never uses that class)

Record it in the progress file and the report so the aggregator can count these
separately. Still save the model — but never let it look like a success.

### 1.4 Measure liquidity before building anything

New module: `app/liquidity_scan.py`. One pass over MySQL, per symbol:

| Column | Meaning |
|---|---|
| `rows_total` | rows in the minute table |
| `trading_days` | distinct dates present |
| `bars_per_day` | `rows_total / trading_days` — 375 means dense, 50 means sparse |
| `zero_volume_pct` | share of bars with no trade |
| `median_daily_value` | median of daily `sum(close × volume)` — turnover in rupees |
| `first_bar`, `last_bar` | the span actually available |

Writes `artifacts/liquidity.csv`. Read-only, no GPU, no model.

This is the check that would have caught 3MINDIA before it cost anything.

### 1.5 Collect results into one table

New module: `app/collect_results.py`. Walks every `*-report.json` under
`models/` into a single CSV: symbol, timeframe, macro F1, trivial baseline,
per-class precision and recall, degenerate flag, training window count.

Without this, reading the pilot means opening 90 files by hand — and reading the
full grid means opening 3,100.

**Time for Phase 1:** about one hour of my work. No GPU.

---

## Phase 2 — Scan liquidity and choose the floor

Run `liquidity_scan` across all 519 companies. Then **look at the distribution
together** and pick the thresholds from what is actually there.

The floor has to rise with the timeframe. A stock with 200 trading days of data
has plenty of 3-minute windows and almost no daily ones, so one global number
cannot be right.

Expected output: a table saying roughly how many symbols survive at each
timeframe. My guess is that a large fraction of the 519 fail at 45m and above,
but that is a guess, and the scan replaces it with a number.

**Time:** ~30 minutes, mostly the MySQL scan. No GPU.

---

## Phase 3 — Pilot: 15 symbols, not 519

Pick about 15 companies spanning the liquidity range that the gate accepts —
large and liquid at one end (RELIANCE, HDFCBANK, TCS), mid at the middle, and
the thinnest names that still pass at the other end. Include one or two that
**fail** the gate deliberately, as controls: if they behave the same as the ones
that pass, the gate is wrong and we need to know that.

Run all 6 timeframes. About 90 models.

Also run `diag` first, so the reports stop printing
`majority baseline unknown (run diagnostics first)`.

**Time:** a few hours on the GPU, against roughly three months for the full grid.

---

## Phase 4 — Read the pilot and decide

The pilot exists to answer three questions:

1. **Does directional lift improve with liquidity?**
   If liquid names show clearly better precision on BEARISH/BULLISH than thin
   ones, the gate is doing real work and should be tightened.

2. **Does it improve at slower timeframes?**
   My expectation is yes: 3m is dominated by microstructure. If 45m and 1h on
   liquid names are no better than 3m, that expectation is wrong and the
   features are the problem, not the timeframe.

3. **Is any cell good enough to scale?**
   Judged on directional precision at a chosen confidence threshold — not on
   macro F1. The question is "when it says BULLISH, is it right often enough to
   cover costs", and that is a precision-versus-coverage curve, not a single
   number.

Then one of two branches:

- **Some cells work** → go to Phase 5, restricted to those cells.
- **No cell works** → stop training entirely and go back to the label
  definition. The specific suspect is already identified: the band uses
  `σ·√h`, which assumes independent bars. At 3m that overstates the real
  multi-bar move, because microstructure mean-reversion makes multi-bar
  variance grow slower than linearly. Measuring the variance ratio per
  timeframe and replacing `√h` with the empirical scaling is the first thing
  to try, and it costs no GPU.

---

## Phase 5 — Pooled training, not per-company (only if Phase 4 passes)

`phase1_training.py` feeds `symbol_id`, `exchange_id`, `sector_id`,
`industry_id` and index membership through `HashedEmbedding` layers. Those
inputs only carry information when **one model sees many symbols**. Training one
model per company holds them constant, so a whole subsystem of the architecture
sits inert, 519 times over.

Meanwhile the thing Branch A is meant to recognise — breakouts, reversals,
structure — has the same shape on every chart. Splitting into 519 models
discards the data-sharing advantage on precisely the problem where sharing helps
most.

So: **one model per timeframe, trained across all qualifying symbols.** Six
models instead of 3,100. Company identity becomes a feature rather than a
partition.

Per-company models may still earn a place later, as a fine-tuning step on a
pooled base for the handful of names actually traded. As the *first* thing
trained, they are backwards.

---

## What this plan deliberately does not do

- It does not change the model architecture. HCLA, AHFE, DEFA and the attention
  pooling all stay exactly as they are.
- It does not change the label rule yet. That is Phase 4's decision, taken on
  evidence rather than now on suspicion.
- It does not delete anything. The AADHARHFC models already trained stay where
  they are.
- It does not touch the Java backend, the live feed, or the database.

---

## Cost comparison

| Path | Models | GPU time | Disk |
|---|---:|---:|---:|
| Current full grid | ~3,100 | ~2–3 months | ~15 TB of TFRecords |
| This plan through Phase 4 | ~90 | a few hours | ~30 GB |
| Phase 5 pooled | 6 | days | bounded by the gate |

---

## Order of work

```
Phase 0   stop the run                          1 min
Phase 1   five fixes                            ~1 hour, no GPU
Phase 2   liquidity scan + choose floor         ~30 min, no GPU     <- decision point
Phase 3   pilot, 15 symbols x 6 frames          few hours, GPU
Phase 4   read results                          -                   <- decision point
Phase 5   pooled training                       days, GPU
```

The two decision points are marked deliberately. Nothing expensive happens
before one of them.
