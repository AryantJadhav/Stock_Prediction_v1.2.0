# Live Inference Plan — Branch A

How the trained model receives input in a live market. Six stages, each
independently testable, ordered so that nothing can silently break the one
before it.

---

## The failure this plan is built to prevent

Training reads bars from MySQL. Live reads ticks from a WebSocket. If those two
paths produce even slightly different feature values, the model receives inputs
from a distribution it never saw and returns **confident wrong answers with no
error**.

This is the dominant risk in the whole exercise, and it is silent. Every stage
below is arranged around detecting it.

---

## Current state

| Piece | Status |
|---|---|
| Trained models per timeframe | done |
| Feature functions (GAF, sequence, tactical, pattern) | done |
| Historical bars in MySQL | done |
| Live tick feed (Sharekhan WebSocket) | partially working |
| **Tick → bar aggregation** | **missing** |
| **Prediction module** | **missing** |
| **Java ↔ Python bridge** | **missing** |
| Scheduler, gates, logging | missing |

---

## Stage L0 — Bar assembly and the parity harness

*The foundation. Nothing else is trustworthy without it.*

### L0.1 Tick to 1-minute bars

The live feed delivers ticks; the model needs bars. Aggregation rules must match
what the historical API returns, or live and training bars differ from the
first minute.

```
bar[09:15) = { open  : first trade price in [09:15:00, 09:16:00)
               high  : max
               low   : min
               close : last
               volume: sum of traded quantity }
```

Decisions that must be made explicitly, because getting them wrong is invisible:

- **Bar stamping** — Sharekhan stamps `tradeDate` + `tradeTime`; a bar labelled
  09:15 covers 09:15:00–09:15:59. Use left-closed, right-open, matching the
  historical resampler.
- **Empty minutes** — a minute with no trades. The historical API omits them.
  Live must omit them too, not emit a zero-volume bar, or the 60-bar window
  covers a different span than training.
- **Late ticks** — a tick arriving after the minute rolls. Drop it rather than
  amend a closed bar; an amended bar means a prediction was made on data that
  later changed.

### L0.2 The parity harness — the most important test in this plan

For a past timestamp where both paths can run:

```
bars_from_mysql   = load_ohlcv(symbol) → resample → last 60
bars_from_ticks   = replay stored ticks → aggregate → last 60

assert bars equal to 1e-6

features_a = multi_channel_gaf / window_sequence / tactical_features (mysql path)
features_b = same functions            (tick path)

assert every feature equal to 1e-6
```

Run on startup and daily. **If it fails, refuse to trade.** A mismatch here
invalidates every prediction the system makes.

*Estimated: 3 days.*

---

## Stage L1 — Offline prediction module

Prove the model can be loaded and fed correctly, using MySQL as the source. No
live feed involved yet.

```
app/phase1_predict.py

  input   (symbol, timeframe, as_of_timestamp)
  steps   load bars ≤ as_of  →  resample  →  take last 60
          →  reuse the builder's own functions
          →  load company context
          →  model.predict
  output  { direction, probabilities, confidence, embedding[128],
            pattern, bars_used, last_bar_time, model_version }
```

**Non-negotiable:** import the feature functions from `tactical_features`. Do
not reimplement them. A reimplementation drifts the first time either is edited,
and the drift is undetectable from the output.

Validation: run it over the test split and confirm the predictions match those
produced during evaluation, to the last decimal. If they do not, the serving
path differs from the training path and everything downstream is suspect.

*Estimated: 2 days.*

---

## Stage L2 — Prediction service

The backend is Java; the model is TensorFlow/Python. Three ways across:

| Option | Verdict |
|---|---|
| **Python HTTP service, Java calls it** | **Recommended** — keeps the model in the ecosystem it was trained in |
| Export to ONNX, run in Java | Fewer moving parts at runtime; but custom layers (SpatialAttentionPool, HashedEmbedding, TemporalAttention) need conversion and re-validation |
| TensorFlow Serving | Production-grade, but heavier than needed and awkward with a bespoke feature pipeline |

The custom layers settle it. Converting and re-validating them is real work with
a real chance of a silent numerical difference — precisely the failure this plan
exists to avoid.

```
POST /predict     { symbol, timeframe, as_of? }
GET  /health      model version, GPU, last parity check
POST /predict/batch  many symbols at once
```

Keep models resident in memory — loading a Keras model per request costs
seconds. Load once at startup, one per timeframe.

*Estimated: 3 days.*

---

## Stage L3 — Scheduler and data-quality gates

### L3.1 Trigger on bar close, not on a clock

```
15m timeframe → fire at 09:30, 09:45, 10:00 … 15:15
              → plus a settle delay of 2-5 s
```

Never predict mid-bar. The model trained on **completed** bars; a partial bar is
a different kind of object and the model has no experience of it.

### L3.2 Gates — checked before every prediction

| Gate | Failure action |
|---|---|
| 60 complete bars present | skip |
| No gaps in the sequence | skip |
| Last bar within one interval of now | skip — stale feed |
| No NaN, no non-positive prices | skip |
| Volume non-zero for a liquid name | skip |
| Broker session live | skip |
| Parity check passed today | **refuse all predictions** |

**Skipping must be a normal, logged outcome — not an exception.** A system that
always returns a signal will happily return garbage during a feed outage, and
that garbage looks exactly like a real signal.

*Estimated: 2 days.*

---

## Stage L4 — Logging and paper trading

### L4.1 Log every prediction, acted on or not

```
timestamp, symbol, timeframe, as_of_bar,
p_bearish, p_neutral, p_bullish, predicted_class, confidence,
pattern, embedding_hash, feature_hash, model_version,
gates_passed, action_taken, realised_return_at_horizon
```

`realised_return_at_horizon` is filled in later, when the horizon completes.
This table is the only way to measure the backtest-to-live gap — and that gap is
usually large. Without it you are guessing.

### L4.2 Paper trade for one month

Same code path, orders logged rather than sent. Then compare:

- live predicted class distribution vs the test-set distribution
- live macro F1 vs the 0.5000 measured offline
- live NEUTRAL precision vs 0.878

A large divergence means either a feature-parity problem or genuine regime
change. Both are worth knowing before money is involved.

*Estimated: 1 month of elapsed time, ~2 days of work.*

---

## Stage L5 — Live, with hard limits

Limits live **outside** the model and cannot be overridden by it:

- max position per symbol; max total exposure
- max daily loss → flatten and halt
- max trades per day (guards against a feedback loop)
- manual kill switch
- reject orders more than N× typical size

Start with one symbol, one lot. Scale only after live matches paper.

---

## Timeline

| Stage | Work | Blocking |
|---|---|---|
| L0 bar assembly + parity | 3 days | everything |
| L1 offline prediction | 2 days | L0 |
| L2 prediction service | 3 days | L1 |
| L3 scheduler + gates | 2 days | L2 |
| L4 logging + paper | 2 days + 1 month elapsed | L3 |
| L5 live | 1 day | L4 |

**~2 weeks of build, then a month of paper trading before real money.**

---

## Three things worth deciding now

**1. Timeframe.** 15m is the best-performing and the most forgiving
operationally — a 60-second delay is 7% of a bar. At 3m it is 33%, and 3m
performed worst in every run. Start at 15m.

**2. The token expires at 11:59 PM IST** and renewal needs a browser login. The
system cannot run unattended across midnight. Build the reconnect into a morning
routine, and have the system refuse to trade rather than fail quietly when the
token is dead.

**3. Branch A alone is a filter, not a signal.** NEUTRAL precision 0.878 makes
it a good veto. BEARISH precision 0.232 makes it a poor entry trigger. Until the
other branches exist, use it to *stop* trades, not to start them.
