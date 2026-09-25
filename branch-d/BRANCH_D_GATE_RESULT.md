# Branch D — Gate Result

**Verdict: FAIL — no usable signal.** G1 fails and G2 fails.
Run `branch_d_trnet_macro_v2`, 2026-09-23 18:40–18:42 IST, exactly as registered in
[`BRANCH_D_PREREGISTERED_GATE.md`](BRANCH_D_PREREGISTERED_GATE.md) (v2). Every number
below is from `artifacts/branch_d_trnet_macro_v2/results.json`.

## Gate

| criterion | required | result | |
|---|---|---|---|
| **G1** full model beats chance | pooled AUC ≥ 0.505 and > 0.5 in ≥ 5/6 folds | pooled **0.5016**, 4/6 folds | FAIL |
| **G2** relations beat no graph | wins ≥ 5/6 folds and pooled gain ≥ 0.002 | 3/6 folds, gain +0.0026 | FAIL |
| **M** macro nodes add value *(reported)* | wins ≥ 5/6 folds and pooled gain ≥ 0.002 | 3/6 folds, gain +0.0002 | no |

## Per fold (test AUC of the 3-seed ensemble)

| fold | test period | full | stock_graph | no_graph | cross-sectional AUC full / no_graph |
|---|---|---|---|---|---|
| 1 | 2023 H1 | 0.5097 | 0.5101 | 0.5008 | 0.4994 / **0.5070** |
| 2 | 2023 H2 | 0.5037 | 0.5030 | 0.5099 | 0.5017 / **0.5118** |
| 3 | 2024 H1 | 0.4986 | 0.4989 | 0.5088 | 0.4976 / **0.5099** |
| 4 | 2024 H2 | 0.4898 | 0.4902 | 0.4926 | 0.4974 / **0.5057** |
| 5 | 2025 H1 | 0.5154 | 0.5135 | 0.5005 | 0.4950 / **0.5159** |
| 6 | 2025-07 → 2026-01 | 0.5114 | 0.5114 | 0.5055 | 0.5089 / **0.5111** |

## Pooled over all six test blocks (340,041 stock-days, identical for every variant)

| variant | AUC | cross-sectional AUC | accuracy | majority-class accuracy | F-score | MCC |
|---|---|---|---|---|---|---|
| full | 0.5016 | 0.5002 | 50.30 % | 50.69 % | 0.427 | 0.003 |
| stock_graph | 0.5014 | 0.5002 | 50.33 % | 50.69 % | 0.425 | 0.003 |
| no_graph | 0.4991 | 0.5102 | 50.18 % | 50.69 % | 0.434 | 0.001 |

TRNet reported 51.4–51.5 % accuracy and MCC ≈ 0.03 on NIFTY-50 with one split. On 515
stocks under walk-forward, the same architecture reaches 50.3 % — below simply guessing
"down" every day (50.7 %) — with MCC 0.003.

## What the run shows

**1. There is no next-day direction signal here that this model can use.** Differences
between variants are smaller than the spread between seeds of one variant (fold 3, full:
0.461 / 0.502 / 0.513). This matches Branch B's conclusion that the constraint is the
information in daily prices, not the model.

**2. The graph makes stock ranking worse, consistently.** Not a gate criterion, but
unambiguous: the no-graph model ranks stocks against each other better than either graph
model in **all six folds** (cross-sectional AUC 0.510 vs 0.500 pooled). Each stock averages
over a median of 50–57 neighbours, and 94–97 % of all edges are sector/industry clique edges; that
averaging washes out whatever stock-specific pattern its own returns carry. Relations as
TRNet encodes them add market-wide smoothing, not stock-specific information.

**3. The model does use the macro relations — they just don't help.** Blanking a macro
node's input (fold 6, test period) shifts the up-probability of the stocks it is linked to
by 0.13–0.32 percentage points, against < 0.01 pp for everything else. So the relation
crude → oil & gas / paints / tyres, gold → jewellers / gold lenders, USDINR → IT is present
and is what the model routes through. But the effect is a fraction of a percent, adds
nothing measurable (gain +0.0002), and for USDINR → IT the learned direction (a rising
dollar lowers IT's up-probability, −0.23) contradicts the exporter story while the data
correlation is ≈ 0 — the model is fitting noise on that edge.

**4. What the data itself says about the curated links** (lagged daily correlation,
training period of fold 6, |r| ≥ 0.15 counts as support):

| macro | curated links supported | not supported | strong links nobody curated |
|---|---|---|---|
| crude oil | ONGC (0.28), OIL (0.25), GAIL, MRPL, ASIANPAINT, PIDILITIND | tyres, OMCs (BPCL, HPCL, IOC), city gas, INDIGO, chemicals, pipes | COALINDIA, HINDALCO, VEDL, HINDCOPPER, HINDUNILVR |
| gold | MUTHOOTFIN | TITAN, KALYANKJIL, MANAPPURAM | RRKABEL, WIPRO |
| USDINR | none of 35 | all IT and pharma exporters, OMCs | GODIGIT |

These are *next-day* relations (yesterday's US close vs today's Indian move) — the only kind
usable for prediction. Same-day co-movement may well be stronger; it is not tradable here.

## Why it failed — post-hoc diagnosis

Run after the verdict, read-only (`diagnose_failure.py` → `artifacts/…/diagnosis.json`).
Exploratory: it explains the verdict, it cannot change it.

| question | finding |
|---|---|
| Is the label mostly the market? | Yes. 65 % of stock-days move with the market. Knowing tomorrow's market perfectly would give AUC 0.711 on its own. |
| Can the models call the market? | No. Daily-average prediction vs market direction: full 0.491, no_graph **0.409** (it predicts market reversals; the market actually trends, day-to-day autocorrelation +0.06). |
| Is there any real pattern? | One: **short-term reversal.** "Yesterday's biggest losers beat the others tomorrow" ranks stocks with cross-sectional AUC 0.515–0.532 in **every** fold (0.523 pooled) — better than all three models, with no training. |
| What does the graph do to it? | After two layers a stock's own history is a median **5 %** of its input (the rest comes from ~91 nodes). The full model's ranking correlates **−0.14** with reversal; no_graph's **+0.28**. |
| Did the model learn anything? | Barely. Training loss 0.6938 → 0.6893 against 0.6931 for a coin flip, even on training data. |
| Are big moves easier? | No. On moves > 2 % every model and the reversal rule sit at 0.49–0.50. A quarter of stock-days move < 0.5 %. |

**In one line:** the target (up/down) is mostly the market's direction, which nothing here
can predict; the one stock-level pattern the data does hold — reversal — is exactly what
averaging a stock with its neighbours destroys. The data defect is not the cause: this run
used the repaired window.

Caveat on reversal: next-day close-to-close reversal is small and is partly a known
closing-price effect; whether it survives trading costs was not tested.

## What to do with Branch D

- **Do not feed Branch D's probability to the assembler as a signal.** The deployable model
  in `models/current/` is saved (with `"gate_verdict": "FAIL"` in its metadata) for audit.
- **Reusable:** the leak-tested graph builder, the macro-timing rule, the calendar repair, and
  the relation map above (which macro series move which stocks, measured).
- Any retry is a **new experiment with a new gate** — e.g. a skip connection so a stock keeps
  its own signal, a sparser correlation-only graph, or a cross-sectional (relative-return)
  target, which is where finding 2 says relations would have to earn their keep.

## Data finding that outlives this branch

The shared daily corpus, Branch C's verified 1-day data and this PC's `stock_data` minute
tables all contain day/month-swapped sessions, phantom weekend dates, duplicate `_new`
companies and date-shifted feeds (details: gate document, Amendment 1;
`branch_d/data/quality.py`). **Branches A, B and C were trained and evaluated on this data.**
