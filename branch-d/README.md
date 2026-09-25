# Branch D — Relational (TRNet-style GCN with macro nodes)

Branch D is the only branch where stocks see each other. Each stock's next-session
direction is predicted from its own recent returns **and** those of the stocks and macro
instruments it is connected to: same sector/industry, historically co-moving stocks, and
crude oil, gold and USDINR.

Outcome of the pre-registered test: **[`BRANCH_D_GATE_RESULT.md`](BRANCH_D_GATE_RESULT.md)**.
The rules it was judged by: [`BRANCH_D_PREREGISTERED_GATE.md`](BRANCH_D_PREREGISTERED_GATE.md).

**v2** (six timeframes, relative target, seven typed relations, see *v2* below):
**[`BRANCH_D_V2_GATE_RESULT.md`](BRANCH_D_V2_GATE_RESULT.md)** — FAIL on all six; real
ranking signal, but the relations add < 0.002 xs-AUC. Rules:
[`BRANCH_D_V2_PREREGISTERED_GATE.md`](BRANCH_D_V2_PREREGISTERED_GATE.md).

## Basis

**TRNet** — M. Patel, K. Jariwala, C. Chattopadhyay, "Advancing Indian Stock Market
Prediction with TRNet: A Graph Neural Network Model", *MoSICom 2023*, IEEE,
doi:10.1109/MoSICom59118.2023.10458729. Binary intra-sector graph over NIFTY-50,
two GCN layers (16 and 32 units), fully-connected head, up/down classification.
Reported 51.4–51.5 % accuracy, MCC ≈ 0.03, on a single 80/20 split.

**Considered and not used: SM2PNet** (same authors, I2CT 2023,
doi:10.1109/I2CT57861.2023.10126344). Its "relational" step concatenates the closing
prices of the top-K correlated same-sector peers into an LSTM input — there is no graph,
so it does not fit a relational branch.

Both papers are in `Documention/Reseacher Paper/`.

## What differs from the paper, and why

| TRNet | Branch D | reason |
|---|---|---|
| NIFTY-50 (46 stocks) | 515 NSE stocks | the project's universe |
| binary same-sector edges | sector + industry + sub-industry edges weighted by group size, plus train-only \|return correlation\| edges | finer structure; `Unknown` never forms a group |
| stocks only | + crude oil, gold, USDINR nodes, joined by correlation and by curated links (`branch_d/data/macro_links.py`) | the branch's purpose: macro → industry → stock relations |
| raw `A` in `H = f(A·H·W)` | Kipf-Welling `D^-½(A+I)D^-½` | keeps each node's own signal; stable scale |
| window of min-max-scaled closes | window of 15 daily log returns ÷ training volatility | same price path; min-max over the series breaks under walk-forward |
| one 80/20 split | 6 walk-forward folds, embargo, frozen gate | honest out-of-sample estimate |
| hard ±1 label | probability kept | the assembler's fuzzy controller needs confidence |

## Leakage rules (each has a test that fails if it is broken)

- Correlation edges and return scaling are fitted on the fold's training dates only.
- Macro value on Indian date *t* = last macro close dated **strictly before** *t* (the US
  bars close after NSE); older than 7 days → missing, never carried forward.
- A fold's graph contains only companies that had traded by its last training date.
- 5-trading-day embargo between train / validation / test.
- The feature window at *t* ends at *t*; the label is the close of *t+1*.

## Data repair

The shared daily corpus has day/month-swapped sessions, phantom weekend dates and 13
unreliable companies — see Amendment 1 in the gate document and `branch_d/data/quality.py`.
Branch D repairs the calendar structurally and starts at 2021-01-01. **The same defects are
in the data Branches A, B and C were trained on.**

## Layout

```
branch_d/
  graph.py              frozen adjacency: metadata, correlation, macro, curated edges
  model.py              TRNetGCN
  pipeline.py           folds x variants x seeds, evaluation, explanation, saving
  data/                 loader (macro timing), quality (calendar repair), splits, features, macro_links
  training/             tensors per fold; training loop (best validation AUC)
  evaluation/           metrics, gate, explain (occlusion of each macro node)
configs/default.yaml    the pre-registered configuration
run_branch_d.py         runs the gate experiment, then trains the deployable model
tests/                  synthetic-data tests, including an end-to-end smoke run
```

## Run

```bash
python -m pytest -q tests
python run_branch_d.py
```

Uses the Branch C environment (`../branch-c/.venv`, torch 2.6 + CUDA) or anything
satisfying `requirements.txt`. Inputs: `../branch-b/data/full_daily_corpus.parquet` and
`../data/macro/{CRUDE_OIL,GOLD,USDINR}.csv` (both gitignored; sha256 in the gate document).

Outputs (gitignored): `artifacts/<experiment>/results.json`, `test_predictions.parquet`,
`run.log`; checkpoints per fold in `models/<experiment>/`; the deployable model in
`models/current/` (3 seed checkpoints, adjacency, node list, return scale, metadata,
`CHECKSUMS.sha256`). Load with `TRNetGCN(lag, scipy.sparse.load_npz("full_a_hat.npz"))`
then `load_state_dict(torch.load("full_seed42.pt"))`, and average the three seeds.

## v2 — relational model on six timeframes

```
branch_d/
  data/bars.py            bars per timeframe on the repaired calendar; abnormal returns
  data/weights.py         market cap and industry weights from share counts
  data/relations.py       7 typed relations per fold (heavyweight, driver, macro,
                          sector_index, industry, sector, comovement)
  model_v2.py             RelationalGCN: self path + one weight and gate per relation
  training/bar_dataset.py GPU bar tensors, windows gathered per batch
  training/bar_trainer.py training loop (best validation xs-AUC)
  evaluation/gate_v2.py   G1-G3
  pipeline_v2.py          folds x {full, no_graph} x seeds, reversal rule, occlusion
configs/v2.yaml           the pre-registered configuration
run_branch_d_v2.py        runs all timeframes (resumable), then the deployable models
extract_sector_indices.py read-only export of sectoral index membership
```

```bash
python run_branch_d_v2.py                   # all six timeframes
python run_branch_d_v2.py --timeframes 5m 3m
```

Outputs (gitignored): `artifacts/v2/<experiment>/<tf>/{foldN.json, foldN_per_bar.npz,
summary.json}`, `artifacts/v2/run.log`; deployable models in `models/v2/current/<tf>/`.

## Not available yet

- Silver, natural gas and JPYINR nodes: no history on this machine (the live database holds
  them from 2026-07 only). Adding them needs historical data fetched first.
- 1-min bars (as in the synopsis): v2 covers the project's six timeframes, 3m to 1d.
