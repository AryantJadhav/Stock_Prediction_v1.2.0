# Branch E — Pre-Registered Decision Gate

**Status: FROZEN before any model was trained or scored on real data.**
**No criterion in this document may be changed. A revision is a new experiment.**

## 1. The question

The synopsis' Branch E: *"Analyses financial news sentiment using FinBERT [4], with
Reinforcement Learning penalties applied via Off-Policy PPO to reduce false negatives on
minority-class market-crash events."* Asked here as three questions:

1. Does a stock's own news carry a warning of a crash in its next trading session?
2. Does training on top of FinBERT find more crashes than FinBERT's own "negative" score?
3. Does the off-policy PPO step, with its crash-miss penalty, find more crashes than the
   same network trained with Combo Loss — the other remedy for rare classes the project
   documents name?

## 2. Data and definitions

| item | value |
|---|---|
| news | NSE corporate announcements, 2021-01-01 → 2026-10-12 (`branch-e/data/nse/`, 923,746 rows, `backfill.py`); text = announcement type + headline |
| routine paperwork | 30 announcement types dropped before modelling (list in `branch_e/settings.py`: share-certificate losses, trading-window notices, newspaper copies, AGM/postal-ballot notices, analyst-meet intimations, depository certificates, …) |
| prices | NSE official bhavcopy (`stock_data.nse_bhavcopy_daily`), series EQ / BE / BZ; daily return = close / NSE's previous close − 1 (NSE adjusts the previous close on ex-dates); \|return\| > 40 % dropped as a data error |
| market | median return of the day's liquid stocks |
| liquid | median turnover of the 20 trading days **before** the day ≥ ₹1 crore |
| reaction day | published before 09:15 on a trading day → that day; otherwise → the next trading day (`announcements.reaction_day`) — a label never includes trading that happened before the news |
| **crash** | reaction-day return minus market ≤ **−5 %** |
| event | one stock on one reaction day; its several announcements are scored as one event, with the highest score |
| splits (by reaction day) | train 2021-01-01 → 2023-12-31; validation 2024-01-01 → 2024-06-30; **test 2024-07-01 → last labelled day**; 5 trading days dropped before validation and before test |

## 3. Models (all scored on identical test events)

| name | what it is |
|---|---|
| `finbert_zero_shot` | ProsusAI/finbert's own P(negative); nothing trained |
| `plain` | 2-layer MLP (128 units) on FinBERT's [CLS] vector + its 3 probabilities + publication session, binary cross-entropy |
| `combo` | same network, Combo Loss = 0.5 × class-weighted cross-entropy + 0.5 × Dice |
| **`ppo`** | actor initialised from `combo`; off-policy PPO: each round a behaviour policy (previous policy + 10 % uniform) logs one action per training announcement; 4 epochs of clipped (0.2) importance-weighted updates with a critic baseline and entropy 0.01; rewards: catch a crash **+20**, miss a crash **−20**, false alarm **−1**, correct "no" 0; 20 rounds |

FinBERT is not fine-tuned. Seeds 42, 43, 44; the three seeds' scores are averaged. Every
checkpoint / PPO round is chosen on **validation** average precision; the test period is
read once, at the end.

**Operating point.** For each model, the threshold that flags 10 % of the validation
period's non-crash events. That threshold is then applied unchanged to the test period.

## 4. Criteria (test period, per event)

| id | question | pass condition |
|---|---|---|
| **G1** | is there a crash warning in the news? | `ppo` average precision ≥ **1.5 ×** the crash base rate, and the 95 % bootstrap interval (resampling whole days, 1,000 draws) of that ratio stays **above 1** |
| **G2** | does training beat FinBERT alone? | `ppo` recall at its operating point ≥ `finbert_zero_shot` recall **+ 5 points** |
| **G3** | does the PPO step earn its place? | `ppo` recall ≥ `combo` recall **+ 2 points**, and `ppo` average precision ≥ `combo` − **0.005** |

**PASS only if G1, G2 and G3 all pass.** If G1 and G2 pass but G3 fails, the result says
so: the news signal is real, and Combo Loss — not PPO — is the version to deploy.

Reported, not gating: false-alarm rate actually reached on test; caught / missed counts;
the same for `plain`; results per announcement type; PPO's validation curve per round.

## 5. Known limits, stated before the numbers

- Headlines are short; the full PDFs are not read. Many headlines are boilerplate
  ("… has informed the Exchange about …"), so the type of announcement may carry most of
  the information.
- A −5 % one-day move can come from causes the announcement does not mention; the label
  says the stock crashed after the news, not because of it.
- In this task the outcome of both actions is known for every example, so asymmetric-reward
  PPO is close to cost-sensitive classification. G3 is there to show whether it adds
  anything beyond Combo Loss.
- 4 of the 512 model stocks have no announcements in the download (ABBOTINDIA, BAYERCROP,
  HEG, MCX); the universe here is every liquid NSE stock that filed, not only those 512.

## 6. Data as built, before any model was trained

`build_dataset()` on 2026-10-12, 14:41 IST: prices for 1,425 trading days (2021-01-01 →
2026-10-09), 3,651 symbols; 923,746 announcements, 484,042 after dropping routine types;
327,467 labelled announcements (liquid and priced) = 206,963 events from 2,133 companies;
crash rate 2.63 %.

| split | events | crash events | rate |
|---|---|---|---|
| train | 83,008 | 2,276 | 2.74 % |
| validation | 19,860 | 599 | 3.02 % |
| test | 102,760 | 2,554 | 2.49 % |
| embargo (dropped) | 1,335 | 8 | — |
