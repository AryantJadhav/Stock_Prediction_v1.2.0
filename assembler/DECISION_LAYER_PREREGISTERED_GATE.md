# Decision Layer (short-term, 1–2 weeks) — Pre-Registered Gate

**Status: FROZEN before the walk-forward run on real data.**
**No criterion in this document may be changed. A revision is a new experiment.**

The synopsis' decision layer: *an XGBoost Assembler applies weighted logic to the outputs
of all five branches; overnight, a Genetic Algorithm evolves technical-indicator subsets for
the next session; a Fuzzy Logic Controller turns composite confidence into position size.*
This gate covers the **short-term period (10 trading days)**. Intraday and long-term follow
with their own gates.

## 1. What is tested

| item | value |
|---|---|
| decision | at the close of day *t*, for each stock: will it beat the market (median of the universe) over the next **10** sessions? (5 reported) |
| universe | Branch B's stocks; rows = Branch B's walk-forward test windows (2023-05→12, 2024-05→12, 2025-05→12, 2026-01→04) |
| branch inputs (out-of-sample only) | B: 1/5/10-day forecasts · C: test predictions (2025-07 on) · D: v2 1d `full` and `no_graph` scores · E: deployed Combo Loss news-risk score, day max and 5-day max, announcement count (2024 on) · Branch A: none (its models are being fetched; it enters with the intraday gate) |
| timing | everything at the close of *t*; news published after 15:30 counts from the next session (`branches.decision_day`) |
| indicators | 21 technical indicators from NSE bhavcopy (`market.INDICATORS`), within-date ranks |
| target | 10-session forward return minus the universe median (`market.forward_abnormal`) |
| XGBoost | 400 trees, depth 4, lr 0.03, subsample 0.8, colsample 0.8, min_child_weight 50; seeds 42/43/44 averaged |
| overnight GA | every 20 decision dates; last 250 labelled dates, newest 40 held out for fitness (10-session embargo); population 20 × 10 generations, tournament 3, uniform crossover 0.8, mutation 0.05, elitism; fitness = held-out mean daily rank IC − 0.002 per indicator; branch outputs always kept |
| walk-forward | fold 1 tests 2025-05→12, fold 2 tests 2026-01→05; at each refit only rows with date ≤ session − 11 are used (outcome already known) |
| fuzzy controller | `fuzzy.py`: confidence, risk-reward (3×ATR target / 2×ATR stop for short-term), news risk → size; ≤ 1 % of the fund lost at the stop, ≤ 10 % of the fund per stock |
| backtest | ₹10 lakh, ≤ 20 positions, enter at the close when S ≥ 0.55, exit at stop / target (stop first if both) / 10 sessions; 0.30 % round-trip cost; folds compounded |

## 2. Criteria (pooled over both test folds)

| id | question | pass condition |
|---|---|---|
| **D1** | does the assembler beat Branch B alone? | daily rank IC (h10) gain ≥ **+0.005**, overlap-adjusted t ≥ **2.0**, and gain > 0 in **both** folds |
| **D2** | does the overnight GA earn its place? | GA system IC ≥ branch-outputs-only XGBoost IC **+ 0.003** |
| **D3** | is it profitable after costs? | top-decile 10-day excess return net of 0.30 % > 0, **and** the fuzzy-sized portfolio's return > 0 |
| **D4** | does fuzzy sizing beat fixed sizing? | fuzzy return / \|max drawdown\| ≥ the fixed-size portfolio's (same signals, stops, exits) |

**PASS = D1 and D3 and D4.** D2 decides only whether the deployed model uses the GA's
indicators (D2 pass) or all indicators (D2 fail); either way the result is reported.

Reported, not gating: IC of every variant (GA, branch-only, all indicators, plain blend,
B alone) at h5 and h10; per-fold ICs; decile spreads; Branch B alone in the same backtest;
the GA's choices and fitness at each refit; feature importances of the deployed model.

## 3. Known limits, stated first

- Branch E's scores before 2024 and C's before 2025-07 do not exist; XGBoost sees them as
  missing. E's validation half-year (2024-01→06) was used to pick E's checkpoint.
- Rows exist only inside Branch B's test windows; the gaps between windows are not traded.
- One universe, one cost assumption; slippage beyond 0.30 % is not modelled.
