# Decision Layer (long-term, 1–6 months) — Gate Result

**Verdict: FAIL.** Over 3 months, the assembler ranks stocks worse than the simple 12-1
momentum rule (L1), the GA does not help (L2), and fuzzy sizing does slightly worse than
fixed sizing (L4). It is profitable after costs (L3), but far less than simply holding
every stock.

Run 2026-10-16 00:11–00:27 IST, as registered in
[`DECISION_LAYER_LONG_TERM_PREREGISTERED_GATE.md`](DECISION_LAYER_LONG_TERM_PREREGISTERED_GATE.md)
(frozen 00:11, hashes in the activity log). Numbers from `artifacts/long_term/results.json`.

## Gate (37 test months, 2023-07 → 2026-07)

| criterion | required | result | |
|---|---|---|---|
| **L1** beats 12-1 momentum | IC gain ≥ +0.01, t ≥ 2 | **−0.0335**, t −0.95 | FAIL |
| **L2** GA earns its place | GA IC ≥ base-only + 0.005 | 0.0113 vs 0.0194 | FAIL → deployed with all indicators |
| **L3** profitable after costs | top decile net > 0, fuzzy portfolio > 0 | top decile **+3.5 %** per 3 months net; portfolio **+39.5 %** | PASS |
| **L4** fuzzy beats fixed sizing | return / \|drawdown\| ≥ fixed | 1.39 vs 1.75 | FAIL |

## Ranking skill (monthly rank IC)

| variant | 1 month | **3 months** | 6 months |
|---|---|---|---|
| XGBoost + GA indicators | 0.018 | 0.011 | 0.037 |
| XGBoost, fundamentals + context only | 0.017 | 0.019 | 0.046 |
| XGBoost, all indicators | 0.019 | 0.012 | 0.037 |
| **12-1 momentum alone** | **0.025** | **0.045** | **0.052** |

None of these is statistically firm (all t < 1.3), but momentum is ahead at every horizon.

## Backtest (₹10 lakh, ≤ 20 positions, 0.30 % costs, Jul 2023 → Oct 2026)

| | return | max drawdown | Sharpe | trades |
|---|---|---|---|---|
| system + fuzzy sizing | +39.5 % | −28.5 % | 0.66 | 248 |
| system + fixed sizing | +44.7 % | −25.5 % | 0.73 | 346 |
| *market: every stock, equal weight* | ***+85.4 %*** | *−21.9 %* | | |

## What it means

- For 1–6 months, the fundamentals and indicators in this layer, combined by XGBoost, do
  **not** beat the plain momentum rule. In a strong rising market (the equal-weight universe
  gained 85 %), a 20-stock long-only portfolio with tight stops (121 of 248 trades stopped
  out) made less than half of buying everything.
- The fundamentals available are thin: mostly annual, from mid-2022, about 4 reports per
  company. That is likely the main reason the model has little to work with.
- The short-term layer is where the decision layer works (see `DECISION_LAYER_GATE_RESULT.md`).
- To improve long-term: quarterly fundamentals, wider stops for 3-month holds, and testing
  momentum itself as the long-term signal under a new pre-registered gate.

## Saved (this PC)

`models/long_term/`: XGBoost × 3 seeds on all features (GA not used, per L2), importances,
`CHECKSUMS.sha256` (verified).
