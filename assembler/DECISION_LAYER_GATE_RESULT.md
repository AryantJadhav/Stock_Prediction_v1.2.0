# Decision Layer (short-term, 1–2 weeks) — Gate Result

**Verdict: FAIL — on D1's significance test only.** The assembler ranks stocks better than
Branch B alone in both test folds (+0.0135 IC, +36 %), but the gain is not statistically
firm (t = 0.52, needed 2.0). The overnight GA earns its place (D2), the system is
profitable after costs (D3), and fuzzy sizing beats fixed sizing (D4).

Run 2026-10-15 23:54 → 2026-10-16 00:05 IST, as registered in
[`DECISION_LAYER_PREREGISTERED_GATE.md`](DECISION_LAYER_PREREGISTERED_GATE.md) (frozen
23:53, hashes in the activity log). Numbers from `artifacts/short_term/results.json`.

## Gate

| criterion | required | result | |
|---|---|---|---|
| **D1** beats Branch B alone | IC gain ≥ 0.005, t ≥ 2.0, > 0 in both folds | gain **+0.0135** (fold 1 +0.0139, fold 2 +0.0127), **t = 0.52** | **FAIL** |
| **D2** GA earns its place | GA IC ≥ branch-only + 0.003 | 0.0512 vs 0.0419 (**+0.0093**) | PASS → deployed with GA |
| **D3** profitable after costs | top decile net > 0 and fuzzy portfolio > 0 | top decile **+0.39 %** per 10 days net; portfolio **+12.1 %** | PASS |
| **D4** fuzzy beats fixed sizing | return / \|drawdown\| ≥ fixed | **0.93** vs 0.53 | PASS |

## Ranking skill (daily rank IC vs the next 10 / 5 sessions, both folds pooled)

| variant | IC h10 | IC h5 | fold 1 / fold 2 (h10) |
|---|---|---|---|
| **XGBoost + GA indicators (the system)** | **0.0512** | **0.0500** | 0.054 / 0.044 |
| XGBoost, all 21 indicators | 0.0496 | 0.0474 | 0.057 / 0.030 |
| XGBoost, branch outputs only | 0.0419 | 0.0396 | 0.042 / 0.041 |
| Branch B alone | 0.0377 | 0.0293 | 0.040 / 0.031 |
| plain average of B, C, D ranks | 0.0093 | 0.0059 | 0.014 / −0.002 |

The learned weighting matters: simply averaging the branches is almost useless (0.009),
while XGBoost turns the same inputs into 0.042, and the GA's indicators lift it to 0.051.
The GA kept 1–7 of the 21 indicators per night; most often distance from the 52-week high,
20-day turnover, 5/10/60-day momentum and 60-day volatility. In the deployed model, Branch
C's forecast has the largest weight (11 %), then B's 5-day and 1-day forecasts.

## Backtest (₹10 lakh, ≤ 20 positions, 0.30 % round-trip costs)

| | return | max drawdown | Sharpe | trades | hit rate |
|---|---|---|---|---|---|
| **system + fuzzy sizing** | **+12.1 %** | −13.0 % | 0.81 | 440 | 48.6 % |
| system + fixed sizing | +7.1 % | −13.5 % | 0.52 | 555 | 45.4 % |
| Branch B alone (top 10 %), fixed | −6.3 % | −19.9 % | −0.32 | 548 | 43.3 % |
| *market: every stock, equal weight* | *+10.8 %* | *≈ −13 %* | | | |

By fold: system + fuzzy **+17.7 %** vs market +5.7 % (May 2025 → Jan 2026); **−4.8 %** vs
market +4.8 % (Jan → Jun 2026).

## What it means

- The assembler is a real step up from Branch B alone: better ranking in every fold, and a
  portfolio that made money where B alone lost it.
- Over the whole test it roughly **matched the market** (+12.1 % vs +10.8 %): it beat it
  clearly in one period and lagged it in the other. Two test periods are not enough to call
  that edge reliable, which is also what D1's t-test says.
- Fuzzy sizing works as intended: same signals, more return for the same drawdown —
  it skips weak trades (440 vs 555) and sizes the confident ones up.

## Limits

- Long-only; only Branch B's test windows (≈ 11 months); one cost assumption.
- Branch A is not in it yet (its models are still downloading).

## Saved (this PC)

`models/short_term/`: XGBoost × 3 seeds, features (branch outputs + GA's 4 indicators),
importances, `CHECKSUMS.sha256` (verified).
