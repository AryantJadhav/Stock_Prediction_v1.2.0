# Decision Layer (intraday: next 5, 15 and 45 minutes) — Pre-Registered Gate

**Status: FROZEN before the walk-forward runs on real data.**
**No criterion in this document may be changed. A revision is a new experiment.**

Replaces the single 1-hour intraday horizon (`DECISION_LAYER_INTRADAY_PREREGISTERED_GATE.md`)
at the owner's request: intraday predictions for the next **5, 15 and 45 minutes**. Code:
`assembler/decision/intraday_multi.py`.

## 1. What is tested (each horizon on its own)

| horizon | bars | look-ahead | Branch D input |
|---|---|---|---|
| **5m** | 5-minute | 1 bar | v2 5m relational model |
| **15m** | 15-minute | 1 bar | v2 15m model |
| **45m** | 15-minute | 3 bars | v2 15m model |

| item | value |
|---|---|
| question | at a bar's close: will the stock beat that bar's cross-sectional median over the look-ahead, inside the same session? |
| data | live 1-minute capture 2026-07-27 → 2026-09-24 (sessions with ≥ 200 stocks), Branch B's stocks |
| inputs | Branch D score and within-bar percentile; Branch E news risk (latest announcement since the previous close, before the bar's close); 17 indicators (`intraday.INTRA_IND`) the GA chooses among. **Branch A excluded** (the live loop runs without it). One feature builder (`build_rows`) for test and live |
| XGBoost | 300 trees, depth 4, lr 0.03, subsample / colsample 0.8, min_child_weight 50; seeds 42/43/44 |
| GA | 15m / 45m: before every test session, last 6 sessions, newest 2 held out; 5m: before every 3rd test session, last 4 sessions, newest 1 held out, population 12 × 8 generations (compute). Embargo = look-ahead |
| walk-forward | sessions 1–9 training only; sessions 10 → 25 tested, each trained on earlier sessions only |
| baseline | Branch D alone (its percentile) |
| backtest | ₹10 lakh, ≤ 20 positions, entries at a bar's close with S ≥ 0.55 and the look-ahead still inside the session; stop 1 × / target 1.5 × the stock's own 14-bar ATR scaled by √look-ahead; exit at stop / target / look-ahead; 0.10 % round trip; long only |

## 2. Criteria (per horizon)

| id | question | pass condition |
|---|---|---|
| **M1** | beats Branch D alone? | per-bar rank IC gain ≥ **+0.005** and overlap-adjusted t ≥ **2.0** (÷ √look-ahead) |
| **M2** | GA earns its place? | GA IC ≥ branch-inputs-only XGBoost **+ 0.003** |
| **M3** | profitable after costs? | top-decile excess return over the look-ahead net of 0.10 % > 0, **and** fuzzy portfolio > 0 |
| **M4** | fuzzy beats fixed sizing? | fuzzy return / \|max drawdown\| ≥ fixed's |

**PASS = M1 and M3 and M4.** M2 decides whether the deployed model uses the GA's indicators.

## 3. Known limits, stated first

- 16 test sessions with capture gaps (6–21 Aug, 4–14 Sep).
- The shorter the horizon, the smaller the move against the same 0.10 % cost: the 1-hour layer's
  edge was already below costs, so M3 is the likely failure at 5 and 15 minutes.
- Long only; no slippage beyond the cost.
