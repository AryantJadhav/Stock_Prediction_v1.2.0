# Decision Layer (intraday) — Pre-Registered Gate

**Status: FROZEN before the walk-forward run on real data.**
**No criterion in this document may be changed. A revision is a new experiment.**

## 1. What is tested

| item | value |
|---|---|
| decision | at the close of every 15-minute bar: will the stock beat the bar's cross-sectional median over the next **4 bars** (1 hour), inside the same session? |
| data | live 1-minute capture `stock_market_new_data`, 2026-07-27 → 2026-09-24 (sessions with ≥ 200 stocks), Branch B's stock list — data no intraday branch model was trained on |
| Branch A | each company's own 15m HCLA model (`models_drive/<SYM>/<SYM>_15m.best.keras`), scored by `branch-a/score_live.py` with Branch A's own resampler, indicators, GAF / sequence / tactical inputs and company context: p(BULLISH), p(BEARISH), their difference |
| Branch D | v2 15m relational model on the same data (`branch-d/test_new_data.py`): score and within-bar percentile |
| Branch E | highest deployed Combo Loss news-risk score among the company's announcements published after the previous close and before this bar's close |
| indicators (GA chooses) | 17 (`intraday.INTRA_IND`): momentum / volatility / RSI / MACD / Bollinger / ATR / SMA distance / volume z on 15m bars, bar of the day, return since the open |
| features | within-bar percentile ranks; missing stays missing |
| XGBoost | 300 trees, depth 4, lr 0.03, subsample / colsample 0.8, min_child_weight 50; seeds 42/43/44 |
| GA | before **every** test session: last 150 bars of earlier sessions, newest 50 held out, 4-bar embargo; population 20 × 10 generations as the other layers |
| walk-forward | sessions 1–9 warm-up / first training; sessions 10 → last are tested, each trained on all earlier sessions only |
| baselines | Branch A alone (p(BULLISH) − p(BEARISH)) and Branch D alone; the better of the two is "best single branch" |
| backtest | ₹10 lakh, ≤ 20 positions, entries at a bar's close with S ≥ 0.55 and > 4 bars left in the session; stop 1 × / target 1.5 × the 14-bar ATR scaled to 4 bars; exit at stop / target / 4 bars; 0.10 % round trip; long only |

## 2. Criteria

| id | question | pass condition |
|---|---|---|
| **I1** | beats the best single branch? | per-bar rank IC gain ≥ **+0.005**, overlap-adjusted t ≥ **2.0** (÷ √4) |
| **I2** | GA earns its place? | GA system IC ≥ branch-outputs-only XGBoost **+ 0.003** |
| **I3** | profitable after costs? | top-decile 4-bar excess return net of 0.10 % > 0, **and** fuzzy portfolio return > 0 |
| **I4** | fuzzy beats fixed sizing? | fuzzy return / \|max drawdown\| ≥ fixed-size portfolio's |

**PASS = I1 and I3 and I4.** I2 decides whether the deployed model uses the GA's indicators.

## 3. Known limits, stated first

- About 15 test sessions, with gaps in the capture (6–21 Aug, 4–14 Sep).
- Branch A needs 60 bars of history, so its first scores start on the third session.
- Long only; one cost assumption; no slippage beyond it.
