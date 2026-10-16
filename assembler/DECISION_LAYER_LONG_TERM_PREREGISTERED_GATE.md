# Decision Layer (long-term, 1–6 months) — Pre-Registered Gate

**Status: FROZEN before the walk-forward run on real data.**
**No criterion in this document may be changed. A revision is a new experiment.**

## 1. What is tested

| item | value |
|---|---|
| decision | first trading day of each month, at the close: will the stock beat the universe median over the next **63** sessions (≈ 3 months)? 21 and 126 sessions reported |
| universe / rows | Branch B's stocks; 57 monthly dates 2022-02 → 2026-10 (≈ 455 stocks each); labelled through 2026-07 |
| base inputs (always in) | point-in-time fundamentals from `stock_data.fundamentals` (`available_from` ≤ date): P/E, P/B, ROE, ROA, debt/equity, net margin, EBITDA margin, cash/assets, revenue growth, profit growth, log market cap; Branch B's 10-day forecast and Branch E's 21-day news risk where they exist |
| indicators (GA chooses) | 14 long-horizon indicators (`long_term.LONG_INDICATORS`) |
| all features | within-date percentile ranks; missing stays missing |
| XGBoost | 300 trees, depth 3, lr 0.03, subsample / colsample 0.8, min_child_weight 30; seeds 42/43/44 |
| GA (each month) | last 24 labelled months, newest 6 held out, 3-month embargo; population 20 × 10 generations, as the short-term GA |
| walk-forward | test months 2023-07 → 2026-07; each month trained only on rows with date ≤ decision − 64 sessions |
| baseline | **12-1 momentum** (return from 12 months ago to 1 month ago), the classic long-horizon stock-ranking rule |
| backtest | ₹10 lakh, ≤ 20 positions, monthly entries with S ≥ 0.55, stop 3 × ATR / target 6 × ATR / 63-session exit, 0.30 % round trip, fuzzy period "long" |

## 2. Criteria

| id | question | pass condition |
|---|---|---|
| **L1** | does it beat classic momentum? | monthly rank IC (h63) gain over 12-1 momentum ≥ **+0.01**, overlap-adjusted t ≥ **2.0** (÷ √3) |
| **L2** | does the GA earn its place? | GA system IC ≥ fundamentals-and-context-only XGBoost IC **+ 0.005** |
| **L3** | profitable after costs? | top-decile 63-session excess return net of 0.30 % > 0, **and** fuzzy portfolio return > 0 |
| **L4** | fuzzy beats fixed sizing? | fuzzy return / \|max drawdown\| ≥ fixed-size portfolio's |

**PASS = L1 and L3 and L4.** L2 decides whether the deployed model uses the GA's indicators.
The equal-weight market's return over the same period is reported alongside.

## 3. Known limits, stated first

- Fundamentals become available from 2022-07 and are mostly annual (≈ 4 reports per company);
  revenue / profit growth need two reports, so they start later.
- 37 test months with 3-month outcomes ≈ 12 independent periods: the t-test is strict on purpose.
- Long-only; Branch B and E inputs exist only in parts of the period.
