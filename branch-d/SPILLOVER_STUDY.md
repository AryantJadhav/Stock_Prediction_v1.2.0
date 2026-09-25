# Heavyweight spillover — does one big stock's bad day drag its sector?

Question from the project owner: when a heavyweight has bad news, does the whole sector
fall — and can that be used to predict? Run 2026-09-23 with `spillover_study.py`
(read-only; rules fixed in its docstring before any result was seen). Outputs in
`artifacts/relations/`: `stock_weights_latest.csv`, `spillover_events.csv`,
`spillover_results.json`.

## Step 1 — weightage

Market cap = close × share count (`stock_data.fundamentals`, "Ordinary Shares Number").
Weight = share of the industry's (and sector's) total. **Full** market cap, not NSE's
free-float, so promoter/government-heavy names look heavier than in official index weights.

| industry | biggest | weight |
|---|---|---|
| Oil Gas & Consumable Fuels | RELIANCE, ONGC, COALINDIA | 55.2 %, 9.9 %, 8.2 % |
| Information Technology | TCS, INFY, HCLTECH | 32.6 %, 19.7 %, 13.4 % |
| Financial Services | HDFCBANK, LICI, ICICIBANK | 12.4 %, 9.0 %, 8.5 % |

## Step 2 — spillover

A *shock* is a day a stock beats or trails the market by ≥ 3 %. No earnings-date data
exists, so this stands in for "bad report / news". Heavyweight = ≥ 10 % of its industry the
day before; peers = its smaller industry members. Discovery 2021–2023, confirmation 2024–2026.
Average stock vs the cap-weighted market: **+0.04 % per day** (small caps outperformed), so
that — not zero — is the no-effect level.

| | discovery 2021–23 | confirmation 2024–26 |
|---|---|---|
| heavyweight falls ≥ 3 % → peers **same day** | −0.47 % (t −10.3, 1,047 events) | −0.69 % (t −9.2, 440) |
| heavyweight rises ≥ 3 % → peers **same day** | +0.70 % (t 12.8, 1,352) | +0.68 % (t 11.5, 618) |
| small stock falls ≥ 3 % → peers same day | −0.35 % | −0.38 % |
| small stock rises ≥ 3 % → peers same day | +0.36 % | +0.36 % |
| heavyweight falls → peers **next day**, vs baseline | −0.09 % (t −2.2) | −0.08 % (t −1.1) |
| heavyweight rises → peers **next day**, vs baseline | +0.14 % (t +3.0) | +0.06 % (t +1.2) |

## What it means

1. **The market intuition is right.** When a heavyweight has a big bad day, its smaller
   peers fall with it — in both periods, strongly (t ≈ −9 to −10). Two out of three times
   the peer group ends the day down.
2. **Size matters.** A heavyweight's shock goes with peer moves about 1.3–1.9× larger than
   the same-size shock in a small stock.
3. **But it happens the same day.** By the next day it is mostly priced in. The small
   next-day drift seen in 2021–23 roughly halves and loses significance in 2024–26, so it
   is **not confirmed** as a usable daily signal.
   - Disclosure: the rule as written tested against zero, and by that letter the "rises"
     case passes (t 2.05). Zero was the wrong reference — the average stock drifts +0.04 %
     a day — and against that it does not hold. It is reported as not confirmed.
4. **Same-day is not proven cause.** A sector-wide news item moves the leader and the peers
   together; daily data cannot say who moved first.

## Where this points

The contagion is real but finishes within the day, so the next question is **intraday**:
if a heavyweight drops at 10:00, do its peers follow in the next bar? That also answers
"who moved first". The project trains on six timeframes — **3m, 5m, 15m, 45m, 1h, 1d**
(correcting the 1-minute/5-minute stated in the synopsis) — so the follow-up test,
`spillover_multitf.py`, covers exactly those; see the section below.

## Six timeframes (3m, 5m, 15m, 45m, 1h, 1d)

`spillover_multitf.py`, rules fixed in its docstring before running, and — correcting the
daily study — every effect is measured against the no-event baseline. A shock is a
heavyweight bar beyond **3 standard deviations** of its own abnormal returns at that
timeframe (the deviation measured on 2021–23 only), so the test is comparable across
timeframes. Intraday returns never cross the overnight gap. Full numbers:
`artifacts/relations/spillover_multitf_results.json`.

Peers' excess abnormal return (basis points; 100 bps = 1 %), confirmation period 2024–26,
discovery 2021–23 in brackets:

| timeframe | heavyweight falls: same bar | falls: next bar | heavyweight rises: same bar | rises: next bar | next-bar confirmed? |
|---|---|---|---|---|---|
| 3m | −4.6 (−4.5) | −0.05 (−0.42) | +4.7 (+5.2) | **+0.49** (+0.96), t 4.1 | rises only |
| 5m | −5.7 (−6.0) | −0.38 (−0.35) | +6.3 (+6.5) | **+0.64** (+1.15), t 3.7 | rises only |
| 15m | −10.4 (−9.9) | +0.24 (−0.51) | +11.3 (+12.5) | **+1.63** (+1.72), t 3.9 | rises only |
| 45m | −16.6 (−19.0) | +3.2 (−0.2) | +22.5 (+22.7) | +3.2 (+0.6), t 2.8 | rises, weakly |
| 1h | −16.6 (−20.9) | +0.1 (−0.6) | +30.2 (+26.2) | +2.8 (+1.2), t 1.7 | no |
| 1d | −106.8 (−83.5) | −3.3 (−32.0) | +117.7 (+84.0) | +12.7 (+4.4), t 1.2 | no |

Every same-bar effect is significant in both periods (|t| 6 to 60).

**Reading it**

1. **Contagion is real at every timeframe** and scales with bar length: about 5 bps in a
   3-minute bar, 10 in 15 minutes, 20 in 45 minutes, ~1 % over a day.
2. **When a heavyweight falls, nothing carries into the next bar** — on any timeframe. Peers
   finish reacting within the same bar.
3. **When a heavyweight rises, a small follow-through reaches the next bar on 3m, 5m and 15m**
   (and weakly 45m), in both periods. It does not reach a second bar (skip-one-bar ≈ 0), and
   it is absent at 1h and 1d.
   - Robustness: with 12 tests run, a stricter bar (|t| ≥ 2.87) still passes 3m, 5m and 15m;
     45m does not, and its discovery effect was insignificant — treat 45m as unconfirmed.
   - It roughly halved from 2021–23 to 2024–26 at 3m and 5m, as effects do once noticed.
4. **It is tiny:** 0.5–1.6 bps (0.005–0.016 %) per event. Trading costs on the mostly mid- and
   small-cap peers are several times that, so it is **not a trading signal on its own** — at
   best a small input feature for the 3m–15m models.
5. **Unexplained:** why only good news carries over. Stale prices in thin peers would show up
   in both directions, so they are not the explanation.
