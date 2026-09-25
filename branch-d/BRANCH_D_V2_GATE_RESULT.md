# Branch D v2 — Gate Result

**Verdict: FAIL on all six timeframes.** No timeframe passes G2: the relations do not add
enough over the same network without them. Run `branch_d_v2_relational`, 2026-09-24 21:50 →
2026-09-25 00:30 IST, exactly as registered in
[`BRANCH_D_V2_PREREGISTERED_GATE.md`](BRANCH_D_V2_PREREGISTERED_GATE.md) (frozen before the
run, hashes in the activity log). Every number below is from
`artifacts/v2/branch_d_v2_relational/<tf>/summary.json` and `fold*.json`.

Read the disclosure in the gate document first: v2 was designed from what v1 showed on the
same test periods, so even a pass would have been weak evidence. A fail is not weakened by that.

## Gate

Metric: cross-sectional AUC — for each test bar, how well the score ranks stocks that beat
the market next bar above those that don't; 0.5 = no skill. Pooled over all six test blocks.

| tf | full | no_graph | reversal rule | G1 signal | G2 beats no_graph (≥5/6, ≥+0.002) | G3 beats reversal (≥5/6, ≥+0.002) | verdict |
|---|---|---|---|---|---|---|---|
| 3m  | 0.5730 | 0.5712 | 0.5627 | 6/6 PASS | 6/6, +0.0018 **FAIL** | 6/6, +0.0102 PASS | **FAIL** |
| 5m  | 0.5630 | 0.5614 | 0.5547 | 6/6 PASS | 6/6, +0.0017 **FAIL** | 6/6, +0.0084 PASS | **FAIL** |
| 15m | 0.5385 | 0.5386 | 0.5350 | 6/6 PASS | 3/6, −0.0001 **FAIL** | 6/6, +0.0036 PASS | **FAIL** |
| 45m | 0.5233 | 0.5249 | 0.5183 | 6/6 PASS | 1/6, −0.0015 **FAIL** | 6/6, +0.0050 PASS | **FAIL** |
| 1h  | 0.5242 | 0.5269 | 0.5148 | 6/6 PASS | 0/6, −0.0027 **FAIL** | 6/6, +0.0093 PASS | **FAIL** |
| 1d  | 0.5177 | 0.5205 | 0.5183 | 6/6 PASS | 2/6, −0.0029 **FAIL** | 3/6, −0.0007 **FAIL** | **FAIL** |

On 3m and 5m the relations help in **every** fold, but by less than the pre-registered
+0.002. By the gate's rule these stay failed; the threshold is not moved after the fact.

## Per fold (full / no_graph / reversal)

| tf | 2023 H1 | 2023 H2 | 2024 H1 | 2024 H2 | 2025 H1 | 2025-07 → 2026-01 |
|---|---|---|---|---|---|---|
| 3m  | .5830/.5813/.5716 | .5807/.5787/.5677 | .5686/.5674/.5583 | .5690/.5674/.5595 | .5660/.5642/.5581 | .5708/.5686/.5615 |
| 5m  | .5703/.5688/.5608 | .5713/.5698/.5608 | .5612/.5599/.5530 | .5597/.5580/.5515 | .5566/.5549/.5504 | .5597/.5575/.5520 |
| 15m | .5432/.5445/.5397 | .5455/.5463/.5428 | .5389/.5389/.5353 | .5379/.5369/.5333 | .5321/.5320/.5294 | .5343/.5340/.5302 |
| 45m | .5263/.5289/.5249 | .5284/.5316/.5218 | .5257/.5291/.5217 | .5223/.5225/.5180 | .5158/.5155/.5093 | .5218/.5222/.5147 |
| 1h  | .5262/.5321/.5226 | .5281/.5308/.5147 | .5266/.5299/.5189 | .5229/.5250/.5147 | .5183/.5186/.5079 | .5232/.5253/.5107 |
| 1d  | .5058/.5184/.5214 | .5205/.5275/.5265 | .5182/.5149/.5106 | .5154/.5140/.5127 | .5195/.5200/.5211 | .5256/.5274/.5180 |

433–484 stocks per fold; test bars per fold ≈ 15,000 (3m), 9,000 (5m), 3,000 (15m),
1,100 (45m), 850 (1h), 122 (1d).

## What the run shows

**1. Changing the target worked.** Asking "will this stock beat the market next bar?"
instead of "will it go up?" removed the market direction nobody can predict. Every
timeframe now has a real ranking signal in every fold (G1 6/6 everywhere), against v1's
pooled 0.5016.

**2. The signal is the stock's own recent pattern, not its relations.** The network with no
relations at all (`no_graph`) already beats the reversal rule on 3m–1h by 0.004–0.012.
Adding seven relation types lifts that by +0.0017/+0.0018 on 3m/5m, nothing on 15m, and
makes 45m, 1h and 1d *worse*. v2 fixed v1's failure (the graph drowning the stock's own
signal — the self path now keeps it), but the relations do not carry much extra.

**3. The shorter the bar, the more there is — and the more the relations matter.** Signal
falls steadily from 3m (0.573) to 1d (0.518). The only positive relation effect is on
3m/5m, which is where the spillover study found next-bar follow-through (0.5–1.6 bps on
3m–15m, none at 1h/1d). The two studies agree.

**4. Which relations the model used (3m/5m).** Switching one relation off at inference
lowers xs-AUC by (×10⁻⁴, mean over folds):

| tf | heavyweight | driver | macro | sector index | industry | sector | co-movement | macro inputs |
|---|---|---|---|---|---|---|---|---|
| 3m  | +1.4 | +0.9 | +0.1 | **+8.2** | **+8.7** | +0.5 | **+6.2** | −0.1 |
| 5m  | +1.3 | +0.9 | +0.1 | **+9.6** | **+9.8** | +0.6 | **+5.5** | −0.1 |
| 15m | +2.8 | +0.2 | −0.7 | +9.4 | +4.9 | +0.4 | +2.4 | −0.9 |
| 45m | +6.8 | +1.2 | −1.0 | +16.8 | +15.8 | +0.7 | +0.3 | −2.0 |
| 1h  | −1.6 | +2.3 | −3.1 | +10.3 | +12.3 | +2.4 | +0.2 | −4.0 |
| 1d  | −4.8 | +4.0 | −3.3 | +8.8 | +8.1 | +8.1 | −3.7 | −3.2 |

What peers in the same **sectoral index** and **industry** just did, and **co-moving**
stocks, are what the model routes through. **Heavyweight → peers** carries a little
(+1–3 ×10⁻⁴ on the short timeframes). **Crude, gold and USDINR carry nothing**: switching
the macro relation or the macro inputs off changes xs-AUC by ≤ 0.0001 on 3m/5m and
*improves* it on 15m–1d. On 45m–1d the model leans on the relations as much as on 3m
(large occlusion drops) yet the no-relation model is better — there the relations are
fitted, but they don't generalise.

Learned relation gates (layer 1 / layer 2, mean over folds × seeds) say the same in
another way: on 3m/5m sector index (0.29–0.32 / 0.57–0.62) and industry get the largest
weights and macro the smallest (0.20–0.24 / 0.24–0.27); on 45m–1d all gates sit at
≈ 0.6–0.7 — the model did not learn to tell the relations apart there.

**5. The edge is too small to trade on.** Top-minus-bottom decile of next-bar abnormal
return (gross, long the best 10 %, short the worst 10 %, one bar):

| tf | full (bps/bar) | no_graph | reversal | full, first → last fold |
|---|---|---|---|---|
| 3m  | 5.9 | 5.5 | 4.9 | 8.3 → 4.3 |
| 5m  | 5.9 | 5.5 | 4.7 | 7.6 → 4.3 |
| 15m | 5.2 | 4.9 | 3.9 | 5.2 → 3.6 |
| 45m | 5.1 | 5.7 | 2.8 | 4.8 → 4.1 |
| 1h  | 6.6 | 7.3 | 2.7 | 6.3 → 5.1 |
| 1d  | 19.6 | 29.6 | 29.0 | 19.3 → 17.7 |

Capturing it means turning the whole book over every bar. Not measured here, but on NSE
intraday equity the statutory costs alone (STT on the sell side, exchange, stamp, GST) are
roughly 3 bps per round trip, before the bid-ask spread, and a long-short book pays that on
both legs. 4–6 bps gross per bar does not survive that. The edge has also **halved from
2023 to late 2025** on 3m/5m. On 1d, where the spread is larger, the relations lower it.

**6. Short timeframes were still improving when training stopped.** On 3m and 5m the best
validation epoch has a median of 27 of the 30 allowed. More epochs might add a little;
that would be a new experiment, not a revision of this one.

## What this means for Branch D

- As a stand-alone predictor, Branch D v2 is **not usable**: it fails its gate, and the
  part of its signal that survives is not from the relations and is below trading costs.
- The relation data it built is solid and reusable: per-stock sector-index, industry,
  heavyweight and commodity/currency links with train-only co-movement, and the sectoral
  context (what peers just did) that the model found most useful on 3m/5m.
- Next step chosen by the user (2026-09-25): use Branch D **as a helper** — expose its
  score and relation context as inputs to the other branches / assembler, and test there
  whether they add anything, under a new pre-registered gate.

## Deployable models (this PC)

`models/v2/current/<tf>/` for each of the six timeframes: the `full` model (3 seeds)
trained on 2021-01 → 2025-07, validated on 2025-07 → 2026-01, with its relation matrices,
node list, feature scales, `model_meta.json` (gate verdict FAIL) and `CHECKSUMS.sha256`.
Kept for use as a helper signal, not for trading on their own.
