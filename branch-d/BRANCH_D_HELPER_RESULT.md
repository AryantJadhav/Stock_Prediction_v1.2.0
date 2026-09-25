# Branch D as a helper to Branch B — Result

**Verdict: PASS.** Adding Branch D's 1d score to Branch B's ranking improves it, clearly
and in every period. Run 2026-09-25 00:40 IST, exactly as registered in
[`BRANCH_D_HELPER_PREREGISTERED_GATE.md`](BRANCH_D_HELPER_PREREGISTERED_GATE.md) (hashes in
the activity log, frozen before D was joined to B). Numbers from
`artifacts/helper/additivity.json`.

**But read point 2 before you give the relations credit.** Most of the help comes from
short-term reversal, which Branch D's model carries but does not need its relations for.

## Gate (h1, Branch B expanding walk-forward)

| criterion | required | result | |
|---|---|---|---|
| **H1** blend beats B | gain ≥ +0.002 and t ≥ 2.0 | gain **+0.0258**, t **8.60** | PASS |
| **H2** consistent | ≥ 3 of 4 blocks | **4 of 4** (+0.0265, +0.0268, +0.0250, +0.0193) | PASS |
| **H3** fixed-window B too | gain > 0 | **+0.0267** | PASS |

351 dates, 154,367 stock-days, 2023-05 → 2026-01. Mean per-date Spearman IC:

| horizon | B alone | D `full` alone | blend − B | D `no_graph`: blend − B | reversal rule: blend − B |
|---|---|---|---|---|---|
| h1  | +0.0054 | +0.0408 | **+0.0258** (t 8.6) | +0.0312 (t 10.0) | +0.0275 (t 7.4) |
| h5  | +0.0051 | +0.0296 | **+0.0183** (t 5.6) | +0.0181 (t 5.8) | +0.0174 (t 4.7) |
| h10 | +0.0086 | +0.0262 | **+0.0148** (t 4.8) | +0.0170 (t 5.9) | +0.0134 (t 3.8) |

Top liquidity quartile (38,069 stock-days): blend − B = +0.0187 (h1, t 3.6), +0.0178 (h5),
+0.0120 (h10). Rank agreement between B and D ≈ +0.02 — they look at different things.

## What it means

**1. Branch D adds to Branch B, and by a lot relative to B.** On these dates B's own IC is
small (+0.005 to +0.009); D's is 3–8 times larger. The two are almost uncorrelated, so
combining them works. It holds in every block, with either B run, in the liquid names, and
at every horizon.

**2. The help is mostly short-term reversal, not the relations.** D's no-relation model
helps as much or more at h1–h10, and the one-line reversal rule nearly as much. This matches
the v2 finding: the value is in each stock's own recent move.

**3. It is not only bad prices bouncing back** (post-hoc check, not part of the gate). A
wrong price on day *t* would reverse on *t*+1 and fake a reversal signal. Skipping day
*t*+1 and measuring from the close of *t*+1 onward, D `full` still adds +0.0103 (to *t*+2,
t 3.3), +0.0086 (to *t*+5, t 2.5) and +0.0087 (to *t*+10, t 2.8). Past that first day, D
`full` is the best of the three (IC +0.018/+0.015/+0.017 vs no_graph +0.014/+0.011/+0.016
and reversal +0.017/+0.011/+0.010) — a hint that the relations help at the slower part.
That was not pre-registered, so it is a hint only.

**4. An equal blend is not the best mix, but it is what was tested.** On these dates D
alone ranks better than the 50/50 blend (h1 +0.041 vs +0.031). Choosing a different
weight *now*, after seeing this, would be fitting to the test. The assembler uses the
tested 50/50 blend; any other weight needs its own test on new data.

## Limits

- **No live scores yet.** The daily price data on this PC thins out after 2026-04 (≈ 30
  stocks a day from May) and the crude/gold/USDINR series end 2026-01-29, so Branch D cannot
  score current dates until the data is brought up to date.
- Out-of-sample D scores exist only for 2023-01-02 → 2026-01-28 (its six test periods).
- B's outcomes come from B's corpus (date-swap defect); the repaired calendar removes phantom
  dates, not every bad price — point 3 is the check on that.
- D was designed after seeing these periods (v2 disclosure). Confirm on data after 2026-01.
