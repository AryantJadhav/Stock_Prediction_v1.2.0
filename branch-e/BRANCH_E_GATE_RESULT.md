# Branch E — Gate Result

**Verdict: FAIL (G3).** The news does warn of crashes — strongly and reliably (G1, G2
pass) — but the off-policy PPO step does not add enough over Combo Loss to earn its place.
By the rule written before the run, **Combo Loss, not PPO, is the version to deploy.**

Run 2026-10-12 14:42–14:44 IST, exactly as registered in
[`BRANCH_E_PREREGISTERED_GATE.md`](BRANCH_E_PREREGISTERED_GATE.md) (frozen 14:42, hashes in
the activity log). Numbers from `artifacts/gate_run/results.json`.

## Gate (test period 2024-07-01 → 2026-10-09, 102,760 events, 2,554 crashes = 2.49 %)

| criterion | required | result | |
|---|---|---|---|
| **G1** news warns of crashes | AP ≥ 1.5 × base rate, 95 % CI above 1 | AP **0.1076 = 4.33 ×** base, CI **4.01 – 4.72** | PASS |
| **G2** training beats FinBERT alone | recall + 5 points | **52.6 %** vs 15.1 % (**+37.5** points) | PASS |
| **G3** PPO beats Combo Loss | recall + 2 points, AP within 0.005 | recall **+1.3** points, AP −0.0004 | **FAIL** |

## All four models, same test events, each at its own validation threshold (10 % false alarms)

| model | average precision | crashes caught | missed | false alarms | false-alarm rate |
|---|---|---|---|---|---|
| FinBERT alone (P(negative)) | 0.0370 | 386 (15.1 %) | 2,168 | 10,153 | 10.1 % |
| plain cross-entropy | 0.1077 | 1,296 (50.7 %) | 1,258 | 9,446 | 9.4 % |
| Combo Loss | 0.1080 | 1,311 (51.3 %) | 1,243 | 9,666 | 9.6 % |
| **off-policy PPO** | 0.1076 | 1,344 (52.6 %) | 1,210 | 10,564 | 10.5 % |

PPO's extra 33 crashes came with 898 extra false alarms: it flagged a little more, it did
not rank better (equal average precision). Its best validation round was round 1, 8 and 2
for the three seeds; later rounds got worse (seed 42: 0.1299 at round 1 → 0.109 by
round 20). On this data, the reward penalty moves the threshold, not the ranking — as
expected when both outcomes are known for every example (gate §5).

## What the run shows

**1. FinBERT's sentiment alone barely helps.** Its own "negative" probability catches 15 %
of crashes at a 10 % false-alarm rate — little better than chance (10 %). Corporate
filings are written in neutral language; FinBERT rates the average one 6 % negative.

**2. Training on FinBERT's reading of the text finds half of all crashes.** At a 10 %
false-alarm rate the trained models catch about 51–53 % of crashes, 4.3 × better than
chance in average precision, steady across the whole 2.3-year test.

**3. Most of that comes from *which kind* of announcement it is, but not all** (post-hoc
checks, not part of the gate):
- A rule that only knows each announcement type's crash rate in training reaches AP
  0.080; the models reach 0.108 — the text adds about a third on top of the type.
- Results filings dominate: "Outcome of Board Meeting" holds 1,784 of the 2,554 test
  crashes, and the model catches 1,349 of them. Within results filings alone (crash rate
  9.5 %) the model still ranks crashes 1.5 × better than chance.
- Types it never catches: management changes, auditor changes, resignations, ESOPs.

**4. It detects BIG moves, not which way.** Of the events PPO flags, 11.3 % crash and
11.0 % jump by 5 %+; of those it does not flag, 1.3 % crash and 3.8 % jump. Branch E is
an **event-risk flag** — "this news will move the stock a lot" — not a sentiment
direction signal. That is still useful for risk (sizing down or hedging before results),
but it is not a "crash predictor" in the directional sense.

## What this means

- Use Branch E as a **risk flag** in the assembler: when it fires, expect a large move in
  either direction and shrink position size. Deploy the **Combo Loss** heads
  (`models/current/combo_seed*.pt`), per the gate.
- The PPO code works and is kept (`branch_e/ppo.py`, `models/current/ppo_seed*.pt`); it
  did not beat Combo Loss here.
- A direction signal would need more than headlines — the attached PDFs (results numbers
  vs expectations), which this run does not read.

## Limits

- Headlines only; NSE's boilerplate ("has informed the Exchange about …") hides content.
- The label says the stock fell 5 %+ vs the market after the news, not because of it.
- One run, one split; confirm on data after 2026-10 before relying on it.

## Saved (this PC)

`models/current/`: Combo Loss and PPO heads (3 seeds each), feature scaler, thresholds and
gate verdict in `model_meta.json`, `CHECKSUMS.sha256` (verified). FinBERT itself is the
public `ProsusAI/finbert`, cached in `.hf_cache/`.
