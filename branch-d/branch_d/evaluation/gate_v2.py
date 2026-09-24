"""Branch D v2 pre-registered gate, applied separately to each timeframe. The constants
are quoted in BRANCH_D_V2_PREREGISTERED_GATE.md and must not change once the run starts.

All metrics are cross-sectional AUC (mean over bars of the AUC across stocks) of the
three-seed ensemble on test bars.
"""
from __future__ import annotations

MIN_POOLED_XS_AUC = 0.505       # G1
MIN_FOLDS_ABOVE_CHANCE = 5      # G1
MIN_FOLDS_BEATING = 5           # G2, G3
MIN_POOLED_GAIN = 0.002         # G2, G3


def _beats(a: dict, b: dict, pa: float | None, pb: float | None) -> dict:
    folds = sorted(a)
    wins = sum(1 for f in folds if a[f] is not None and b[f] is not None and a[f] > b[f])
    gain = None if pa is None or pb is None else pa - pb
    return {"folds_won": wins, "folds": len(folds), "pooled_gain": gain,
            "pass": wins >= MIN_FOLDS_BEATING and gain is not None and gain >= MIN_POOLED_GAIN}


def evaluate_gate_v2(fold: dict[str, dict[str, float | None]], pooled: dict[str, float | None]) -> dict:
    """fold[name][fold_id], pooled[name] for name in {'full', 'no_graph', 'reversal'}."""
    full = fold["full"]
    above = sum(1 for v in full.values() if v is not None and v > 0.5)
    g1 = {"pooled_xs_auc": pooled["full"], "folds_above_chance": above, "folds": len(full),
          "pass": pooled["full"] is not None and pooled["full"] >= MIN_POOLED_XS_AUC
                  and above >= MIN_FOLDS_ABOVE_CHANCE}
    g2 = _beats(full, fold["no_graph"], pooled["full"], pooled["no_graph"])
    g3 = _beats(full, fold["reversal"], pooled["full"], pooled["reversal"])
    return {"G1_signal": g1, "G2_beats_no_graph": g2, "G3_beats_reversal_rule": g3,
            "verdict": "PASS" if g1["pass"] and g2["pass"] and g3["pass"] else "FAIL"}
