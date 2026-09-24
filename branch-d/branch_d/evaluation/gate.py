"""The pre-registered decision gate. Constants here are quoted verbatim in
BRANCH_D_PREREGISTERED_GATE.md and must not change after the gate run starts.
"""
from __future__ import annotations

MIN_POOLED_AUC = 0.505          # G1: the full model beats chance, pooled over test folds
MIN_FOLDS_ABOVE_CHANCE = 5      # G1: ... and in at least this many of the 6 folds
MIN_FOLDS_BEATING_CONTROL = 5   # G2/M: wins over the comparison model in >= this many folds
MIN_POOLED_AUC_GAIN = 0.002     # G2/M: and by at least this much, pooled


def _beats(a: dict, b: dict, pooled_a: float | None, pooled_b: float | None) -> dict:
    folds = sorted(a)
    wins = sum(1 for f in folds if a[f] is not None and b[f] is not None and a[f] > b[f])
    gain = None if pooled_a is None or pooled_b is None else pooled_a - pooled_b
    return {"folds_won": wins, "folds": len(folds), "pooled_gain": gain,
            "pass": wins >= MIN_FOLDS_BEATING_CONTROL and gain is not None
                    and gain >= MIN_POOLED_AUC_GAIN}


def evaluate_gate(fold_auc: dict[str, dict[str, float | None]],
                  pooled_auc: dict[str, float | None]) -> dict:
    """fold_auc[variant][fold] and pooled_auc[variant] are test-set AUCs of the
    seed-ensembled probabilities."""
    full = fold_auc["full"]
    above = sum(1 for v in full.values() if v is not None and v > 0.5)
    g1 = {"pooled_auc": pooled_auc["full"], "folds_above_chance": above, "folds": len(full),
          "pass": pooled_auc["full"] is not None and pooled_auc["full"] >= MIN_POOLED_AUC
                  and above >= MIN_FOLDS_ABOVE_CHANCE}
    g2 = _beats(full, fold_auc["no_graph"], pooled_auc["full"], pooled_auc["no_graph"])
    macro = _beats(full, fold_auc["stock_graph"], pooled_auc["full"], pooled_auc["stock_graph"])
    return {"G1_signal": g1, "G2_relations_beat_no_graph": g2,
            "M_macro_nodes_beat_stock_graph": macro,
            "verdict": "PASS" if g1["pass"] and g2["pass"] else "FAIL"}
