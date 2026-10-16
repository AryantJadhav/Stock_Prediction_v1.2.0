"""Decision layer (short-term) pre-registered gate. Constants frozen with
DECISION_LAYER_PREREGISTERED_GATE.md."""
from __future__ import annotations

D1_MIN_GAIN = 0.005      # assembler IC - Branch B IC, pooled, h10
D1_MIN_T = 2.0           # paired t of the daily IC difference (overlap-adjusted)
D2_MIN_GAIN = 0.003      # GA-chosen indicators over branch outputs only
D4_MIN_RATIO = 1.0       # fuzzy (return / |max drawdown|) >= fixed-size's


def evaluate(r: dict) -> dict:
    d1 = (r["ic_gain_vs_b"] >= D1_MIN_GAIN and r["ic_gain_vs_b_t"] >= D1_MIN_T
          and all(g > 0 for g in r["ic_gain_vs_b_by_fold"]))
    d2 = r["ic_ga"] - r["ic_branch_only"] >= D2_MIN_GAIN
    d3 = r["top_decile_net"] > 0 and r["fuzzy"]["return"] > 0
    calmar = lambda x: x["return"] / abs(x["max_drawdown"]) if x["max_drawdown"] < 0 else float("inf")
    d4 = calmar(r["fuzzy"]) >= D4_MIN_RATIO * calmar(r["fixed"])
    return {"D1_beats_branch_b": bool(d1), "D2_ga_adds_value": bool(d2), "D3_profitable_after_costs": bool(d3),
            "D4_fuzzy_beats_fixed_size": bool(d4),
            "verdict": "PASS" if (d1 and d3 and d4) else "FAIL",
            "deploy_ga": bool(d2)}
