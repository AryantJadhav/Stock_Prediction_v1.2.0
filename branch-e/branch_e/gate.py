"""Branch E pre-registered gate (BRANCH_E_PREREGISTERED_GATE.md). Constants are frozen."""
from __future__ import annotations

G1_MIN_LIFT = 1.5        # PPO's test average precision >= 1.5 x the crash base rate ...
G1_MIN_CI_LOW = 1.0      # ... and the bootstrap 95 % interval of that ratio stays above 1
G2_MIN_GAIN = 0.05       # PPO recall beats FinBERT-alone recall by >= 5 points
G3_MIN_GAIN = 0.02       # PPO recall beats Combo Loss recall by >= 2 points ...
G3_AP_SLACK = 0.005      # ... without giving up more than 0.005 average precision


def evaluate_gate(test: dict, base_rate: float, ci: tuple[float, float]) -> dict:
    ppo, zero, combo = test["ppo"], test["finbert_zero_shot"], test["combo"]
    lift = ppo["ap"] / base_rate if base_rate > 0 else float("nan")
    g1 = lift >= G1_MIN_LIFT and ci[0] > G1_MIN_CI_LOW
    g2 = ppo["recall"] - zero["recall"] >= G2_MIN_GAIN
    g3 = (ppo["recall"] - combo["recall"] >= G3_MIN_GAIN) and (ppo["ap"] >= combo["ap"] - G3_AP_SLACK)
    return {
        "G1_signal": {"ap_over_base": lift, "ci95": list(ci), "pass": bool(g1)},
        "G2_beats_finbert_alone": {"recall_gain": ppo["recall"] - zero["recall"], "pass": bool(g2)},
        "G3_ppo_beats_combo_loss": {"recall_gain": ppo["recall"] - combo["recall"],
                                    "ap_change": ppo["ap"] - combo["ap"], "pass": bool(g3)},
        "verdict": "PASS" if (g1 and g2 and g3) else "FAIL",
    }
