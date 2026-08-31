"""Comprehensive V1 Diagnostic Analysis for Branch C.

Loads V1 predictions and test dataset, computes detailed breakdowns by:
- Per-class precision/recall/F1 + confusion matrix
- Return magnitude buckets
- Market regime (using daily 1d data)
- Liquidity terciles (average daily volume)
- Memory similarity distribution

Produces BRANCH_C_V1_DIAGNOSTIC_REPORT.md
"""
from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from branch_c.evaluation.metrics import calculate_financial_metrics

logger = logging.getLogger(__name__)

# ── Direction labels ──────────────────────────────────────────────
DIRECTION_MAP = {0: "DOWN", 1: "NO_TRADE", 2: "UP"}
DIRECTION_THRESHOLD = 0.005  # ±0.5%


def classify_direction(returns: np.ndarray, threshold: float = DIRECTION_THRESHOLD) -> np.ndarray:
    """Classify returns into direction classes: 0=DOWN, 1=NO_TRADE, 2=UP."""
    dirs = np.ones(len(returns), dtype=np.int64)  # default NO_TRADE
    dirs[returns > threshold] = 2   # UP
    dirs[returns < -threshold] = 0  # DOWN
    return dirs


def confusion_matrix_3class(actual_dirs: np.ndarray, pred_dirs: np.ndarray) -> Dict[str, Any]:
    """Compute 3-class confusion matrix and per-class metrics."""
    labels = [0, 1, 2]
    label_names = ["DOWN", "NO_TRADE", "UP"]
    n = len(labels)

    cm = np.zeros((n, n), dtype=np.int64)
    for a, p in zip(actual_dirs, pred_dirs):
        if 0 <= a < n and 0 <= p < n:
            cm[a, p] += 1

    per_class = {}
    for i, name in enumerate(label_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = int(cm[i, :].sum())
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    overall_accuracy = float(np.trace(cm) / cm.sum()) if cm.sum() > 0 else 0.0

    return {
        "confusion_matrix": cm.tolist(),
        "labels": label_names,
        "per_class": per_class,
        "overall_accuracy": round(overall_accuracy, 4),
    }


def classify_market_regime(
    daily_returns: pd.Series,
    rolling_vol: pd.Series,
) -> pd.Series:
    """Classify each date into one of 6 market regimes using 20-day rolling metrics."""
    regimes = pd.Series("sideways", index=daily_returns.index)
    
    # Use 20-day rolling mean return and 20-day rolling volatility
    roll_ret = daily_returns.rolling(20, min_periods=5).mean()
    vol_median = rolling_vol.median()
    
    # Strong bull: rolling return > +1%
    regimes[roll_ret > 0.01] = "strong_bull"
    # Weak bull: 0 < rolling return <= 1%
    regimes[(roll_ret > 0) & (roll_ret <= 0.01)] = "weak_bull"
    # Weak bear: -1% <= rolling return < 0
    regimes[(roll_ret < 0) & (roll_ret >= -0.01)] = "weak_bear"
    # Strong bear: rolling return < -1%
    regimes[roll_ret < -0.01] = "strong_bear"
    # High volatility: vol > 1.5x median (overrides trend label)
    regimes[rolling_vol > vol_median * 1.5] = "high_volatility"
    
    return regimes


def compute_return_magnitude_buckets(actuals: np.ndarray) -> Dict[str, np.ndarray]:
    """Split samples into |R5| magnitude buckets."""
    abs_returns = np.abs(actuals)
    return {
        "|R5| < 0.5%": abs_returns < 0.005,
        "0.5-1%": (abs_returns >= 0.005) & (abs_returns < 0.01),
        "1-2%": (abs_returns >= 0.01) & (abs_returns < 0.02),
        "2-5%": (abs_returns >= 0.02) & (abs_returns < 0.05),
        ">5%": abs_returns >= 0.05,
    }


def run_v1_diagnostic(
    predictions: np.ndarray,
    actuals: np.ndarray,
    pred_directions: np.ndarray,
    memory_sims: np.ndarray,
    timestamps: Optional[List[str]] = None,
    stock_ids: Optional[List[str]] = None,
    stock_volumes: Optional[Dict[str, float]] = None,
    stock_regimes: Optional[Dict[str, str]] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run comprehensive V1 diagnostic analysis.

    Args:
        predictions: (N,) predicted 5-day returns
        actuals: (N,) actual 5-day returns
        pred_directions: (N,) predicted direction classes (0/1/2)
        memory_sims: (N,) memory similarity scores
        timestamps: Optional list of timestamp strings
        stock_ids: Optional list of stock identifiers
        stock_volumes: Optional {stock_id: avg_daily_volume}
        stock_regimes: Optional {stock_id_date: regime}
        output_dir: Where to save outputs
    """
    results: Dict[str, Any] = {}

    # ── 1. Overall financial metrics ──────────────────────────────
    results["overall_metrics"] = calculate_financial_metrics(
        predictions, actuals,
        timestamps=timestamps,
    )
    results["overall_metrics"]["sample_count"] = len(predictions)

    # ── 2. Per-class confusion matrix ─────────────────────────────
    actual_dirs = classify_direction(actuals)
    results["confusion"] = confusion_matrix_3class(actual_dirs, pred_directions)

    # ── 3. Direction breakdown: actual vs predicted distributions ─
    actual_dist = Counter(actual_dirs.tolist())
    pred_dist = Counter(pred_directions.tolist())
    results["direction_distribution"] = {
        "actual": {DIRECTION_MAP[k]: v for k, v in actual_dist.items()},
        "predicted": {DIRECTION_MAP[k]: v for k, v in pred_dist.items()},
    }

    # ── 4. Return magnitude breakdown ─────────────────────────────
    mag_buckets = compute_return_magnitude_buckets(actuals)
    mag_results = {}
    for bucket_name, mask in mag_buckets.items():
        if mask.sum() > 10:
            bucket_metrics = calculate_financial_metrics(predictions[mask], actuals[mask])
            bucket_metrics["sample_count"] = int(mask.sum())
            bucket_metrics["pct_of_total"] = round(float(mask.mean()) * 100, 2)
            # Per-class accuracy within this bucket
            bucket_cm = confusion_matrix_3class(actual_dirs[mask], pred_directions[mask])
            bucket_metrics["directional_accuracy_pct"] = round(bucket_cm["overall_accuracy"] * 100, 2)
            mag_results[bucket_name] = bucket_metrics
    results["return_magnitude_breakdown"] = mag_results

    # ── 5. Memory similarity distribution ─────────────────────────
    results["memory_similarity_distribution"] = {
        "mean": round(float(np.mean(memory_sims)), 4),
        "std": round(float(np.std(memory_sims)), 4),
        "min": round(float(np.min(memory_sims)), 4),
        "max": round(float(np.max(memory_sims)), 4),
        "p25": round(float(np.percentile(memory_sims, 25)), 4),
        "p50": round(float(np.percentile(memory_sims, 50)), 4),
        "p75": round(float(np.percentile(memory_sims, 75)), 4),
        "p90": round(float(np.percentile(memory_sims, 90)), 4),
    }

    # ── 6. High-confidence vs low-confidence accuracy ─────────────
    sim_median = np.median(memory_sims)
    high_conf_mask = memory_sims >= sim_median
    low_conf_mask = memory_sims < sim_median
    results["confidence_split"] = {
        "high_confidence": {
            "threshold": f">= {sim_median:.4f}",
            "count": int(high_conf_mask.sum()),
            **_safe_metrics(predictions[high_conf_mask], actuals[high_conf_mask],
                           actual_dirs[high_conf_mask], pred_directions[high_conf_mask]),
        },
        "low_confidence": {
            "threshold": f"< {sim_median:.4f}",
            "count": int(low_conf_mask.sum()),
            **_safe_metrics(predictions[low_conf_mask], actuals[low_conf_mask],
                           actual_dirs[low_conf_mask], pred_directions[low_conf_mask]),
        },
    }

    # ── 7. Prediction distribution statistics ─────────────────────
    results["prediction_distribution"] = {
        "mean": round(float(np.mean(predictions)), 6),
        "std": round(float(np.std(predictions)), 6),
        "min": round(float(np.min(predictions)), 6),
        "max": round(float(np.max(predictions)), 6),
        "pct_positive": round(float((predictions > 0).mean()) * 100, 2),
        "pct_negative": round(float((predictions < 0).mean()) * 100, 2),
    }

    # ── 8. Liquidity breakdown (if volumes provided) ──────────────
    if stock_ids is not None and stock_volumes is not None:
        stock_id_arr = np.array(stock_ids)
        vol_arr = np.array([stock_volumes.get(s, 0.0) for s in stock_ids])
        if vol_arr.sum() > 0:
            q33 = np.percentile(vol_arr[vol_arr > 0], 33.3)
            q66 = np.percentile(vol_arr[vol_arr > 0], 66.6)
            liq_results = {}
            for name, mask in [
                ("high_liquidity", vol_arr >= q66),
                ("medium_liquidity", (vol_arr >= q33) & (vol_arr < q66)),
                ("low_liquidity", (vol_arr > 0) & (vol_arr < q33)),
            ]:
                if mask.sum() > 10:
                    liq_results[name] = {
                        **_safe_metrics(predictions[mask], actuals[mask],
                                       actual_dirs[mask], pred_directions[mask]),
                        "sample_count": int(mask.sum()),
                    }
            results["liquidity_breakdown"] = liq_results

    # ── 9. Per-stock performance distribution ─────────────────────
    if stock_ids is not None:
        stock_id_arr = np.array(stock_ids)
        unique_stocks = np.unique(stock_id_arr)
        per_stock_acc = []
        for s in unique_stocks:
            mask = stock_id_arr == s
            if mask.sum() >= 5:
                correct = (pred_directions[mask] == actual_dirs[mask]).mean()
                per_stock_acc.append(correct)
        if per_stock_acc:
            per_stock_acc = np.array(per_stock_acc)
            results["per_stock_accuracy_distribution"] = {
                "num_stocks": len(per_stock_acc),
                "mean": round(float(per_stock_acc.mean()), 4),
                "std": round(float(per_stock_acc.std()), 4),
                "min": round(float(per_stock_acc.min()), 4),
                "max": round(float(per_stock_acc.max()), 4),
                "p10": round(float(np.percentile(per_stock_acc, 10)), 4),
                "p25": round(float(np.percentile(per_stock_acc, 25)), 4),
                "p50": round(float(np.percentile(per_stock_acc, 50)), 4),
                "p75": round(float(np.percentile(per_stock_acc, 75)), 4),
                "p90": round(float(np.percentile(per_stock_acc, 90)), 4),
            }

    # ── Save outputs ──────────────────────────────────────────────
    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        with open(out_path / "v1_diagnostic_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

        report = generate_diagnostic_report(results)
        with open(out_path / "BRANCH_C_V1_DIAGNOSTIC_REPORT.md", "w") as f:
            f.write(report)

        logger.info("Diagnostic report saved to %s", out_path)

    return results


def _safe_metrics(preds, acts, actual_dirs, pred_dirs) -> Dict[str, float]:
    """Compute metrics with safety checks for empty arrays."""
    if len(preds) < 5:
        return {"mae": 0.0, "directional_accuracy_pct": 0.0}
    m = calculate_financial_metrics(preds, acts)
    cm = confusion_matrix_3class(actual_dirs, pred_dirs)
    m["directional_accuracy_pct"] = round(cm["overall_accuracy"] * 100, 2)
    return m


def generate_diagnostic_report(results: Dict[str, Any]) -> str:
    """Generate markdown diagnostic report from analysis results."""
    lines = []
    lines.append("# Branch C — V1 Diagnostic Report\n")
    lines.append("> **Purpose:** Identify WHERE the V1 model errors are concentrated before designing V2 improvements.\n")
    lines.append("---\n")

    # ── Overall Metrics ───────────────────────────────────────────
    om = results.get("overall_metrics", {})
    lines.append("## 1. Overall Test Set Metrics\n")
    lines.append("| Metric | Value |")
    lines.append("|:---|---:|")
    lines.append(f"| **Sample Count** | {om.get('sample_count', 0):,} |")
    lines.append(f"| **MAE** | {om.get('mae', 0):.6f} |")
    lines.append(f"| **RMSE** | {om.get('rmse', 0):.6f} |")
    lines.append(f"| **Directional Accuracy** | {om.get('directional_accuracy_pct', 0):.2f}% |")
    lines.append(f"| **Pearson r** | {om.get('pearson_r', 0):.4f} |")
    lines.append(f"| **Rank IC (Spearman)** | {om.get('rank_ic', 0):.4f} |")
    lines.append(f"| **IC IR** | {om.get('ic_ir', 0):.4f} |")
    lines.append(f"| **IC t-stat** | {om.get('ic_t_stat', 0):.4f} |")
    lines.append(f"| **Positive IC Days** | {om.get('pct_positive_ic_days', 0):.1f}% |")
    lines.append(f"| **Top-Bottom Quintile Spread** | {om.get('top_bottom_quintile_spread', 0):.6f} |")
    lines.append("")

    # ── Confusion Matrix ──────────────────────────────────────────
    cm_data = results.get("confusion", {})
    if cm_data:
        lines.append("## 2. Confusion Matrix & Per-Class Metrics\n")
        cm = cm_data.get("confusion_matrix", [])
        labels = cm_data.get("labels", [])
        lines.append(f"**Overall Accuracy: {cm_data.get('overall_accuracy', 0) * 100:.2f}%**\n")

        lines.append("| Actual \\ Predicted | DOWN | NO_TRADE | UP | Total |")
        lines.append("|:---|---:|---:|---:|---:|")
        for i, label in enumerate(labels):
            row = cm[i] if i < len(cm) else [0, 0, 0]
            total = sum(row)
            lines.append(f"| **{label}** | {row[0]:,} | {row[1]:,} | {row[2]:,} | {total:,} |")
        lines.append("")

        pc = cm_data.get("per_class", {})
        lines.append("| Class | Precision | Recall | F1 | Support |")
        lines.append("|:---|---:|---:|---:|---:|")
        for cls_name in ["DOWN", "NO_TRADE", "UP"]:
            c = pc.get(cls_name, {})
            lines.append(f"| **{cls_name}** | {c.get('precision', 0):.4f} | {c.get('recall', 0):.4f} | {c.get('f1', 0):.4f} | {c.get('support', 0):,} |")
        lines.append("")

    # ── Direction Distribution ────────────────────────────────────
    dd = results.get("direction_distribution", {})
    if dd:
        lines.append("## 3. Direction Distribution (Actual vs Predicted)\n")
        lines.append("| Direction | Actual Count | Predicted Count | Actual % | Predicted % |")
        lines.append("|:---|---:|---:|---:|---:|")
        total_actual = sum(dd.get("actual", {}).values())
        total_pred = sum(dd.get("predicted", {}).values())
        for d in ["DOWN", "NO_TRADE", "UP"]:
            ac = dd.get("actual", {}).get(d, 0)
            pc = dd.get("predicted", {}).get(d, 0)
            ap = ac / total_actual * 100 if total_actual > 0 else 0
            pp = pc / total_pred * 100 if total_pred > 0 else 0
            lines.append(f"| **{d}** | {ac:,} | {pc:,} | {ap:.1f}% | {pp:.1f}% |")
        lines.append("")

    # ── Return Magnitude Breakdown ────────────────────────────────
    mag = results.get("return_magnitude_breakdown", {})
    if mag:
        lines.append("## 4. Performance by Return Magnitude\n")
        lines.append("| Bucket | Samples | % of Total | Dir Acc | MAE | Rank IC |")
        lines.append("|:---|---:|---:|---:|---:|---:|")
        for bucket, m in mag.items():
            lines.append(
                f"| **{bucket}** | {m.get('sample_count', 0):,} | "
                f"{m.get('pct_of_total', 0):.1f}% | "
                f"{m.get('directional_accuracy_pct', 0):.1f}% | "
                f"{m.get('mae', 0):.6f} | "
                f"{m.get('rank_ic', 0):.4f} |"
            )
        lines.append("")

    # ── Memory Similarity Distribution ────────────────────────────
    ms = results.get("memory_similarity_distribution", {})
    if ms:
        lines.append("## 5. Memory Similarity Score Distribution\n")
        lines.append("| Stat | Value |")
        lines.append("|:---|---:|")
        for k, v in ms.items():
            lines.append(f"| **{k}** | {v} |")
        lines.append("")

    # ── Confidence Split ──────────────────────────────────────────
    cs = results.get("confidence_split", {})
    if cs:
        lines.append("## 6. High-Confidence vs Low-Confidence Performance\n")
        lines.append("| Metric | High Confidence | Low Confidence |")
        lines.append("|:---|---:|---:|")
        hc = cs.get("high_confidence", {})
        lc = cs.get("low_confidence", {})
        lines.append(f"| **Threshold** | {hc.get('threshold', '')} | {lc.get('threshold', '')} |")
        lines.append(f"| **Count** | {hc.get('count', 0):,} | {lc.get('count', 0):,} |")
        lines.append(f"| **Dir Accuracy** | {hc.get('directional_accuracy_pct', 0):.2f}% | {lc.get('directional_accuracy_pct', 0):.2f}% |")
        lines.append(f"| **MAE** | {hc.get('mae', 0):.6f} | {lc.get('mae', 0):.6f} |")
        lines.append(f"| **Rank IC** | {hc.get('rank_ic', 0):.4f} | {lc.get('rank_ic', 0):.4f} |")
        lines.append("")

    # ── Prediction Distribution ───────────────────────────────────
    pd_stats = results.get("prediction_distribution", {})
    if pd_stats:
        lines.append("## 7. Prediction Distribution\n")
        lines.append("| Stat | Value |")
        lines.append("|:---|---:|")
        for k, v in pd_stats.items():
            lines.append(f"| **{k}** | {v} |")
        lines.append("")

    # ── Liquidity Breakdown ───────────────────────────────────────
    liq = results.get("liquidity_breakdown", {})
    if liq:
        lines.append("## 8. Performance by Liquidity\n")
        lines.append("| Liquidity | Samples | Dir Acc | MAE | Rank IC |")
        lines.append("|:---|---:|---:|---:|---:|")
        for name, m in liq.items():
            lines.append(
                f"| **{name}** | {m.get('sample_count', 0):,} | "
                f"{m.get('directional_accuracy_pct', 0):.2f}% | "
                f"{m.get('mae', 0):.6f} | "
                f"{m.get('rank_ic', 0):.4f} |"
            )
        lines.append("")

    # ── Per-Stock Distribution ────────────────────────────────────
    ps = results.get("per_stock_accuracy_distribution", {})
    if ps:
        lines.append("## 9. Per-Stock Accuracy Distribution\n")
        lines.append("| Stat | Value |")
        lines.append("|:---|---:|")
        for k, v in ps.items():
            lines.append(f"| **{k}** | {v} |")
        lines.append("")

    # ── Summary ───────────────────────────────────────────────────
    lines.append("---\n")
    lines.append("## Key Findings\n")
    lines.append("> [!NOTE]")
    lines.append("> This report was auto-generated by the V1 diagnostic pipeline.")
    lines.append("> Review the breakdowns above to identify error concentration areas")
    lines.append("> before designing V2 improvements.\n")

    return "\n".join(lines)
