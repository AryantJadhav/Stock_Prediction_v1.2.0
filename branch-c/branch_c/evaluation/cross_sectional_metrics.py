"""Cross-sectional evaluation for Branch C — the corrected metric path.

This module exists ALONGSIDE ``metrics.py``; that evaluator is deliberately left
untouched so V1's original numbers remain reproducible.

WHY A SEPARATE PATH. The original computes one Spearman correlation over the
whole pooled test set. That statistic mixes two different questions: does the
model rank stocks correctly WITHIN a date, and does it track the market's level
ACROSS dates. In a trending market a model that only follows the market level
scores well while having no stock-selection ability at all, and a genuine ranker
can score near zero. Only a date-wise cross-sectional IC answers the ranking
question, and only that is comparable to Branch B's reported IC.

NO SILENT ZEROS. Every result carries an explicit ``status``. A metric that could
not be computed reports ``NOT_COMPUTED`` with a reason; it never reports 0.0,
because 0.0 is a legitimate measurement meaning "no skill" and must not be
confused with "never ran".
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

COMPUTED = "COMPUTED"
NOT_COMPUTED = "NOT_COMPUTED"

# A cross-section thinner than this cannot support a meaningful rank correlation.
DEFAULT_MIN_STOCKS_PER_DATE = 20


def _not_computed(reason: str, **extra: Any) -> Dict[str, Any]:
    return {"status": NOT_COMPUTED, "reason": reason, **extra}


def _align(predictions: Sequence[float], actuals: Sequence[float],
           timestamps: Optional[Sequence[Any]],
           company_ids: Optional[Sequence[Any]]) -> Dict[str, Any]:
    """Build the tidy frame the date-wise metrics need, or explain why we cannot.

    Alignment failures are the single most common way a cross-sectional metric
    silently becomes meaningless, so they are reported rather than absorbed.
    """
    n = len(predictions)
    if n == 0:
        return _not_computed("no predictions supplied")
    if len(actuals) != n:
        return _not_computed(
            f"prediction/actual length mismatch: {n} predictions vs {len(actuals)} actuals")
    if timestamps is None:
        return _not_computed("timestamps were not supplied; date-wise metrics require them")
    if len(timestamps) != n:
        return _not_computed(
            f"timestamp/prediction alignment mismatch: {len(timestamps)} timestamps "
            f"vs {n} predictions")

    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(pd.Series(list(timestamps)), errors="coerce"),
        "pred": np.asarray(predictions, dtype="float64"),
        "actual": np.asarray(actuals, dtype="float64"),
    })
    if company_ids is not None:
        if len(company_ids) != n:
            return _not_computed(
                f"company_id/prediction alignment mismatch: {len(company_ids)} vs {n}")
        frame["company_id"] = [str(c) for c in company_ids]

    before = len(frame)
    frame = frame[np.isfinite(frame["pred"]) & np.isfinite(frame["actual"])]
    frame = frame[frame["timestamp"].notna()]
    if company_ids is not None:
        # One stock may legitimately appear once per date; duplicates would
        # double-weight it inside the cross-section.
        frame = frame.drop_duplicates(subset=["timestamp", "company_id"], keep="first")
    if frame.empty:
        return _not_computed("no finite, dated prediction/actual pairs remain after cleaning")

    frame["date"] = frame["timestamp"].dt.date
    return {"status": COMPUTED, "frame": frame, "dropped_rows": int(before - len(frame))}


def cross_sectional_ic(predictions: Sequence[float], actuals: Sequence[float],
                       timestamps: Optional[Sequence[Any]] = None,
                       company_ids: Optional[Sequence[Any]] = None,
                       min_stocks_per_date: int = DEFAULT_MIN_STOCKS_PER_DATE) -> Dict[str, Any]:
    """Date-wise Spearman IC, then summary statistics over the date-level series.

    IC_IR is mean(IC)/std(IC) and the t-statistic is mean/(std/sqrt(n_dates)) —
    both computed over DATES, never over pooled observations, so each date
    contributes one independent observation.
    """
    aligned = _align(predictions, actuals, timestamps, company_ids)
    if aligned["status"] != COMPUTED:
        return aligned

    frame = aligned["frame"]
    per_date: List[Dict[str, Any]] = []
    skipped_thin = 0
    skipped_degenerate = 0
    for day, group in frame.groupby("date"):
        if len(group) < min_stocks_per_date:
            skipped_thin += 1
            continue
        if group["pred"].std() <= 1e-12 or group["actual"].std() <= 1e-12:
            skipped_degenerate += 1
            continue
        ic, _ = stats.spearmanr(group["pred"], group["actual"])
        if np.isnan(ic):
            skipped_degenerate += 1
            continue
        per_date.append({"date": str(day), "ic": float(ic), "n_stocks": int(len(group))})

    if len(per_date) < 3:
        return _not_computed(
            f"only {len(per_date)} usable dates (need >= 3); "
            f"{skipped_thin} dates had fewer than {min_stocks_per_date} stocks, "
            f"{skipped_degenerate} were degenerate",
            usable_dates=len(per_date))

    series = np.array([d["ic"] for d in per_date], dtype="float64")
    mean_ic, std_ic = float(series.mean()), float(series.std(ddof=1))
    n = len(series)
    ic_ir = float(mean_ic / std_ic) if std_ic > 1e-12 else None
    t_stat = float(mean_ic / (std_ic / np.sqrt(n))) if std_ic > 1e-12 else None
    return {
        "status": COMPUTED,
        "mean_ic": mean_ic,
        "median_ic": float(np.median(series)),
        "ic_std": std_ic,
        "ic_ir": ic_ir,
        "ic_t_stat": t_stat,
        "ic_p_value": float(stats.ttest_1samp(series, 0.0).pvalue) if std_ic > 1e-12 else None,
        "pct_positive_ic_dates": float((series > 0).mean() * 100.0),
        "n_dates": n,
        "mean_stocks_per_date": float(np.mean([d["n_stocks"] for d in per_date])),
        "dates_skipped_thin": skipped_thin,
        "dates_skipped_degenerate": skipped_degenerate,
        "rows_dropped_in_alignment": aligned["dropped_rows"],
        "min_stocks_per_date": min_stocks_per_date,
        "per_date": per_date,
    }


def cross_sectional_long_short(predictions: Sequence[float], actuals: Sequence[float],
                               timestamps: Optional[Sequence[Any]] = None,
                               company_ids: Optional[Sequence[Any]] = None,
                               quantile: int = 5,
                               min_stocks_per_date: int = DEFAULT_MIN_STOCKS_PER_DATE
                               ) -> Dict[str, Any]:
    """Per-date top-vs-bottom quantile spread.

    Ranks are formed INDEPENDENTLY WITHIN EACH DATE. Global percentiles across
    the whole test set would let a few strong dates populate the "top" bucket,
    which measures nothing tradeable.

    quantile=5 gives quintiles, quantile=10 gives deciles.
    """
    aligned = _align(predictions, actuals, timestamps, company_ids)
    if aligned["status"] != COMPUTED:
        return aligned

    frame = aligned["frame"]
    rows: List[Dict[str, Any]] = []
    needed = max(min_stocks_per_date, quantile * 2)
    for day, group in frame.groupby("date"):
        if len(group) < needed:
            continue
        k = max(len(group) // quantile, 1)
        ordered = group.sort_values("pred", kind="mergesort")
        bottom = float(ordered["actual"].iloc[:k].mean())
        top = float(ordered["actual"].iloc[-k:].mean())
        rows.append({"date": str(day), "top": top, "bottom": bottom,
                     "spread": top - bottom, "n_stocks": int(len(group)), "bucket_size": k})

    if len(rows) < 3:
        return _not_computed(
            f"only {len(rows)} dates had >= {needed} stocks for {quantile}-quantile buckets",
            usable_dates=len(rows))

    spreads = np.array([r["spread"] for r in rows], dtype="float64")
    tops = np.array([r["top"] for r in rows], dtype="float64")
    bottoms = np.array([r["bottom"] for r in rows], dtype="float64")
    std = float(spreads.std(ddof=1))
    return {
        "status": COMPUTED,
        "quantile": quantile,
        "mean_top_return": float(tops.mean()),
        "mean_bottom_return": float(bottoms.mean()),
        "mean_long_short_spread": float(spreads.mean()),
        "median_long_short_spread": float(np.median(spreads)),
        "long_short_std": std,
        "long_short_t_stat": float(spreads.mean() / (std / np.sqrt(len(spreads))))
                             if std > 1e-12 else None,
        "pct_positive_spread_dates": float((spreads > 0).mean() * 100.0),
        "n_dates": len(rows),
        "per_date": rows,
    }


def directional_classification_metrics(true_classes: Sequence[int],
                                       predicted_classes: Sequence[int],
                                       class_names: Sequence[str] = ("DOWN", "NO_TRADE", "UP")
                                       ) -> Dict[str, Any]:
    """Full 3-class report for the direction head, which the original never evaluated.

    Balanced accuracy is reported alongside raw accuracy specifically because a
    dominant NO_TRADE class can carry raw accuracy on its own.
    """
    if len(true_classes) == 0:
        return _not_computed("no directional targets supplied")
    if len(true_classes) != len(predicted_classes):
        return _not_computed(
            f"direction target/prediction mismatch: {len(true_classes)} vs {len(predicted_classes)}")

    truth = np.asarray(true_classes, dtype=int)
    predicted = np.asarray(predicted_classes, dtype=int)
    n_classes = len(class_names)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(truth, predicted):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            confusion[t, p] += 1

    per_class: Dict[str, Any] = {}
    recalls = []
    for i, name in enumerate(class_names):
        tp = int(confusion[i, i])
        predicted_i = int(confusion[:, i].sum())
        actual_i = int(confusion[i, :].sum())
        precision = tp / predicted_i if predicted_i else None
        recall = tp / actual_i if actual_i else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall and (precision + recall) > 0 else None)
        if recall is not None:
            recalls.append(recall)
        per_class[name] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": actual_i, "predicted_count": predicted_i,
            "actual_share_pct": float(actual_i / len(truth) * 100.0),
            "predicted_share_pct": float(predicted_i / len(truth) * 100.0),
        }

    total = int(confusion.sum())
    return {
        "status": COMPUTED,
        "accuracy_pct": float(np.trace(confusion) / total * 100.0) if total else None,
        "balanced_accuracy_pct": float(np.mean(recalls) * 100.0) if recalls else None,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_labels": list(class_names),
        "majority_class_share_pct": float(max(confusion.sum(axis=1)) / total * 100.0)
                                    if total else None,
        "sample_count": total,
    }


def return_metrics(predictions: Sequence[float], actuals: Sequence[float]) -> Dict[str, Any]:
    """Magnitude metrics, plus a breakdown by realised move size."""
    if len(predictions) == 0 or len(predictions) != len(actuals):
        return _not_computed(
            f"length mismatch or empty: {len(predictions)} predictions, {len(actuals)} actuals")

    pred = np.asarray(predictions, dtype="float64")
    act = np.asarray(actuals, dtype="float64")
    finite = np.isfinite(pred) & np.isfinite(act)
    pred, act = pred[finite], act[finite]
    if len(pred) < 3:
        return _not_computed("fewer than 3 finite pairs")

    def _corr(fn):
        if pred.std() <= 1e-12 or act.std() <= 1e-12:
            return None
        value = fn(pred, act)[0]
        return None if np.isnan(value) else float(value)

    buckets: Dict[str, Any] = {}
    edges = [(0.0, 0.005, "<0.5%"), (0.005, 0.01, "0.5-1%"), (0.01, 0.02, "1-2%"),
             (0.02, 0.05, "2-5%"), (0.05, np.inf, ">5%")]
    magnitude = np.abs(act)
    for lo, hi, label in edges:
        mask = (magnitude >= lo) & (magnitude < hi)
        if mask.sum() < 3:
            buckets[label] = _not_computed(f"only {int(mask.sum())} samples in bucket")
            continue
        buckets[label] = {
            "status": COMPUTED, "n": int(mask.sum()),
            "mae": float(np.mean(np.abs(pred[mask] - act[mask]))),
            "rmse": float(np.sqrt(np.mean((pred[mask] - act[mask]) ** 2))),
            "directional_accuracy_pct": float(np.mean(np.sign(pred[mask]) == np.sign(act[mask])) * 100.0),
            "mean_actual": float(act[mask].mean()),
            "mean_pred": float(pred[mask].mean()),
        }

    return {
        "status": COMPUTED,
        "mae": float(np.mean(np.abs(pred - act))),
        "rmse": float(np.sqrt(np.mean((pred - act) ** 2))),
        "pearson_r": _corr(stats.pearsonr),
        "spearman_r": _corr(stats.spearmanr),
        "mean_prediction": float(pred.mean()), "mean_actual": float(act.mean()),
        "std_prediction": float(pred.std(ddof=1)), "std_actual": float(act.std(ddof=1)),
        "prediction_actual_std_ratio": float(pred.std(ddof=1) / act.std(ddof=1))
                                       if act.std(ddof=1) > 1e-12 else None,
        "sample_count": int(len(pred)),
        "by_realised_magnitude": buckets,
    }


def evaluate_cross_sectional(predictions: Sequence[float], actuals: Sequence[float],
                             timestamps: Optional[Sequence[Any]] = None,
                             company_ids: Optional[Sequence[Any]] = None,
                             direction_targets: Optional[Sequence[int]] = None,
                             direction_predictions: Optional[Sequence[int]] = None,
                             min_stocks_per_date: int = DEFAULT_MIN_STOCKS_PER_DATE
                             ) -> Dict[str, Any]:
    """Run the corrected suite. Sections that cannot run say so explicitly."""
    report: Dict[str, Any] = {
        "methodology": "date-wise cross-sectional; ranks and quantiles formed within "
                       "each date independently; IC summary statistics computed over "
                       "the date-level IC series",
        "min_stocks_per_date": min_stocks_per_date,
        "returns": return_metrics(predictions, actuals),
        "cross_sectional_ic": cross_sectional_ic(
            predictions, actuals, timestamps, company_ids, min_stocks_per_date),
        "long_short_quintile": cross_sectional_long_short(
            predictions, actuals, timestamps, company_ids, 5, min_stocks_per_date),
        "long_short_decile": cross_sectional_long_short(
            predictions, actuals, timestamps, company_ids, 10, min_stocks_per_date),
    }
    if direction_targets is None or direction_predictions is None:
        report["direction"] = _not_computed(
            "direction targets and/or predicted classes were not supplied; the original "
            "evaluator never collected direction_logits, so this requires re-running "
            "inference with the classifier output retained")
    else:
        report["direction"] = directional_classification_metrics(
            direction_targets, direction_predictions)
    return report
