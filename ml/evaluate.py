"""Chronological splits, PR-AUC, cost-optimal thresholding, and leakage audits."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from shared.features import FORBIDDEN_COLUMNS

DEFAULT_REVIEW_FEE_GRID: list[float] = [5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 100.0]


def chronological_split_indices(
    unix_times: np.ndarray,
    train_frac: float = 0.80,
    val_early_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices strictly by time: 80% train, 10% early stopping, 10% threshold."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_early_frac < 1.0 and train_frac + val_early_frac < 1.0):
        raise ValueError("Invalid split fractions; train_frac + val_early_frac must be < 1.0")

    ts = np.asarray(unix_times, dtype=np.int64)
    order = np.argsort(ts, kind="mergesort")
    n = len(ts)
    train_end = int(n * train_frac)
    early_end = int(n * (train_frac + val_early_frac))
    return order[:train_end], order[train_end:early_end], order[early_end:]


def recall_at_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.90,
) -> dict[str, float]:
    """Return max recall achieved where precision >= `min_precision`."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if y_t.sum() == 0:
        return {"recall": 0.0, "precision": 0.0, "threshold": 1.0}

    precisions, recalls, thresholds = precision_recall_curve(y_t, y_p)
    # `precisions` and `recalls` have length len(thresholds) + 1 (last point is sentinel)
    p_vals = precisions[:-1]
    r_vals = recalls[:-1]
    mask = p_vals >= min_precision
    if not np.any(mask):
        return {"recall": 0.0, "precision": 0.0, "threshold": 1.0}

    best_idx = np.flatnonzero(mask)[np.argmax(r_vals[mask])]
    return {
        "recall": float(r_vals[best_idx]),
        "precision": float(p_vals[best_idx]),
        "threshold": float(thresholds[best_idx]),
    }


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    review_fee: float = 15.0,
) -> dict[str, Any]:
    """Evaluate classification metrics and dollar cost at one locked threshold."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    amt = np.asarray(amounts, dtype=np.float64)
    y_pred = (y_p >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()
    fn_mask = (y_t == 1) & (y_pred == 0)
    missed_fraud_cost = float(amt[fn_mask].sum())
    false_alarm_cost = float(fp * review_fee)
    total_cost = missed_fraud_cost + false_alarm_cost

    pr_auc = float(average_precision_score(y_t, y_p)) if y_t.sum() > 0 else 0.0
    roc_auc = float(roc_auc_score(y_t, y_p)) if 0 < y_t.sum() < len(y_t) else 0.0
    r90 = recall_at_precision(y_t, y_p, min_precision=0.90)

    return {
        "threshold": float(threshold),
        "review_fee": float(review_fee),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "recall_at_90_precision": round(r90["recall"], 6),
        "recall_at_90_precision_threshold": round(r90["threshold"], 6),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_t, y_pred, zero_division=0)), 6),
        "alert_rate": round(float(y_pred.mean()), 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "missed_fraud_cost": round(missed_fraud_cost, 2),
        "false_alarm_cost": round(false_alarm_cost, 2),
        "total_cost": round(total_cost, 2),
    }


def select_threshold_by_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    review_fee: float = 15.0,
    grid_size: int = 200,
    fee_grid: list[float] | None = None,
) -> dict[str, Any]:
    """Pick the threshold minimizing `sum(FN amounts) + FP * review_fee`.

    Also computes optimal thresholds across `fee_grid` and a compact curve for
    the dashboard's interactive cost slider.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    amt = np.asarray(amounts, dtype=np.float64)

    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, grid_size),
                np.quantile(y_p, np.linspace(0.90, 0.9999, 100)),
            ]
        )
    )

    def _best_for_fee(fee: float) -> tuple[float, float, list[dict[str, float]]]:
        best_thr = 0.5
        best_cost = float("inf")
        curve: list[dict[str, float]] = []
        sample_step = max(1, len(candidates) // 50)
        for idx, thr in enumerate(candidates):
            pred = y_p >= thr
            fn_cost = float(amt[(y_t == 1) & (~pred)].sum())
            fp_cnt = int(np.sum((y_t == 0) & pred))
            fp_cost = fp_cnt * fee
            tot = fn_cost + fp_cost
            if tot < best_cost:
                best_cost = tot
                best_thr = float(thr)
            if idx % sample_step == 0 or idx == len(candidates) - 1:
                curve.append(
                    {
                        "threshold": round(float(thr), 5),
                        "missed_fraud_cost": round(fn_cost, 2),
                        "false_alarm_cost": round(fp_cost, 2),
                        "total_cost": round(tot, 2),
                        "fp": fp_cnt,
                        "fn": int(np.sum((y_t == 1) & (~pred))),
                        "tp": int(np.sum((y_t == 1) & pred)),
                    }
                )
        return best_thr, best_cost, curve

    best_threshold, best_cost, primary_curve = _best_for_fee(review_fee)
    fees = fee_grid if fee_grid is not None else DEFAULT_REVIEW_FEE_GRID
    by_fee: dict[str, dict[str, float]] = {}
    for fee in fees:
        thr_f, cost_f, _ = _best_for_fee(fee)
        by_fee[str(fee)] = {
            "threshold": round(thr_f, 6),
            "total_cost": round(cost_f, 2),
        }

    return {
        "best_threshold": round(best_threshold, 6),
        "review_fee": float(review_fee),
        "best_total_cost": round(best_cost, 2),
        "cost_curve": primary_curve,
        "optimal_by_review_fee": by_fee,
    }


def compact_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_points: int = 200,
) -> list[dict[str, float]]:
    """Sample precision-recall curve evenly by RECALL for accurate dashboard charting."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if y_t.sum() == 0:
        return []
    prec, rec, _ = precision_recall_curve(y_t, y_p)
    # Reverse from decreasing recall to strictly non-decreasing recall (0.0 -> 1.0)
    rec_inc = rec[::-1]
    prec_inc = prec[::-1]
    target_recalls = np.linspace(0.0, 1.0, max(2, int(max_points)))
    indices = np.clip(np.searchsorted(rec_inc, target_recalls, side="left"), 0, len(rec_inc) - 1)
    pts: list[dict[str, float]] = []
    for idx in indices:
        r_val = round(float(rec_inc[idx]), 5)
        p_val = round(float(prec_inc[idx]), 5)
        if not pts or (pts[-1]["recall"] != r_val or pts[-1]["precision"] != p_val):
            pts.append({"recall": r_val, "precision": p_val})
    if pts[0]["recall"] > 0.0:
        pts.insert(0, {"recall": 0.0, "precision": 1.0})
    last_r = round(float(rec_inc[-1]), 5)
    last_p = round(float(prec_inc[-1]), 5)
    if pts[-1]["recall"] != last_r or pts[-1]["precision"] != last_p:
        pts.append({"recall": last_r, "precision": last_p})
    return pts


def audit_for_leakage(
    feature_names: list[str],
    train_ts: np.ndarray,
    val_early_ts: np.ndarray,
    val_thresh_ts: np.ndarray,
    test_ts: np.ndarray,
    val_pr_auc: float,
) -> dict[str, Any]:
    """Verify zero forbidden inputs, monotonic chronological splits, and flag near-perfect scores."""
    leaked_cols = sorted(set(feature_names) & FORBIDDEN_COLUMNS)
    if leaked_cols:
        raise ValueError(f"Leakage audit failed — forbidden features present: {leaked_cols}")

    boundaries_ok = (
        int(np.max(train_ts)) <= int(np.min(val_early_ts))
        and int(np.max(val_early_ts)) <= int(np.min(val_thresh_ts))
        and int(np.max(val_thresh_ts)) <= int(np.min(test_ts))
    )
    if not boundaries_ok:
        raise ValueError("Leakage audit failed — chronological split boundaries overlap.")

    suspicious = bool(val_pr_auc >= 0.98)
    notes = (
        "WARNING: PR-AUC >= 0.98 is suspiciously high — inspect feature distributions, "
        "timestamps, and duplicate rows before trusting this model."
        if suspicious
        else "Passed: no forbidden columns, monotonic split timestamps, PR-AUC within realistic range."
    )
    return {
        "forbidden_columns_present": leaked_cols,
        "monotonic_split_boundaries": boundaries_ok,
        "val_pr_auc": round(float(val_pr_auc), 6),
        "suspicious_near_perfect": suspicious,
        "notes": notes,
    }
