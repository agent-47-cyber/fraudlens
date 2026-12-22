"""Rescore fraudTest.csv locally with the saved models to rebuild recall-spaced PR curves.

Verifies that PR-AUC, ROC-AUC, Recall@90%P, locked thresholds, confusion matrices,
and dollar costs match artifacts/metrics.json EXACTLY before updating ONLY
`test_pr_curves` inside artifacts/metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ml.evaluate import compact_pr_curve, evaluate_at_threshold
from ml.train_pipeline import FEATURE_INPUT_COLUMNS, locate_dataset_csvs
from shared.features import build_feature_matrix_for_xgb, compute_batch_features

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
KAGGLE_CACHE_ROOT = Path.home() / ".cache" / "kagglehub" / "datasets" / "kartik2112" / "fraud-detection"


def main() -> None:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    features_path = ARTIFACTS_DIR / "features.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    features_meta = json.loads(features_path.read_text(encoding="utf-8"))
    fitted_cats = list(features_meta["categories"])
    review_fee = float(metrics["review_fee"])

    train_csv, test_csv = locate_dataset_csvs(KAGGLE_CACHE_ROOT)
    print(f"Loading cached Sparkov CSVs:\n  train: {train_csv}\n  test:  {test_csv}", flush=True)

    cols = FEATURE_INPUT_COLUMNS + ["is_fraud"]
    df_train = pd.read_csv(train_csv, usecols=cols)
    df_test = pd.read_csv(test_csv, usecols=cols)
    print(f"Rows: train={len(df_train):,}, test={len(df_test):,}", flush=True)

    combined = pd.concat(
        [df_train[FEATURE_INPUT_COLUMNS], df_test[FEATURE_INPUT_COLUMNS]],
        ignore_index=True,
    )
    X_all, _ = compute_batch_features(combined, categories=fitted_cats)
    X_test = X_all.iloc[len(df_train) :].reset_index(drop=True)
    y_test = df_test["is_fraud"].to_numpy(dtype=np.int64)
    amt_test = df_test["amt"].to_numpy(dtype=np.float64)

    # 1. Logistic Regression
    logreg = joblib.load(ARTIFACTS_DIR / "logreg.joblib")
    prob_lr = logreg.predict_proba(X_test)[:, 1]

    # 2. XGBoost & XGBoost + SMOTENC
    X_te_xgb = build_feature_matrix_for_xgb(X_test, fitted_cats)
    dtest = xgb.DMatrix(X_te_xgb, enable_categorical=True)

    bst_xgb = xgb.Booster()
    bst_xgb.load_model(str(ARTIFACTS_DIR / "xgboost.json"))
    prob_xgb = bst_xgb.predict(dtest)

    bst_smote = xgb.Booster()
    bst_smote.load_model(str(ARTIFACTS_DIR / "xgboost_smotenc.json"))
    prob_smote = bst_smote.predict(dtest)

    probs = {
        "logistic_regression": prob_lr,
        "xgboost": prob_xgb,
        "xgboost_smotenc": prob_smote,
    }

    new_curves: dict[str, list[dict[str, float]]] = {}
    for model_name, y_prob in probs.items():
        expected = metrics["test"][model_name]
        thr = float(expected["threshold"])
        actual = evaluate_at_threshold(y_test, y_prob, amt_test, thr, review_fee=review_fee)

        # Strict invariance checks
        for fkey in ("pr_auc", "roc_auc", "recall_at_90_precision", "precision", "recall", "f1", "alert_rate"):
            diff = abs(float(actual[fkey]) - float(expected[fkey]))
            if diff > 1e-5:
                raise RuntimeError(
                    f"METRIC MISMATCH for {model_name}.{fkey}: expected={expected[fkey]}, got={actual[fkey]} (diff={diff})"
                )
        for ckey in ("tn", "fp", "fn", "tp"):
            if int(actual["confusion_matrix"][ckey]) != int(expected["confusion_matrix"][ckey]):
                raise RuntimeError(
                    f"CONFUSION MATRIX MISMATCH for {model_name}.{ckey}: "
                    f"expected={expected['confusion_matrix'][ckey]}, got={actual['confusion_matrix'][ckey]}"
                )
        for dkey in ("missed_fraud_cost", "false_alarm_cost", "total_cost"):
            if abs(float(actual[dkey]) - float(expected[dkey])) > 0.01:
                raise RuntimeError(
                    f"COST MISMATCH for {model_name}.{dkey}: expected={expected[dkey]}, got={actual[dkey]}"
                )

        curve = compact_pr_curve(y_test, y_prob, max_points=200)
        rec = np.array([p["recall"] for p in curve], dtype=np.float64)
        prec = np.array([p["precision"] for p in curve], dtype=np.float64)
        area = float(np.trapezoid(prec, rec))
        area_diff = abs(area - float(expected["pr_auc"]))
        print(
            f"  {model_name}: INVARIANT OK | points={len(curve)} | recall=[{rec.min():.4f}, {rec.max():.4f}] "
            f"| area={area:.5f} vs pr_auc={expected['pr_auc']:.6f} (diff={area_diff:.5f})",
            flush=True,
        )
        if area_diff > 0.02:
            raise RuntimeError(
                f"PR curve area differs from pr_auc by {area_diff:.5f} (> 0.02) for {model_name}"
            )
        new_curves[model_name] = curve

    metrics["test_pr_curves"] = new_curves
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nUpdated ONLY test_pr_curves in {metrics_path}. All other metrics untouched!", flush=True)


if __name__ == "__main__":
    main()
