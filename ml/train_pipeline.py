"""Reusable FraudLens Phase 1 training pipeline (imported by Colab & tests).

Design principles:
- Zero copied feature code: always imports `shared.features`.
- Never hardcodes Kaggle paths: `locate_dataset_csvs` resolves whatever path
  `kagglehub.dataset_download(...)` returns.
- Strict chronological split on `fraudTrain`: 80% train / 10% early stopping /
  10% threshold selection. `fraudTest` is evaluated exactly once at the end.
- Same-second transactions never see each other; per-card history continues
  across splits without ever looking forward.
- `SMOTENC` runs strictly on training rows only.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.evaluate import (
    audit_for_leakage,
    chronological_split_indices,
    compact_pr_curve,
    evaluate_at_threshold,
    select_threshold_by_cost,
)
from shared.features import (
    DEFAULT_AMT_VS_PAST_AVG,
    DEFAULT_SECS_SINCE_LAST_TX,
    MODEL_FEATURE_NAMES,
    NUMERIC_FEATURES,
    SIMULATED_DATA_NOTICE,
    build_feature_matrix_for_xgb,
    compute_batch_features,
    parse_unix_time,
)

FEATURE_INPUT_COLUMNS = [
    "cc_num",
    "trans_date_trans_time",
    "unix_time",
    "dob",
    "amt",
    "category",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
]


def locate_dataset_csvs(dataset_dir: str | os.PathLike[str]) -> tuple[str, str]:
    """Find `fraudTrain.csv` and `fraudTest.csv` inside the path returned by kagglehub."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"kagglehub path does not exist: {root}")

    train_matches = sorted(root.rglob("fraudTrain.csv"))
    test_matches = sorted(root.rglob("fraudTest.csv"))
    if not train_matches or not test_matches:
        found = [p.name for p in root.rglob("*") if p.is_file()]
        raise FileNotFoundError(
            f"Could not find fraudTrain.csv and fraudTest.csv under {root}. Found: {found}"
        )
    return str(train_matches[0]), str(test_matches[0])


def hash_card_id(cc_val: Any) -> str:
    """Pseudonymize card numbers for history lookup & replay (never fed to models)."""
    return hashlib.sha256(str(cc_val).encode("utf-8")).hexdigest()[:16]


def run_training_pipeline(
    raw_train: pd.DataFrame,
    raw_test: pd.DataFrame,
    *,
    device: str = "cuda",
    review_fee: float = 15.0,
    sample_train_rows: int | None = None,
    sample_test_rows: int | None = None,
    features_dir: str | os.PathLike[str] | None = None,
    artifacts_dir: str | os.PathLike[str] | None = None,
    pinned_versions: dict[str, str] | None = None,
    num_boost_round: int = 1500,
    early_stopping_rounds: int = 50,
    smote_target_ratio: float = 0.10,
    random_state: int = 42,
    verbose_eval: int | bool = 100,
) -> dict[str, Any]:
    """Run the full chronological feature -> train -> cost-threshold -> test -> export pipeline."""
    t_total = time.time()

    df_train = raw_train.sort_values("unix_time", kind="mergesort").reset_index(drop=True)
    df_test = raw_test.sort_values("unix_time", kind="mergesort").reset_index(drop=True)

    is_sample = sample_train_rows is not None
    if sample_train_rows is not None:
        df_train = df_train.iloc[:sample_train_rows].reset_index(drop=True)
        n_test_cap = (
            sample_test_rows
            if sample_test_rows is not None
            else min(len(df_test), max(sample_train_rows // 2, 1))
        )
        df_test = df_test.iloc[:n_test_cap].reset_index(drop=True)
        print(f"=== SAMPLE RUN: train={len(df_train):,}, test={len(df_test):,} ===")
    else:
        print(f"=== FULL RUN: train={len(df_train):,}, test={len(df_test):,} ===")

    train_ts = parse_unix_time(df_train)
    test_ts = parse_unix_time(df_test)
    tr_idx, ve_idx, vt_idx = chronological_split_indices(train_ts, train_frac=0.80, val_early_frac=0.10)

    if not (
        int(train_ts[tr_idx].max()) <= int(train_ts[ve_idx].min())
        and int(train_ts[ve_idx].max()) <= int(train_ts[vt_idx].min())
        and int(train_ts[vt_idx].max()) <= int(test_ts.min())
    ):
        raise ValueError("Chronological split boundary violation detected!")

    # Fit category vocabulary strictly on the 80% training split
    train_categories = sorted(df_train.iloc[tr_idx]["category"].astype(str).unique().tolist())

    # Combine train + test inputs chronologically (NO labels) so rolling history continues cleanly
    n_train_all = len(df_train)
    combined = pd.concat(
        [df_train[FEATURE_INPUT_COLUMNS], df_test[FEATURE_INPUT_COLUMNS]],
        ignore_index=True,
    )
    t0 = time.time()
    all_features, fitted_cats = compute_batch_features(combined, categories=train_categories)
    print(f"Features computed for {len(combined):,} rows in {time.time() - t0:.1f}s")

    X_train_all = all_features.iloc[:n_train_all].reset_index(drop=True)
    X_test = all_features.iloc[n_train_all:].reset_index(drop=True)

    X_train = X_train_all.iloc[tr_idx].reset_index(drop=True)
    X_val_early = X_train_all.iloc[ve_idx].reset_index(drop=True)
    X_val_thresh = X_train_all.iloc[vt_idx].reset_index(drop=True)

    y_train = df_train.iloc[tr_idx]["is_fraud"].to_numpy(dtype=np.int64)
    y_val_early = df_train.iloc[ve_idx]["is_fraud"].to_numpy(dtype=np.int64)
    y_val_thresh = df_train.iloc[vt_idx]["is_fraud"].to_numpy(dtype=np.int64)
    y_test = df_test["is_fraud"].to_numpy(dtype=np.int64)

    amt_val_thresh = df_train.iloc[vt_idx]["amt"].to_numpy(dtype=np.float64)
    amt_test = df_test["amt"].to_numpy(dtype=np.float64)

    splits_meta = {
        "is_sample_run": is_sample,
        "train_rows": int(len(X_train)),
        "train_fraud_rate": round(float(y_train.mean()), 6),
        "val_early_rows": int(len(X_val_early)),
        "val_early_fraud_rate": round(float(y_val_early.mean()), 6),
        "val_thresh_rows": int(len(X_val_thresh)),
        "val_thresh_fraud_rate": round(float(y_val_thresh.mean()), 6),
        "test_rows": int(len(X_test)),
        "test_fraud_rate": round(float(y_test.mean()), 6),
    }
    print("Splits:", splits_meta)

    if features_dir is not None:
        fdir = Path(features_dir)
        fdir.mkdir(parents=True, exist_ok=True)
        X_train.assign(is_fraud=y_train).to_parquet(fdir / "train.parquet", index=False)
        X_val_early.assign(is_fraud=y_val_early).to_parquet(fdir / "val_early.parquet", index=False)
        X_val_thresh.assign(is_fraud=y_val_thresh).to_parquet(fdir / "val_thresh.parquet", index=False)
        X_test.assign(is_fraud=y_test).to_parquet(fdir / "test.parquet", index=False)
        print(f"Saved feature parquets to {fdir}")

    # 1. Logistic Regression baseline
    t0 = time.time()
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["category"]),
        ]
    )
    logreg = Pipeline(
        [
            ("prep", preprocess),
            (
                "clf",
                LogisticRegression(
                    max_iter=500, class_weight="balanced", random_state=random_state
                ),
            ),
        ]
    )
    logreg.fit(X_train, y_train)
    print(f"LogReg trained in {time.time() - t0:.1f}s")

    # 2. XGBoost (native categorical, GPU hist on Colab / CPU in local tests)
    t0 = time.time()
    X_tr_xgb = build_feature_matrix_for_xgb(X_train, fitted_cats)
    X_ve_xgb = build_feature_matrix_for_xgb(X_val_early, fitted_cats)
    X_vt_xgb = build_feature_matrix_for_xgb(X_val_thresh, fitted_cats)
    X_te_xgb = build_feature_matrix_for_xgb(X_test, fitted_cats)

    dtrain = xgb.DMatrix(X_tr_xgb, label=y_train, enable_categorical=True)
    dval_early = xgb.DMatrix(X_ve_xgb, label=y_val_early, enable_categorical=True)
    dval_thresh = xgb.DMatrix(X_vt_xgb, label=y_val_thresh, enable_categorical=True)
    dtest = xgb.DMatrix(X_te_xgb, label=y_test, enable_categorical=True)

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    pos_weight = float(neg_count / max(pos_count, 1))

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": device,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10 if len(X_train) >= 5000 else 1,
        "reg_lambda": 2.0,
        "scale_pos_weight": pos_weight,
        "seed": random_state,
    }
    booster_xgb = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dval_early, "val_early")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=verbose_eval,
    )
    print(f"XGBoost trained in {time.time() - t0:.1f}s (best_iteration={booster_xgb.best_iteration})")

    # 3. XGBoost + SMOTENC (fitted strictly on TRAIN rows only)
    t0 = time.time()
    cat_idx = MODEL_FEATURE_NAMES.index("category")
    X_tr_smote_in = X_train.copy()
    X_tr_smote_in["category"] = X_tr_smote_in["category"].astype(str)

    current_ratio = pos_count / max(neg_count, 1)
    effective_strategy: float | str = (
        smote_target_ratio if current_ratio < smote_target_ratio else "auto"
    )
    k_neighbors = min(5, max(pos_count - 1, 1))
    smote = SMOTENC(
        categorical_features=[cat_idx],
        sampling_strategy=effective_strategy,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    X_smote, y_smote = smote.fit_resample(X_tr_smote_in, y_train)
    X_smote_xgb = build_feature_matrix_for_xgb(
        pd.DataFrame(X_smote, columns=MODEL_FEATURE_NAMES), fitted_cats
    )
    print(
        f"SMOTENC resampled train: {len(X_train):,} -> {len(X_smote_xgb):,} "
        f"(fraud={y_smote.mean():.2%}) in {time.time() - t0:.1f}s"
    )

    dtrain_smote = xgb.DMatrix(X_smote_xgb, label=y_smote, enable_categorical=True)
    xgb_smote_params = {**xgb_params, "scale_pos_weight": 1.0}
    booster_smote = xgb.train(
        xgb_smote_params,
        dtrain_smote,
        num_boost_round=num_boost_round,
        evals=[(dval_early, "val_early")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=verbose_eval,
    )
    print(f"XGBoost+SMOTENC trained (best_iteration={booster_smote.best_iteration})")

    # Validation cost-based threshold selection (one threshold per model)
    val_probs = {
        "logistic_regression": logreg.predict_proba(X_val_thresh)[:, 1],
        "xgboost": booster_xgb.predict(dval_thresh),
        "xgboost_smotenc": booster_smote.predict(dval_thresh),
    }

    val_results: dict[str, Any] = {}
    threshold_info: dict[str, Any] = {}
    for name, probs in val_probs.items():
        sel = select_threshold_by_cost(y_val_thresh, probs, amt_val_thresh, review_fee=review_fee)
        metrics = evaluate_at_threshold(
            y_val_thresh, probs, amt_val_thresh, sel["best_threshold"], review_fee=review_fee
        )
        val_results[name] = metrics
        threshold_info[name] = sel
        print(
            f"[VAL] {name:20s} | PR-AUC={metrics['pr_auc']:.4f} | "
            f"R@90P={metrics['recall_at_90_precision']:.4f} | thr={sel['best_threshold']:.4f} | "
            f"cost=${metrics['total_cost']:,.2f} | CM={metrics['confusion_matrix']}"
        )

    champion_name = max(["xgboost", "xgboost_smotenc"], key=lambda n: val_results[n]["pr_auc"])
    champion_booster = booster_xgb if champion_name == "xgboost" else booster_smote
    print(f"Champion model selected from validation: {champion_name}")

    leakage_audit = audit_for_leakage(
        feature_names=MODEL_FEATURE_NAMES,
        train_ts=train_ts[tr_idx],
        val_early_ts=train_ts[ve_idx],
        val_thresh_ts=train_ts[vt_idx],
        test_ts=test_ts,
        val_pr_auc=val_results[champion_name]["pr_auc"],
    )
    print("Leakage audit:", leakage_audit)

    # Final ONE-TIME evaluation on held-out fraudTest with locked validation thresholds
    test_probs = {
        "logistic_regression": logreg.predict_proba(X_test)[:, 1],
        "xgboost": booster_xgb.predict(dtest),
        "xgboost_smotenc": booster_smote.predict(dtest),
    }
    test_results: dict[str, Any] = {}
    pr_curves: dict[str, Any] = {}
    for name, probs in test_probs.items():
        locked_thr = threshold_info[name]["best_threshold"]
        metrics = evaluate_at_threshold(y_test, probs, amt_test, locked_thr, review_fee=review_fee)
        test_results[name] = metrics
        pr_curves[name] = compact_pr_curve(y_test, probs, max_points=80)
        print(
            f"[TEST] {name:20s} | PR-AUC={metrics['pr_auc']:.4f} | "
            f"R@90P={metrics['recall_at_90_precision']:.4f} | thr={locked_thr:.4f} | "
            f"cost=${metrics['total_cost']:,.2f} | CM={metrics['confusion_matrix']}"
        )

    # Global SHAP importance via native XGBoost pred_contribs on held-out test sample
    rng = np.random.default_rng(random_state)
    sample_n = min(10000, len(X_te_xgb))
    shap_idx = rng.choice(len(X_te_xgb), size=sample_n, replace=False)
    dshap = xgb.DMatrix(X_te_xgb.iloc[shap_idx], enable_categorical=True)
    contribs = champion_booster.predict(dshap, pred_contribs=True)[:, :-1]
    global_shap = dict(
        sorted(
            (
                (feat, round(float(np.mean(np.abs(contribs[:, i]))), 6))
                for i, feat in enumerate(MODEL_FEATURE_NAMES)
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    metrics_meta = {
        "simulated_data_notice": SIMULATED_DATA_NOTICE,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "kartik2112/fraud-detection (Sparkov simulated)",
        "champion_model": champion_name,
        "review_fee": float(review_fee),
        "runtime_seconds": round(time.time() - t_total, 2),
        "splits": splits_meta,
        "validation": val_results,
        "test": test_results,
        "test_pr_curves": pr_curves,
        "global_shap_importance": global_shap,
        "leakage_audit": leakage_audit,
        "pinned_versions": pinned_versions or {},
    }

    if artifacts_dir is not None:
        adir = Path(artifacts_dir)
        adir.mkdir(parents=True, exist_ok=True)

        champion_booster.save_model(str(adir / "model.json"))
        booster_xgb.save_model(str(adir / "xgboost.json"))
        booster_smote.save_model(str(adir / "xgboost_smotenc.json"))
        joblib.dump(logreg, adir / "logreg.joblib")

        with open(adir / "features.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "simulated_data_notice": SIMULATED_DATA_NOTICE,
                    "champion_model": champion_name,
                    "feature_names": MODEL_FEATURE_NAMES,
                    "numeric_features": NUMERIC_FEATURES,
                    "categorical_features": ["category"],
                    "categories": fitted_cats,
                    "defaults": {
                        "secs_since_last_tx": DEFAULT_SECS_SINCE_LAST_TX,
                        "amt_vs_past_avg": DEFAULT_AMT_VS_PAST_AVG,
                    },
                    "pinned_versions": pinned_versions or {},
                },
                f,
                indent=2,
            )

        with open(adir / "threshold.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "champion_model": champion_name,
                    "default_review_fee": float(review_fee),
                    "champion_threshold": threshold_info[champion_name]["best_threshold"],
                    "models": threshold_info,
                },
                f,
                indent=2,
            )

        with open(adir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_meta, f, indent=2)

        # card_history.parquet (pseudonymized card_id, strictly chronological)
        hist_cols = [
            "unix_time",
            "trans_date_trans_time",
            "amt",
            "category",
            "merchant",
            "lat",
            "long",
            "merch_lat",
            "merch_long",
            "dob",
        ]
        card_hist_df = pd.concat(
            [
                df_train[hist_cols].assign(card_id=df_train["cc_num"].map(hash_card_id), split="train"),
                df_test[hist_cols].assign(card_id=df_test["cc_num"].map(hash_card_id), split="test"),
            ],
            ignore_index=True,
        ).sort_values(["card_id", "unix_time"], kind="mergesort").reset_index(drop=True)
        card_hist_df.to_parquet(adir / "card_history.parquet", index=False)

        # similar_cases.parquet (STRICTLY training-period rows only!)
        tr_meta = df_train.iloc[tr_idx].reset_index(drop=True)
        fraud_pos = np.flatnonzero(y_train == 1)
        legit_pos = np.flatnonzero(y_train == 0)
        legit_sample = rng.choice(legit_pos, size=min(15000, len(legit_pos)), replace=False)
        sim_idx = np.sort(np.concatenate([fraud_pos, legit_sample]))
        sim_df = X_train.iloc[sim_idx].copy().reset_index(drop=True)
        sim_df["category"] = sim_df["category"].astype(str)
        sim_df["is_fraud"] = y_train[sim_idx]
        sim_df["merchant"] = tr_meta.iloc[sim_idx]["merchant"].astype(str).to_numpy()
        sim_df["trans_date_trans_time"] = (
            tr_meta.iloc[sim_idx]["trans_date_trans_time"].astype(str).to_numpy()
        )
        sim_df["unix_time"] = tr_meta.iloc[sim_idx]["unix_time"].to_numpy(dtype=np.int64)
        sim_df["case_id"] = [f"TR-{i:06d}" for i in sim_idx]
        sim_df.to_parquet(adir / "similar_cases.parquet", index=False)

        # test_replay.parquet (time-ordered held-out fraudTest slice for /stream & Demo Mode)
        champ_test_probs = test_probs[champion_name]
        fraud_test_pos = np.flatnonzero(y_test == 1)
        legit_test_pos = np.flatnonzero(y_test == 0)
        replay_legit = rng.choice(legit_test_pos, size=min(1800, len(legit_test_pos)), replace=False)
        replay_fraud = rng.choice(fraud_test_pos, size=min(200, len(fraud_test_pos)), replace=False)
        replay_idx = np.sort(np.concatenate([replay_legit, replay_fraud]))
        replay_meta = df_test.iloc[replay_idx].reset_index(drop=True)
        replay_df = X_test.iloc[replay_idx].copy().reset_index(drop=True)
        replay_df["category"] = replay_df["category"].astype(str)
        replay_df["case_id"] = [f"TX-{i:07d}" for i in replay_idx]
        replay_df["card_id"] = replay_meta["cc_num"].map(hash_card_id)
        replay_df["unix_time"] = replay_meta["unix_time"].to_numpy(dtype=np.int64)
        replay_df["trans_date_trans_time"] = replay_meta["trans_date_trans_time"].astype(str)
        replay_df["dob"] = replay_meta["dob"].astype(str)
        replay_df["merchant"] = replay_meta["merchant"].astype(str)
        replay_df["lat"] = replay_meta["lat"].to_numpy(dtype=np.float64)
        replay_df["long"] = replay_meta["long"].to_numpy(dtype=np.float64)
        replay_df["merch_lat"] = replay_meta["merch_lat"].to_numpy(dtype=np.float64)
        replay_df["merch_long"] = replay_meta["merch_long"].to_numpy(dtype=np.float64)
        replay_df["is_fraud"] = y_test[replay_idx]
        replay_df["model_score"] = champ_test_probs[replay_idx]
        replay_df.to_parquet(adir / "test_replay.parquet", index=False)

        for p in sorted(adir.iterdir()):
            if p.is_file():
                print(f"Exported {p.name}: {p.stat().st_size / 1e6:.2f} MB")

    return metrics_meta
