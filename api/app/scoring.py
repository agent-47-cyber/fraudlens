"""Model artifact loader, scoring engine, XGBoost pred_contribs SHAP, and tool data lookups.

Always imports `shared.features` directly — zero copied feature code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from shared.features import (
    MODEL_FEATURE_NAMES,
    NUMERIC_FEATURES,
    SIMULATED_DATA_NOTICE,
    build_feature_matrix_for_xgb,
    clean_merchant_name,
    compute_single_features,
    format_shap_reasons,
    readable_category,
)


class ScoringEngine:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        self.features_meta = self._load_json("features.json")
        self.threshold_meta = self._load_json("threshold.json")
        self.metrics_meta = self._load_json("metrics.json")

        self.champion_model: str = self.features_meta["champion_model"]
        self.categories: list[str] = list(self.features_meta["categories"])
        self.default_threshold: float = float(self.threshold_meta["champion_threshold"])
        self.default_review_fee: float = float(self.threshold_meta.get("default_review_fee", 15.0))

        self.booster = xgb.Booster()
        self.booster.load_model(str(self.artifacts_dir / "model.json"))

        # Held-out test replay cases (chronological)
        replay_df = pd.read_parquet(self.artifacts_dir / "test_replay.parquet")
        self.replay_df = replay_df.sort_values("unix_time", kind="mergesort").reset_index(drop=True)
        self._case_index: dict[str, int] = {
            str(cid): idx for idx, cid in enumerate(self.replay_df["case_id"].tolist())
        }

        # Strictly training-period similar cases
        self.similar_df = pd.read_parquet(self.artifacts_dir / "similar_cases.parquet")
        self._sim_means: dict[str, float] = {}
        self._sim_stds: dict[str, float] = {}
        sim_mat_cols = []
        for col in NUMERIC_FEATURES:
            vals = self.similar_df[col].to_numpy(dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals)) or 1.0
            self._sim_means[col] = mean
            self._sim_stds[col] = std
            sim_mat_cols.append((vals - mean) / std)
        self._sim_norm_matrix = np.column_stack(sim_mat_cols)
        self._sim_cats = self.similar_df["category"].astype(str).to_numpy()

        # Per-card history lookup (prefer full local parquet, fall back to compact replay parquet)
        full_hist = self.artifacts_dir / "card_history.parquet"
        compact_hist = self.artifacts_dir / "card_history_replay.parquet"
        hist_path = full_hist if full_hist.exists() else compact_hist
        self.history_df = pd.read_parquet(hist_path)
        self.history_df = self.history_df.sort_values(["card_id", "unix_time"], kind="mergesort").reset_index(drop=True)
        self._hist_by_card: dict[str, pd.DataFrame] = {
            str(cid): grp for cid, grp in self.history_df.groupby("card_id", sort=False)
        }

    def _load_json(self, filename: str) -> dict[str, Any]:
        with open(self.artifacts_dir / filename, encoding="utf-8") as f:
            return json.load(f)

    def get_threshold_for_review_fee(self, review_fee: float | None = None) -> float:
        if review_fee is None:
            return self.default_threshold
        fee_map = (
            self.threshold_meta.get("models", {})
            .get(self.champion_model, {})
            .get("optimal_by_review_fee", {})
        )
        if not fee_map:
            return self.default_threshold
        closest_key = min(fee_map.keys(), key=lambda k: abs(float(k) - float(review_fee)))
        return float(fee_map[closest_key]["threshold"])

    def get_card_past_txs(self, card_id: str | None, before_unix_time: int) -> list[dict[str, Any]]:
        """Return strictly prior transactions (`unix_time < before_unix_time`) for `card_id`."""
        if not card_id or card_id not in self._hist_by_card:
            return []
        grp = self._hist_by_card[card_id]
        prior = grp[grp["unix_time"] < int(before_unix_time)]
        if prior.empty:
            return []
        return prior.to_dict(orient="records")

    def summarize_card_history(
        self,
        card_id: str | None,
        before_unix_time: int,
        current_amt: float | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Structured history summary used by the AI investigator tool and Case timeline."""
        prior = self.get_card_past_txs(card_id, before_unix_time)
        if not prior:
            return {
                "card_id": card_id or "unknown",
                "prior_tx_count": 0,
                "current_amt": round(float(current_amt), 2) if current_amt is not None else None,
                "past_avg_amt": 0.0,
                "amount_vs_avg_ratio": 1.0,
                "past_max_amt": 0.0,
                "tx_count_1h": 0,
                "tx_count_24h": 0,
                "secs_since_last_tx": None,
                "mins_since_last_tx": None,
                "hours_since_last_tx": None,
                "recent_transactions": [],
            }
        amts = [float(r["amt"]) for r in prior]
        past_avg = float(np.mean(amts))
        ratio = (
            round(float(current_amt) / max(past_avg, 1e-6), 2)
            if current_amt is not None
            else 1.0
        )
        ts_list = [int(r["unix_time"]) for r in prior]
        c1h = sum(1 for t in ts_list if t >= before_unix_time - 3600)
        c24h = sum(1 for t in ts_list if t >= before_unix_time - 86400)
        gap = int(before_unix_time - ts_list[-1])
        recent = [
            {
                "trans_date_trans_time": str(r.get("trans_date_trans_time", "")),
                "unix_time": int(r["unix_time"]),
                "amt": round(float(r["amt"]), 2),
                "category": str(r.get("category", "")),
                "category_readable": readable_category(r.get("category", "")),
                "merchant": clean_merchant_name(r.get("merchant", "")),
                "lat": float(r["lat"]) if "lat" in r and pd.notna(r["lat"]) else None,
                "long": float(r["long"]) if "long" in r and pd.notna(r["long"]) else None,
                "merch_lat": float(r["merch_lat"]) if "merch_lat" in r and pd.notna(r["merch_lat"]) else None,
                "merch_long": float(r["merch_long"]) if "merch_long" in r and pd.notna(r["merch_long"]) else None,
            }
            for r in prior[-limit:]
        ]
        return {
            "card_id": card_id,
            "prior_tx_count": len(prior),
            "current_amt": round(float(current_amt), 2) if current_amt is not None else None,
            "past_avg_amt": round(past_avg, 2),
            "amount_vs_avg_ratio": ratio,
            "past_max_amt": round(float(np.max(amts)), 2),
            "tx_count_1h": int(c1h),
            "tx_count_24h": int(c24h),
            "secs_since_last_tx": gap,
            "mins_since_last_tx": round(gap / 60.0, 1),
            "hours_since_last_tx": round(gap / 3600.0, 2),
            "recent_transactions": recent,
        }

    def score_feature_frame(
        self,
        feature_df: pd.DataFrame,
        review_fee: float | None = None,
    ) -> dict[str, Any]:
        """Score an already-engineered 1-row feature DataFrame with XGBoost + pred_contribs."""
        X = build_feature_matrix_for_xgb(feature_df, self.categories)
        dmat = xgb.DMatrix(X, enable_categorical=True)
        prob = float(self.booster.predict(dmat)[0])
        contribs = self.booster.predict(dmat, pred_contribs=True)[0]
        threshold = self.get_threshold_for_review_fee(review_fee)

        feat_dict: dict[str, Any] = {}
        for col in MODEL_FEATURE_NAMES:
            val = X.iloc[0][col]
            if isinstance(val, (np.floating, np.integer)):
                feat_dict[col] = round(float(val), 4)
            else:
                feat_dict[col] = str(val)

        reasons = format_shap_reasons(feat_dict, contribs, MODEL_FEATURE_NAMES, top_k=5)
        all_reasons = format_shap_reasons(
            feat_dict, contribs, MODEL_FEATURE_NAMES, top_k=len(MODEL_FEATURE_NAMES)
        )
        return {
            "risk_score": round(prob, 6),
            "threshold": round(threshold, 6),
            "decision": "flag" if prob >= threshold else "approve",
            "champion_model": self.champion_model,
            "features": feat_dict,
            "top_reasons": reasons,
            "all_shap": all_reasons,
            "bias": round(float(contribs[-1]), 6),
            "simulated_data_notice": SIMULATED_DATA_NOTICE,
        }

    def score_transaction(
        self,
        tx: dict[str, Any],
        past_txs: list[dict[str, Any]] | None = None,
        review_fee: float | None = None,
    ) -> dict[str, Any]:
        """Compute strictly causal features via `shared.features` and score with XGBoost."""
        if past_txs is None:
            ts = int(tx["unix_time"]) if tx.get("unix_time") is not None else int(
                pd.Timestamp(tx["trans_date_trans_time"], tz="UTC").value // 1_000_000_000
            )
            tx = {**tx, "unix_time": ts}
            past_txs = self.get_card_past_txs(tx.get("card_id"), ts)

        feat_df = compute_single_features(tx, past_txs=past_txs, categories=self.categories)
        return self.score_feature_frame(feat_df, review_fee=review_fee)

    def find_similar_cases(self, feature_values: dict[str, Any], k: int = 5) -> dict[str, Any]:
        """Find nearest historical cases strictly inside the training-only `similar_cases.parquet`."""
        q_vec = np.array(
            [
                (float(feature_values[col]) - self._sim_means[col]) / self._sim_stds[col]
                for col in NUMERIC_FEATURES
            ],
            dtype=np.float64,
        )
        dists = np.linalg.norm(self._sim_norm_matrix - q_vec, axis=1)
        # Small bonus for exact category match
        q_cat = str(feature_values.get("category", ""))
        dists = dists + np.where(self._sim_cats == q_cat, 0.0, 0.5)

        top_idx = np.argsort(dists)[:k]
        cases = []
        fraud_matches = 0
        for idx in top_idx:
            row = self.similar_df.iloc[int(idx)]
            is_fraud = int(row["is_fraud"])
            fraud_matches += is_fraud
            cases.append(
                {
                    "case_id": str(row["case_id"]),
                    "is_fraud": is_fraud,
                    "amt": round(float(row["amt"]), 2),
                    "category": str(row["category"]),
                    "category_readable": readable_category(row["category"]),
                    "hour": int(float(row["hour"])),
                    "distance_km": round(float(row["distance_km"]), 1),
                    "amt_vs_past_avg": round(float(row["amt_vs_past_avg"]), 2),
                    "tx_count_24h": int(float(row["tx_count_24h"])),
                    "similarity_distance": round(float(dists[int(idx)]), 3),
                }
            )
        return {
            "source_split": "train_only",
            "k": len(cases),
            "fraud_count_in_similar": fraud_matches,
            "fraud_rate_in_similar": round(fraud_matches / max(len(cases), 1), 3),
            "cases": cases,
        }

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        idx = self._case_index.get(case_id)
        if idx is None:
            return None
        row = self.replay_df.iloc[idx]
        feat_df = pd.DataFrame([{col: row[col] for col in MODEL_FEATURE_NAMES}])
        scored = self.score_feature_frame(feat_df)
        card_id = str(row["card_id"])
        unix_time = int(row["unix_time"])
        history = self.summarize_card_history(
            card_id, unix_time, current_amt=float(row["amt"]), limit=10
        )
        return {
            "case_id": str(row["case_id"]),
            "card_id": card_id,
            "unix_time": unix_time,
            "trans_date_trans_time": str(row["trans_date_trans_time"]),
            "dob": str(row["dob"]),
            "merchant": clean_merchant_name(row["merchant"]),
            "category": str(row["category"]),
            "amt": round(float(row["amt"]), 2),
            "lat": float(row["lat"]),
            "long": float(row["long"]),
            "merch_lat": float(row["merch_lat"]),
            "merch_long": float(row["merch_long"]),
            "actual_label_simulated": int(row["is_fraud"]),
            **scored,
            "card_history": history,
        }

    def list_cases(self, limit: int = 50, flagged_only: bool = False) -> list[dict[str, Any]]:
        df = self.replay_df
        if flagged_only:
            df = df[df["model_score"] >= self.default_threshold]
        subset = df.head(max(1, min(int(limit), 500)))
        out = []
        for _, row in subset.iterrows():
            score = float(row["model_score"])
            out.append(
                {
                    "case_id": str(row["case_id"]),
                    "card_id": str(row["card_id"]),
                    "unix_time": int(row["unix_time"]),
                    "trans_date_trans_time": str(row["trans_date_trans_time"]),
                    "merchant": clean_merchant_name(row["merchant"]),
                    "category": str(row["category"]),
                    "amt": round(float(row["amt"]), 2),
                    "risk_score": round(score, 6),
                    "threshold": round(self.default_threshold, 6),
                    "decision": "flag" if score >= self.default_threshold else "approve",
                    "distance_km": round(float(row["distance_km"]), 1),
                    "actual_label_simulated": int(row["is_fraud"]),
                }
            )
        return out

    def get_demo_case_ids(self) -> dict[str, Any]:
        """Select deterministic real held-out test rows for the <45s scripted Demo Mode."""
        thr = self.default_threshold
        legit_df = self.replay_df[
            (self.replay_df["model_score"] < thr * 0.25)
            & (self.replay_df["is_fraud"] == 0)
            & (self.replay_df["amt"] >= 20)
            & (self.replay_df["amt"] <= 120)
        ]
        fraud_df = self.replay_df[
            (self.replay_df["model_score"] >= max(thr, 0.75))
            & (self.replay_df["is_fraud"] == 1)
            & (self.replay_df["amt"] >= 250)
        ]
        normal_id = str(legit_df.iloc[0]["case_id"]) if not legit_df.empty else str(self.replay_df.iloc[0]["case_id"])
        fraud_id = str(fraud_df.iloc[0]["case_id"]) if not fraud_df.empty else str(self.replay_df.iloc[-1]["case_id"])
        fp_df = self.replay_df[
            (self.replay_df["model_score"] >= thr) & (self.replay_df["is_fraud"] == 0)
        ].sort_values("model_score", ascending=True)
        fp_id = str(fp_df.iloc[0]["case_id"]) if not fp_df.empty else None
        extra_frauds = [str(x) for x in fraud_df["case_id"].iloc[1:3].tolist()]
        extra_legits = [str(x) for x in legit_df["case_id"].iloc[1:3].tolist()]
        showcase = [normal_id, fraud_id, *extra_frauds, *extra_legits]
        if fp_id and fp_id not in showcase:
            showcase.append(fp_id)
        return {
            "normal_case_id": normal_id,
            "fraud_case_id": fraud_id,
            "false_positive_case_id": fp_id,
            "showcase_case_ids": showcase[:7],
        }
