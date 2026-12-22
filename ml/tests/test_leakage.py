"""Tests verifying zero target/temporal/identifier leakage in FraudLens."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.evaluate import (
    audit_for_leakage,
    chronological_split_indices,
    evaluate_at_threshold,
    select_threshold_by_cost,
)
from shared.features import (
    DEFAULT_AMT_VS_PAST_AVG,
    DEFAULT_SECS_SINCE_LAST_TX,
    FORBIDDEN_COLUMNS,
    MODEL_FEATURE_NAMES,
    compute_batch_features,
    compute_single_features,
)


def _sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "cc_num": "4000111122223333",
                "first": "Alice",
                "last": "Smith",
                "trans_num": "tx_1",
                "trans_date_trans_time": "2020-01-01 10:00:00",
                "unix_time": 1577872800,
                "dob": "1990-05-15",
                "amt": 50.0,
                "category": "grocery_pos",
                "lat": 37.7749,
                "long": -122.4194,
                "merch_lat": 37.7849,
                "merch_long": -122.4094,
                "is_fraud": 0,
            },
            {
                "cc_num": "4000111122223333",
                "first": "Alice",
                "last": "Smith",
                "trans_num": "tx_2",
                "trans_date_trans_time": "2020-01-01 10:30:00",
                "unix_time": 1577874600,
                "dob": "1990-05-15",
                "amt": 150.0,
                "category": "shopping_net",
                "lat": 37.7749,
                "long": -122.4194,
                "merch_lat": 34.0522,
                "merch_long": -118.2437,
                "is_fraud": 1,
            },
            {
                "cc_num": "4000111122223333",
                "first": "Alice",
                "last": "Smith",
                "trans_num": "tx_3",
                "trans_date_trans_time": "2020-01-01 12:00:00",
                "unix_time": 1577880000,
                "dob": "1990-05-15",
                "amt": 80.0,
                "category": "gas_transport",
                "lat": 37.7749,
                "long": -122.4194,
                "merch_lat": 37.8049,
                "merch_long": -122.3994,
                "is_fraud": 0,
            },
            {
                "cc_num": "5000999988887777",
                "first": "Bob",
                "last": "Jones",
                "trans_num": "tx_4",
                "trans_date_trans_time": "2020-01-01 10:05:00",
                "unix_time": 1577873100,
                "dob": "1985-12-20",
                "amt": 20.0,
                "category": "grocery_pos",
                "lat": 40.7128,
                "long": -74.0060,
                "merch_lat": 40.7228,
                "merch_long": -74.0160,
                "is_fraud": 0,
            },
        ]
    )


def test_no_forbidden_columns_in_features():
    df = _sample_transactions()
    feats, _ = compute_batch_features(df)
    assert list(feats.columns) == MODEL_FEATURE_NAMES
    assert set(MODEL_FEATURE_NAMES).isdisjoint(FORBIDDEN_COLUMNS)
    assert set(feats.columns).isdisjoint(FORBIDDEN_COLUMNS)


def test_future_rows_never_affect_earlier_rows():
    base = _sample_transactions()
    base_feats, cats = compute_batch_features(base)

    # Append extreme future transactions on the exact same cards
    future = pd.DataFrame(
        [
            {
                "cc_num": "4000111122223333",
                "first": "Alice",
                "last": "Smith",
                "trans_num": "tx_future_1",
                "trans_date_trans_time": "2020-01-01 12:00:01",
                "unix_time": 1577880001,
                "dob": "1990-05-15",
                "amt": 99999.0,
                "category": "shopping_net",
                "lat": 37.7749,
                "long": -122.4194,
                "merch_lat": 0.0,
                "merch_long": 0.0,
                "is_fraud": 1,
            }
        ]
    )
    extended = pd.concat([base, future], ignore_index=True)
    ext_feats, _ = compute_batch_features(extended, categories=cats)

    pd.testing.assert_frame_equal(
        base_feats.reset_index(drop=True),
        ext_feats.iloc[: len(base)].reset_index(drop=True),
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )


def test_same_second_transactions_never_see_each_other():
    same_ts = 1577876400  # 2020-01-01 11:00:00
    rows = [
        # Strictly earlier transaction that all three same-second rows SHOULD see
        {
            "cc_num": "4111",
            "trans_date_trans_time": "2020-01-01 10:30:00",
            "unix_time": same_ts - 1800,
            "dob": "1992-01-01",
            "amt": 100.0,
            "category": "grocery_pos",
            "lat": 10.0,
            "long": 20.0,
            "merch_lat": 10.0,
            "merch_long": 20.0,
        },
        # Three distinct transactions at the exact same second
        {
            "cc_num": "4111",
            "trans_date_trans_time": "2020-01-01 11:00:00",
            "unix_time": same_ts,
            "dob": "1992-01-01",
            "amt": 50.0,
            "category": "grocery_pos",
            "lat": 10.0,
            "long": 20.0,
            "merch_lat": 10.0,
            "merch_long": 20.0,
        },
        {
            "cc_num": "4111",
            "trans_date_trans_time": "2020-01-01 11:00:00",
            "unix_time": same_ts,
            "dob": "1992-01-01",
            "amt": 5000.0,
            "category": "shopping_net",
            "lat": 10.0,
            "long": 20.0,
            "merch_lat": 10.1,
            "merch_long": 20.1,
        },
        {
            "cc_num": "4111",
            "trans_date_trans_time": "2020-01-01 11:00:00",
            "unix_time": same_ts,
            "dob": "1992-01-01",
            "amt": 200.0,
            "category": "gas_transport",
            "lat": 10.0,
            "long": 20.0,
            "merch_lat": 10.2,
            "merch_long": 20.2,
        },
        # Strictly later row SHOULD see all 4 prior rows (1 earlier + 3 at same_ts)
        {
            "cc_num": "4111",
            "trans_date_trans_time": "2020-01-01 11:00:01",
            "unix_time": same_ts + 1,
            "dob": "1992-01-01",
            "amt": 100.0,
            "category": "grocery_pos",
            "lat": 10.0,
            "long": 20.0,
            "merch_lat": 10.0,
            "merch_long": 20.0,
        },
    ]
    df = pd.DataFrame(rows)
    feats, cats = compute_batch_features(df)

    # First row is cold-start
    assert feats.loc[0, "tx_count_1h"] == 0.0
    assert feats.loc[0, "tx_count_24h"] == 0.0
    assert feats.loc[0, "amt_vs_past_avg"] == DEFAULT_AMT_VS_PAST_AVG
    assert feats.loc[0, "secs_since_last_tx"] == DEFAULT_SECS_SINCE_LAST_TX

    # All three same-second rows must see ONLY row 0 (avg=100, count_1h=1, gap=1800)
    for idx, expected_ratio in [(1, 0.5), (2, 50.0), (3, 2.0)]:
        assert feats.loc[idx, "tx_count_1h"] == 1.0
        assert feats.loc[idx, "tx_count_24h"] == 1.0
        assert feats.loc[idx, "secs_since_last_tx"] == 1800.0
        assert feats.loc[idx, "amt_vs_past_avg"] == pytest.approx(expected_ratio, rel=1e-9)

    # Mutating row 2's amount from 5000 -> 999999 must NOT change row 1 or row 3
    df_mut = df.copy()
    df_mut.loc[2, "amt"] = 999999.0
    feats_mut, _ = compute_batch_features(df_mut, categories=cats)
    pd.testing.assert_series_equal(feats.loc[1], feats_mut.loc[1])
    pd.testing.assert_series_equal(feats.loc[3], feats_mut.loc[3])

    # Row 4 (1 second later) MUST see all 4 prior transactions
    assert feats.loc[4, "tx_count_1h"] == 4.0
    assert feats.loc[4, "tx_count_24h"] == 4.0
    assert feats.loc[4, "secs_since_last_tx"] == 1.0
    expected_avg = (100.0 + 50.0 + 5000.0 + 200.0) / 4.0
    assert feats.loc[4, "amt_vs_past_avg"] == pytest.approx(100.0 / expected_avg, rel=1e-9)

    # compute_single_features must also exclude same-second entries passed in past_txs
    single = compute_single_features(rows[1], past_txs=rows[:4], categories=cats)
    assert single.loc[0, "tx_count_1h"] == 1.0
    assert single.loc[0, "amt_vs_past_avg"] == pytest.approx(0.5, rel=1e-9)


def test_history_continues_across_splits_without_lookahead():
    df = _sample_transactions()
    feats, _ = compute_batch_features(df)
    # tx_3 (at 12:00) continues card 4000111122223333's history from tx_1 (10:00) & tx_2 (10:30)
    # 1h window excludes tx_1 and tx_2; 24h window includes both.
    assert feats.loc[2, "tx_count_1h"] == 0.0
    assert feats.loc[2, "tx_count_24h"] == 2.0
    assert feats.loc[2, "amt_vs_past_avg"] == pytest.approx(80.0 / 100.0, rel=1e-9)
    assert feats.loc[2, "secs_since_last_tx"] == 5400.0


def test_chronological_80_10_10_split_is_strictly_time_ordered():
    rng = np.random.default_rng(7)
    ts = rng.integers(1_000, 5_000, size=100)
    tr, ve, vt = chronological_split_indices(ts)
    assert len(tr) == 80
    assert len(ve) == 10
    assert len(vt) == 10
    assert len(set(tr) | set(ve) | set(vt)) == 100
    assert ts[tr].max() <= ts[ve].min()
    assert ts[ve].max() <= ts[vt].min()


def test_cost_threshold_accounts_for_amount_and_review_fee():
    y_true = np.array([1, 1, 0, 0, 0])
    y_prob = np.array([0.90, 0.40, 0.45, 0.10, 0.05])
    amounts = np.array([50.0, 500.0, 10.0, 10.0, 10.0])

    # With low review fee ($5), catching the $500 fraud at threshold ~0.40 is far cheaper
    res_low_fee = select_threshold_by_cost(y_true, y_prob, amounts, review_fee=5.0)
    eval_low = evaluate_at_threshold(y_true, y_prob, amounts, res_low_fee["best_threshold"], review_fee=5.0)
    assert eval_low["confusion_matrix"]["fn"] == 0
    assert eval_low["total_cost"] == pytest.approx(5.0)

    # With huge review fee ($1000), avoiding false alarms beats catching the $500 fraud
    res_high_fee = select_threshold_by_cost(y_true, y_prob, amounts, review_fee=1000.0)
    eval_high = evaluate_at_threshold(y_true, y_prob, amounts, res_high_fee["best_threshold"], review_fee=1000.0)
    assert eval_high["confusion_matrix"]["fp"] == 0
    assert eval_high["missed_fraud_cost"] == pytest.approx(500.0)


def test_audit_for_leakage_flags_near_perfect_and_rejects_bad_columns():
    audit = audit_for_leakage(
        MODEL_FEATURE_NAMES,
        np.array([1, 2]),
        np.array([3, 4]),
        np.array([5, 6]),
        np.array([7, 8]),
        val_pr_auc=0.99,
    )
    assert audit["suspicious_near_perfect"] is True
    assert audit["monotonic_split_boundaries"] is True

    with pytest.raises(ValueError, match="forbidden features"):
        audit_for_leakage(
            MODEL_FEATURE_NAMES + ["cc_num"],
            np.array([1]),
            np.array([2]),
            np.array([3]),
            np.array([4]),
            val_pr_auc=0.70,
        )


def test_metrics_pr_curves_area_matches_reported_pr_auc():
    import json
    from pathlib import Path

    metrics_path = Path("artifacts/metrics.json")
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for model_name in ("logistic_regression", "xgboost", "xgboost_smotenc"):
        curve = metrics["test_pr_curves"][model_name]
        assert len(curve) >= 100, f"{model_name} has too few PR points: {len(curve)}"
        rec = np.array([p["recall"] for p in curve], dtype=np.float64)
        prec = np.array([p["precision"] for p in curve], dtype=np.float64)
        assert rec.min() <= 0.01, f"{model_name} curve missing low recall: {rec.min()}"
        assert rec.max() >= 0.90, f"{model_name} curve missing high recall: {rec.max()}"
        area = float(np.trapezoid(prec, rec))
        reported = float(metrics["test"][model_name]["pr_auc"])
        assert abs(area - reported) <= 0.02, (
            f"{model_name} PR curve area {area:.5f} differs from reported PR-AUC {reported:.5f}"
        )
