"""Tests verifying batch-vs-single feature parity and XGBoost JSON/SHAP round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from shared.features import (
    MODEL_FEATURE_NAMES,
    build_feature_matrix_for_xgb,
    compute_batch_features,
    compute_single_features,
    format_shap_reasons,
)


def _realistic_txs() -> list[dict]:
    base = 1600000000
    rows = [
        # Card A: cold start, 1h burst, same-second tie, 24h window, >30 day gap
        ("cardA", base, 25.0, "grocery_pos", 37.77, -122.42, 37.78, -122.41, "1991-03-10"),
        ("cardA", base + 600, 120.0, "gas_transport", 37.77, -122.42, 37.90, -122.30, "1991-03-10"),
        ("cardA", base + 1200, 450.0, "shopping_net", 37.77, -122.42, 34.05, -118.24, "1991-03-10"),
        ("cardA", base + 1200, 15.0, "food_dining", 37.77, -122.42, 37.76, -122.43, "1991-03-10"),
        ("cardA", base + 20000, 80.0, "entertainment", 37.77, -122.42, 37.80, -122.40, "1991-03-10"),
        ("cardA", base + 3_000_000, 300.0, "travel", 37.77, -122.42, 40.71, -74.01, "1991-03-10"),
        # Card B: interleaved timestamps
        ("cardB", base + 300, 60.0, "grocery_pos", 40.71, -74.01, 40.72, -74.00, "1978-11-25"),
        ("cardB", base + 900, 220.0, "shopping_pos", 40.71, -74.01, 40.75, -73.98, "1978-11-25"),
    ]
    out = []
    for idx, (cc, ts, amt, cat, lat, lon, mlat, mlon, dob) in enumerate(rows):
        out.append(
            {
                "cc_num": cc,
                "trans_num": f"t_{idx}",
                "unix_time": ts,
                "trans_date_trans_time": pd.Timestamp(ts, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M:%S"),
                "dob": dob,
                "amt": amt,
                "category": cat,
                "lat": lat,
                "long": lon,
                "merch_lat": mlat,
                "merch_long": mlon,
            }
        )
    return out


def test_batch_and_single_features_match_row_by_row():
    records = _realistic_txs()
    df = pd.DataFrame(records)
    # Shuffle input order to verify sorting invariance
    df_shuffled = df.sample(frac=1.0, random_state=42)
    batch_feats, cats = compute_batch_features(df_shuffled)
    batch_feats = batch_feats.sort_index()

    for idx, tx in enumerate(records):
        past = [r for r in records if r["cc_num"] == tx["cc_num"] and r["unix_time"] < tx["unix_time"]]
        single_feats = compute_single_features(tx, past_txs=past, categories=cats)
        assert list(single_feats.columns) == list(batch_feats.columns) == MODEL_FEATURE_NAMES
        pd.testing.assert_frame_equal(
            batch_feats.iloc[[idx]].reset_index(drop=True),
            single_feats.reset_index(drop=True),
            check_exact=False,
            atol=1e-9,
            rtol=1e-9,
        )


def test_xgboost_native_json_and_pred_contribs_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(123)
    cats = ["grocery_pos", "shopping_net", "gas_transport", "travel"]
    n = 120
    rows = []
    for i in range(n):
        amt = float(rng.exponential(100.0))
        cat = cats[int(rng.integers(0, len(cats)))]
        ts = 1600000000 + i * 1800
        rows.append(
            {
                "cc_num": f"card_{i % 6}",
                "unix_time": ts,
                "trans_date_trans_time": pd.Timestamp(ts, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M:%S"),
                "dob": "1988-06-01",
                "amt": amt,
                "category": cat,
                "lat": 37.77,
                "long": -122.42,
                "merch_lat": 37.77 + float(rng.normal(0, 0.3)),
                "merch_long": -122.42 + float(rng.normal(0, 0.3)),
            }
        )
    raw_df = pd.DataFrame(rows)
    feats, fitted_cats = compute_batch_features(raw_df, categories=cats)
    X = build_feature_matrix_for_xgb(feats, fitted_cats)
    y = ((X["amt"] > 150.0) | (X["category"] == "shopping_net")).astype(int).to_numpy()

    dtrain = xgb.DMatrix(X, label=y, enable_categorical=True)
    booster = xgb.train(
        {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "max_depth": 3,
            "seed": 42,
        },
        dtrain,
        num_boost_round=15,
    )

    model_path = tmp_path / "model.json"
    booster.save_model(str(model_path))

    reloaded = xgb.Booster()
    reloaded.load_model(str(model_path))

    dtest = xgb.DMatrix(X.iloc[:5], enable_categorical=True)
    p_orig = booster.predict(dtest)
    p_reload = reloaded.predict(dtest)
    np.testing.assert_allclose(p_orig, p_reload, atol=1e-7)

    margins = reloaded.predict(dtest, output_margin=True)
    contribs = reloaded.predict(dtest, pred_contribs=True)
    assert contribs.shape == (5, len(MODEL_FEATURE_NAMES) + 1)
    np.testing.assert_allclose(contribs.sum(axis=1), margins, atol=1e-5)

    row_values = X.iloc[0].to_dict()
    reasons = format_shap_reasons(row_values, contribs[0], MODEL_FEATURE_NAMES, top_k=5)
    assert len(reasons) == 5
    for r in reasons:
        assert r["feature"] in MODEL_FEATURE_NAMES
        assert r["direction"] in {"increases_risk", "decreases_risk"}
        assert isinstance(r["description"], str) and len(r["description"]) > 10
