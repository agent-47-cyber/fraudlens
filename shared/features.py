"""Single source of truth for FraudLens features and SHAP reason formatting.

Dataset note:
Sparkov simulated credit card transactions (Kaggle: kartik2112/fraud-detection).
All transactions are synthetic and used strictly for portfolio/educational work.

Leakage guarantees:
1. Forbidden identifiers (cc_num, first, last, trans_num, etc.) are never
   returned in the model feature matrix. `cc_num` is used solely to group a
   card's strictly prior transaction history.
2. Per-card history uses strictly earlier timestamps (`past_ts < current_ts`).
   Transactions occurring in the exact same second never see each other.
3. Category vocabulary can be passed in explicitly (fitted strictly on the
   training split) so unseen categories in validation/test cannot leak.
"""

from __future__ import annotations

import re
from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

SIMULATED_DATA_NOTICE = (
    "Simulated data: Sparkov synthetic credit card transactions "
    "(Kaggle kartik2112/fraud-detection). For portfolio and educational use only."
)

NUMERIC_FEATURES: list[str] = [
    "amt",
    "hour",
    "day_of_week",
    "age",
    "distance_km",
    "amt_vs_past_avg",
    "tx_count_1h",
    "tx_count_24h",
    "secs_since_last_tx",
]

CATEGORICAL_FEATURES: list[str] = ["category"]

MODEL_FEATURE_NAMES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FORBIDDEN_COLUMNS: set[str] = {
    "cc_num",
    "first",
    "last",
    "trans_num",
    "street",
    "is_fraud",
    "merchant",
    "city",
    "state",
    "zip",
    "job",
    "dob",
    "trans_date_trans_time",
    "unix_time",
    "Unnamed: 0",
}

DEFAULT_SECS_SINCE_LAST_TX = 2_592_000.0  # 30-day cap / cold-start default
DEFAULT_AMT_VS_PAST_AVG = 1.0
EARTH_RADIUS_KM = 6371.0
ONE_HOUR_SECS = 3600
ONE_DAY_SECS = 86400
EPS = 1e-6

READABLE_CATEGORIES: dict[str, str] = {
    "entertainment": "entertainment",
    "food_dining": "food and dining",
    "gas_transport": "gas and transport",
    "grocery_net": "online grocery",
    "grocery_pos": "in-store grocery",
    "health_fitness": "health and fitness",
    "home": "home goods",
    "kids_pets": "kids and pets",
    "misc_net": "online miscellaneous",
    "misc_pos": "in-store miscellaneous",
    "personal_care": "personal care",
    "shopping_net": "online shopping",
    "shopping_pos": "in-store shopping",
    "travel": "travel",
}


def readable_category(category: Any) -> str:
    """Convert raw Sparkov category codes (e.g. shopping_net) to plain English."""
    raw = str(category or "").strip()
    return READABLE_CATEGORIES.get(raw, raw.replace("_", " "))


def clean_merchant_name(merchant: Any) -> str:
    """Strip Sparkov's synthetic leading `fraud_` prefix for display only."""
    raw = str(merchant or "").strip()
    return re.sub(r"^fraud_", "", raw, flags=re.IGNORECASE)


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> Any:
    """Great-circle distance in kilometers between cardholder and merchant."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def parse_unix_time(df: pd.DataFrame) -> np.ndarray:
    """Return integer UTC epoch seconds for every row in `df`."""
    if "unix_time" in df.columns:
        return pd.to_numeric(df["unix_time"], errors="raise").to_numpy(dtype=np.int64)
    dt = pd.to_datetime(df["trans_date_trans_time"], utc=True, errors="raise")
    return (dt.astype("int64") // 1_000_000_000).to_numpy(dtype=np.int64)


def _compute_age_years(tx_dt: pd.Series, dob_dt: pd.Series) -> np.ndarray:
    years = tx_dt.dt.year - dob_dt.dt.year
    before_birthday = (tx_dt.dt.month < dob_dt.dt.month) | (
        (tx_dt.dt.month == dob_dt.dt.month) & (tx_dt.dt.day < dob_dt.dt.day)
    )
    age = (years - before_birthday.astype(np.int64)).to_numpy(dtype=np.float64)
    return np.clip(age, 0.0, 120.0)


def _assert_no_forbidden_columns(columns: list[str]) -> None:
    leaked = sorted(set(columns) & FORBIDDEN_COLUMNS)
    if leaked:
        raise ValueError(f"Forbidden columns leaked into model features: {leaked}")


def compute_batch_features(
    df: pd.DataFrame,
    categories: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly causal FraudLens features for a batch of transactions.

    Rows sharing the exact same `(cc_num, unix_time)` are processed as one batch
    so same-second transactions NEVER see each other. History continues cleanly
    across chronological splits because callers can pass concatenated train+val+test
    rows (without labels) and slice afterward.
    """
    required = {
        "cc_num",
        "trans_date_trans_time",
        "dob",
        "amt",
        "category",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for feature computation: {missing}")

    n = len(df)
    if n == 0:
        cats = list(categories) if categories is not None else []
        empty = pd.DataFrame(
            {
                **{col: pd.Series(dtype="float64") for col in NUMERIC_FEATURES},
                "category": pd.Series(dtype=pd.CategoricalDtype(categories=cats)),
            }
        )
        return empty[MODEL_FEATURE_NAMES], cats

    tx_dt = pd.to_datetime(df["trans_date_trans_time"], errors="raise")
    dob_dt = pd.to_datetime(df["dob"], errors="raise")
    unix_times = parse_unix_time(df)

    amt = pd.to_numeric(df["amt"], errors="raise").to_numpy(dtype=np.float64)
    hour = tx_dt.dt.hour.to_numpy(dtype=np.float64)
    day_of_week = tx_dt.dt.dayofweek.to_numpy(dtype=np.float64)
    age = _compute_age_years(tx_dt, dob_dt)
    distance_km = np.asarray(
        haversine_km(
            pd.to_numeric(df["lat"], errors="raise").to_numpy(dtype=np.float64),
            pd.to_numeric(df["long"], errors="raise").to_numpy(dtype=np.float64),
            pd.to_numeric(df["merch_lat"], errors="raise").to_numpy(dtype=np.float64),
            pd.to_numeric(df["merch_long"], errors="raise").to_numpy(dtype=np.float64),
        ),
        dtype=np.float64,
    )

    amt_vs_past_avg = np.full(n, DEFAULT_AMT_VS_PAST_AVG, dtype=np.float64)
    tx_count_1h = np.zeros(n, dtype=np.float64)
    tx_count_24h = np.zeros(n, dtype=np.float64)
    secs_since_last_tx = np.full(n, DEFAULT_SECS_SINCE_LAST_TX, dtype=np.float64)

    # Sort stably by (cc_num, unix_time) while tracking original positional index.
    cc_vals = df["cc_num"].to_numpy()
    order = np.lexsort((unix_times, cc_vals.astype(str)))

    i = 0
    while i < n:
        card_pos = order[i]
        card = cc_vals[card_pos]
        past_sum = 0.0
        past_count = 0
        last_ts: int | None = None
        win_1h: deque[int] = deque()
        win_24h: deque[int] = deque()

        while i < n and cc_vals[order[i]] == card:
            ts = int(unix_times[order[i]])

            # Collect all rows for this card occurring at the exact same second.
            batch_positions: list[int] = []
            while i < n and cc_vals[order[i]] == card and int(unix_times[order[i]]) == ts:
                batch_positions.append(int(order[i]))
                i += 1

            # Evict events strictly older than 1h / 24h before timestamp `ts`.
            cutoff_1h = ts - ONE_HOUR_SECS
            cutoff_24h = ts - ONE_DAY_SECS
            while win_1h and win_1h[0] < cutoff_1h:
                win_1h.popleft()
            while win_24h and win_24h[0] < cutoff_24h:
                win_24h.popleft()

            c1h = float(len(win_1h))
            c24h = float(len(win_24h))
            past_avg = (past_sum / past_count) if past_count > 0 else None
            dt_last = (
                min(float(ts - last_ts), DEFAULT_SECS_SINCE_LAST_TX)
                if last_ts is not None
                else DEFAULT_SECS_SINCE_LAST_TX
            )

            # Populate every row in this same-second batch using strictly prior state.
            for pos in batch_positions:
                if past_avg is not None:
                    amt_vs_past_avg[pos] = amt[pos] / max(past_avg, EPS)
                else:
                    amt_vs_past_avg[pos] = DEFAULT_AMT_VS_PAST_AVG
                tx_count_1h[pos] = c1h
                tx_count_24h[pos] = c24h
                secs_since_last_tx[pos] = dt_last

            # Only AFTER scoring the entire same-second batch, commit it to history.
            for pos in batch_positions:
                past_sum += amt[pos]
                past_count += 1
                win_1h.append(ts)
                win_24h.append(ts)
            last_ts = ts

    raw_cat = df["category"].astype(str)
    if categories is None:
        categories_list = sorted(raw_cat.unique().tolist())
    else:
        categories_list = list(categories)

    cat_dtype = pd.CategoricalDtype(categories=categories_list)
    out = pd.DataFrame(
        {
            "amt": amt,
            "hour": hour,
            "day_of_week": day_of_week,
            "age": age,
            "distance_km": distance_km,
            "amt_vs_past_avg": amt_vs_past_avg,
            "tx_count_1h": tx_count_1h,
            "tx_count_24h": tx_count_24h,
            "secs_since_last_tx": secs_since_last_tx,
            "category": raw_cat.astype(cat_dtype),
        },
        index=df.index,
    )[MODEL_FEATURE_NAMES]

    _assert_no_forbidden_columns(list(out.columns))
    return out, categories_list


def _to_datetime_naive(val: Any) -> datetime:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(timezone.utc).tz_localize(None)
    return ts.to_pydatetime()


def compute_single_features(
    tx: dict[str, Any],
    past_txs: list[dict[str, Any]],
    categories: list[str],
) -> pd.DataFrame:
    """Compute the exact same 10 features for one transaction at serving time.

    Strictly ignores any entry in `past_txs` whose `unix_time >= tx_unix_time`
    so same-second and future records can never leak into the prediction.
    """
    if "unix_time" in tx and tx["unix_time"] is not None:
        ts = int(tx["unix_time"])
    else:
        tx_utc = pd.Timestamp(tx["trans_date_trans_time"], tz="UTC") if pd.Timestamp(tx["trans_date_trans_time"]).tzinfo is None else pd.Timestamp(tx["trans_date_trans_time"]).tz_convert("UTC")
        ts = int(tx_utc.value // 1_000_000_000)

    tx_dt = _to_datetime_naive(tx["trans_date_trans_time"])
    dob_dt = _to_datetime_naive(tx["dob"])
    years = tx_dt.year - dob_dt.year
    if (tx_dt.month, tx_dt.day) < (dob_dt.month, dob_dt.day):
        years -= 1
    age = float(min(max(years, 0), 120))

    amt = float(tx["amt"])
    hour = float(tx_dt.hour)
    day_of_week = float(tx_dt.weekday())
    distance_km = float(
        haversine_km(
            float(tx["lat"]),
            float(tx["long"]),
            float(tx["merch_lat"]),
            float(tx["merch_long"]),
        )
    )

    cutoff_1h = ts - ONE_HOUR_SECS
    cutoff_24h = ts - ONE_DAY_SECS

    past_sum = 0.0
    past_count = 0
    count_1h = 0
    count_24h = 0
    last_ts: int | None = None

    for p in past_txs:
        pts = int(p["unix_time"])
        if pts >= ts:
            continue
        past_sum += float(p["amt"])
        past_count += 1
        if pts >= cutoff_1h:
            count_1h += 1
        if pts >= cutoff_24h:
            count_24h += 1
        if last_ts is None or pts > last_ts:
            last_ts = pts

    if past_count > 0:
        past_avg = past_sum / past_count
        amt_vs_past_avg = amt / max(past_avg, EPS)
    else:
        amt_vs_past_avg = DEFAULT_AMT_VS_PAST_AVG

    secs_since_last_tx = (
        min(float(ts - last_ts), DEFAULT_SECS_SINCE_LAST_TX)
        if last_ts is not None
        else DEFAULT_SECS_SINCE_LAST_TX
    )

    cat_dtype = pd.CategoricalDtype(categories=list(categories))
    cat_val = str(tx["category"])
    cat_series = pd.Series([cat_val], dtype=cat_dtype)

    out = pd.DataFrame(
        {
            "amt": pd.Series([amt], dtype="float64"),
            "hour": pd.Series([hour], dtype="float64"),
            "day_of_week": pd.Series([day_of_week], dtype="float64"),
            "age": pd.Series([age], dtype="float64"),
            "distance_km": pd.Series([distance_km], dtype="float64"),
            "amt_vs_past_avg": pd.Series([amt_vs_past_avg], dtype="float64"),
            "tx_count_1h": pd.Series([float(count_1h)], dtype="float64"),
            "tx_count_24h": pd.Series([float(count_24h)], dtype="float64"),
            "secs_since_last_tx": pd.Series([secs_since_last_tx], dtype="float64"),
            "category": cat_series,
        }
    )[MODEL_FEATURE_NAMES]

    _assert_no_forbidden_columns(list(out.columns))
    return out


def build_feature_matrix_for_xgb(
    feature_df: pd.DataFrame,
    categories: list[str],
) -> pd.DataFrame:
    """Validate column order/safety and enforce identical categorical dtype for XGBoost."""
    _assert_no_forbidden_columns(list(feature_df.columns))
    out = feature_df[MODEL_FEATURE_NAMES].copy()
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
    cat_dtype = pd.CategoricalDtype(categories=list(categories))
    out["category"] = out["category"].astype(str).astype(cat_dtype)
    return out


def _human_reason_text(feature: str, value: Any, shap_val: float) -> str:
    direction = "raised" if shap_val > 0 else "lowered"
    if feature == "amt":
        return f"Transaction amount of ${float(value):,.2f} {direction} fraud risk"
    if feature == "hour":
        return f"Transaction hour ({int(float(value)):02d}:00) {direction} fraud risk"
    if feature == "day_of_week":
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        idx = int(float(value)) % 7
        return f"Day of week ({days[idx]}) {direction} fraud risk"
    if feature == "age":
        return f"Cardholder age ({int(float(value))} yrs) {direction} fraud risk"
    if feature == "distance_km":
        return f"Cardholder-to-merchant distance ({float(value):,.1f} km) {direction} fraud risk"
    if feature == "amt_vs_past_avg":
        return f"Amount is {float(value):.2f}x the card's past average, which {direction} risk"
    if feature == "tx_count_1h":
        return f"{int(float(value))} prior transaction(s) in the last 1h {direction} risk"
    if feature == "tx_count_24h":
        return f"{int(float(value))} prior transaction(s) in the last 24h {direction} risk"
    if feature == "secs_since_last_tx":
        secs = float(value)
        if secs >= DEFAULT_SECS_SINCE_LAST_TX:
            gap = "30+ days (or first seen)"
        elif secs >= 3600:
            gap = f"{secs / 3600.0:.1f} hours"
        elif secs >= 60:
            gap = f"{secs / 60.0:.1f} minutes"
        else:
            gap = f"{secs:.0f} seconds"
        return f"Time since last card transaction ({gap}) {direction} risk"
    if feature == "category":
        label = readable_category(value)
        return f"Merchant category '{label}' {direction} fraud risk"
    return f"Feature '{feature}' ({value}) {direction} fraud risk"


def format_shap_reasons(
    feature_values: dict[str, Any],
    contribs: list[float] | np.ndarray,
    feature_names: list[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Format XGBoost `pred_contribs` (excluding bias term) into top-k readable reasons."""
    names = list(feature_names) if feature_names is not None else MODEL_FEATURE_NAMES
    vals = np.asarray(contribs, dtype=np.float64)
    if vals.shape[0] == len(names) + 1:
        vals = vals[:-1]  # strip bias term
    elif vals.shape[0] != len(names):
        raise ValueError(
            f"Expected {len(names)} or {len(names) + 1} contribs, got {vals.shape[0]}"
        )

    ranked_indices = np.argsort(np.abs(vals))[::-1][:top_k]
    reasons: list[dict[str, Any]] = []
    for idx in ranked_indices:
        fname = names[int(idx)]
        shap_v = float(vals[int(idx)])
        raw_v = feature_values.get(fname)
        if isinstance(raw_v, (np.floating, np.integer)):
            raw_v = raw_v.item()
        reasons.append(
            {
                "feature": fname,
                "value": raw_v,
                "shap_value": round(shap_v, 6),
                "direction": "increases_risk" if shap_v > 0 else "decreases_risk",
                "description": _human_reason_text(fname, raw_v, shap_v),
            }
        )
    return reasons
