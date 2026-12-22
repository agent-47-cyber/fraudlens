"""Shared FraudLens feature engineering and explanation helpers.

Imported directly by both the Google Colab training notebook and the FastAPI
service so there is zero copied feature code and zero training/serving skew.
"""

from .features import (
    CATEGORICAL_FEATURES,
    DEFAULT_AMT_VS_PAST_AVG,
    DEFAULT_SECS_SINCE_LAST_TX,
    FORBIDDEN_COLUMNS,
    MODEL_FEATURE_NAMES,
    NUMERIC_FEATURES,
    READABLE_CATEGORIES,
    SIMULATED_DATA_NOTICE,
    build_feature_matrix_for_xgb,
    clean_merchant_name,
    compute_batch_features,
    compute_single_features,
    format_shap_reasons,
    haversine_km,
    parse_unix_time,
    readable_category,
)

__all__ = [
    "CATEGORICAL_FEATURES",
    "DEFAULT_AMT_VS_PAST_AVG",
    "DEFAULT_SECS_SINCE_LAST_TX",
    "FORBIDDEN_COLUMNS",
    "MODEL_FEATURE_NAMES",
    "NUMERIC_FEATURES",
    "READABLE_CATEGORIES",
    "SIMULATED_DATA_NOTICE",
    "build_feature_matrix_for_xgb",
    "clean_merchant_name",
    "compute_batch_features",
    "compute_single_features",
    "format_shap_reasons",
    "haversine_km",
    "parse_unix_time",
    "readable_category",
]
