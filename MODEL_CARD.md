# FraudLens Model Card

## Model Details
- **Champion Model:** `xgboost_smotenc` (`XGBoost 2.1.4`, native JSON `artifacts/model.json`, `3.64 MB` — **selected by validation PR-AUC** `0.9458` vs `0.9400`, with its `0.0691` decision threshold locked separately by validation dollar cost)
- **Comparison Baselines:** `logistic_regression` (balanced, One-Hot + StandardScaler), `xgboost` (`scale_pos_weight`)
- **Features (10 total, from `shared/features.py`):**
  - Numeric (9): `amt`, `hour`, `day_of_week`, `age`, `distance_km`, `amt_vs_past_avg`, `tx_count_1h`, `tx_count_24h`, `secs_since_last_tx`
  - Categorical (1): `category` (native XGBoost categorical splits, vocabulary fitted on train split only)
- **Forbidden Inputs (blocked by `FORBIDDEN_COLUMNS` & tests):** `cc_num`, `first`, `last`, `trans_num`, `street`, `merchant`, `city`, `state`, `zip`, `job`, `dob`, `trans_date_trans_time`, `unix_time`, `is_fraud`
- **Pinned Environment:** Python `3.12.10` local / `3.13.18` Colab, `numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.15.2`, `scikit-learn==1.6.1`, `xgboost==2.1.4`, `imbalanced-learn==0.13.0`, `pyarrow==19.0.1`
- **Explanations:** Exact TreeSHAP via XGBoost `pred_contribs=True` (no external SHAP runtime overhead on free CPU hosting)
- **AI Investigator Layer:** Optional self-hosted open model (Qwen3 8B) via Ollama `/api/chat` (`num_ctx=8192`) with 3 tools (`card_history`, `shap_reasons`, `similar_cases`), hidden thinking text, numeric + format verification with 1 retry, and deterministic SHAP-template fallback. **The LLM never modifies the risk score.**

## Intended Use
- **Primary use:** Portfolio demonstration and educational walkthrough of leak-free fraud ML engineering, cost-sensitive thresholding, SHAP explainability, and tool-grounded LLM agents.
- **Decision workflow:** Decision-support only. Human analysts review the alert, tool evidence, and report before clicking **Approve** or **Block** (recorded in SQLite `audit_decisions`).
- **Out-of-scope / Prohibited use:** Do **not** deploy for real payment authorization, automated card blocking, credit underwriting, or regulatory compliance without real bank data, calibration, fairness audits, monitoring, and human governance.

## Training Data Disclosure (Simulated)
- **Source:** Kaggle `kartik2112/fraud-detection` (Sparkov simulated credit card transaction generator).
- **Important:** Every cardholder, merchant, coordinate, amount, and fraud label is **synthetic**.
- **Split strategy (strictly chronological):**
  - `train`: `1,037,340` rows (first 80% of `fraudTrain.csv`, fraud rate `0.5753%`)
  - `val_early`: `129,667` rows (next 10%, early stopping only, fraud rate `0.5445%`)
  - `val_thresh`: `129,668` rows (last 10%, cost-threshold selection only, fraud rate `0.6416%`)
  - `test`: `555,719` rows (`fraudTest.csv`, evaluated once, fraud rate `0.3860%`)
- **Temporal causality:** Rolling per-card history uses strictly earlier timestamps (`past_ts < current_ts`). Same-second transactions are scored as a batch before any row at that second updates history, preventing same-second leakage.

## Quantitative Performance (Held-Out `fraudTest.csv`, `$15` Review Fee)
| Metric | Logistic Regression | XGBoost | XGBoost + SMOTENC (Champion) |
| --- | ---: | ---: | ---: |
| PR-AUC | `0.1281` | `0.9049` | **`0.9099`** |
| ROC-AUC | `0.9194` | `0.9982` | `0.9973` |
| Recall @ 90% Precision | `0.0000` | `0.7874` | **`0.8047`** |
| Precision (at locked threshold) | `0.1151` | `0.5526` | `0.5521` |
| Recall (at locked threshold) | `0.7082` | `0.9203` | `0.9212` |
| Locked Threshold | `0.7456` | `0.5271` | `0.0691` |
| False Positives | `11,682` | `1,598` | `1,603` |
| False Negatives | `626` | `171` | `169` |
| True Positives | `1,519` | `1,974` | `1,976` |
| Missed Fraud Cost (FN amounts) | `$49,533.66` | `$26,126.98` | **`$19,319.61`** |
| False Alarm Cost (`FP × $15`) | `$175,230.00` | `$23,970.00` | `$24,045.00` |
| Total Cost | `$224,763.66` | `$50,096.98` | **`$43,364.61`** |

## Why the Champion Threshold Is `0.0691`
Validation PR-AUC picked the champion model (`0.9458` vs `0.9400`), while dollar cost on **unresampled** `val_thresh` picked each model's decision threshold. Two factors explain how `0.0691` emerges for `xgboost_smotenc` (compared with `0.5271` for baseline `xgboost` and `0.50` default):
1. **Asymmetric dollar loss:** A single missed fraud costs the full transaction amount (often `$300–$1,000+`), whereas a false alarm costs a fixed `$15` review fee — pulling the cost-optimal cutoff well below `0.50`.
2. **SMOTENC score inflation vs `scale_pos_weight`:** Oversampling minority fraud from `0.58%` to `~9.1%` (`sampling_strategy=0.1`) **inflates** raw predicted scores relative to the true `0.58%` base rate (though far less aggressively than baseline `xgboost`'s `scale_pos_weight ≈ 167`, which corresponds to an ~50% effective positive prior and thus requires a `0.5271` cutoff). Selecting the threshold on **unresampled** `val_thresh` aligns the decision boundary to real validation costs without touching `fraudTest`.

## Known Weaknesses & Failure Modes
1. **Synthetic distribution:** Sparkov simulates stereotyped fraud bursts (high amount, late hours, `shopping_net`), so `0.9099` PR-AUC would likely degrade on real-world adversarial fraud.
2. **Temporal drift:** Notice `fraudTest` fraud rate (`0.3860%`) is lower than `fraudTrain` (`0.5789%`), and PR-AUC dropped from `0.9458` (val) to `0.9099` (test). Production requires scheduled retraining and drift alerts.
3. **Cold-start cards:** Brand-new cards fall back to `DEFAULT_AMT_VS_PAST_AVG = 1.0` and `DEFAULT_SECS_SINCE_LAST_TX = 2,592,000.0` (30 days), reducing early velocity signal.
4. **Compact replay truncation:** Deployed `card_history_replay.parquet` keeps only the latest 40 transactions per card, whereas full training used unbounded prior history.
5. **Uncalibrated raw scores:** Because of `SMOTENC` (and `scale_pos_weight` in baseline XGBoost), raw outputs should not be interpreted as literal probabilities without Platt/isotonic calibration.
