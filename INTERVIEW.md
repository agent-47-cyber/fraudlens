# FraudLens — 20 Interview Questions & Answers

Every answer below cites the exact implementation and verified numbers in this repository (`C:\dev\fraudlens`, Sparkov simulated dataset).

---

### 1. Why did you split strictly by time instead of using `train_test_split(..., shuffle=True)`?
Credit card fraud is a forecasting problem on drifting behavior. A random split lets future transactions leak into training and makes rolling card histories cheat. In [ml/evaluate.py](ml/evaluate.py) (`chronological_split_indices`) and [ml/train_pipeline.py](ml/train_pipeline.py), we sort `fraudTrain.csv` by `unix_time` and split **80% train (`1,037,340`) / 10% early stopping (`129,667`) / 10% threshold selection (`129,668`)**. `fraudTest.csv` (`555,719` rows) strictly follows `fraudTrain.csv` (`2020-06-21 12:14:25 -> 2020-12-31`) and is evaluated exactly once.

### 2. Why separate `val_early` (10%) and `val_thresh` (10%)?
If you early-stop XGBoost *and* pick your cost-optimal threshold on the exact same validation set, the threshold overfits slightly to those early-stopping choices. Separating them gives an unbiased validation set for threshold optimization (`val_thresh`) while keeping `fraudTest.csv` completely untouched.

### 3. How do you guarantee zero target/temporal leakage in per-card rolling history?
In [shared/features.py](shared/features.py) (`compute_batch_features`), we sort rows by `(cc_num, unix_time)` and maintain running sums, counts, and two sliding `deque` windows (1h and 24h). Crucially, we only ever read state from rows with `past_ts < current_ts`. We prove it in [ml/tests/test_leakage.py](ml/tests/test_leakage.py) (`test_future_rows_never_affect_earlier_rows`) by mutating/appending extreme future rows and asserting earlier features stay identical within `1e-12`.

### 4. How did you handle two transactions on the same card at the exact same second?
In `compute_batch_features`, we group every card's rows sharing the exact same `unix_time == ts` into `batch_positions`. We score **every** row in that same-second batch using only strictly prior state, and only commit the batch into `past_sum`, `past_count`, `win_1h`, `win_24h`, and `last_ts` *after* the entire batch is scored. `test_same_second_transactions_never_see_each_other` mutates one same-second row's amount from `$5,000` to `$999,999` and asserts sibling rows at that second don't change.

### 5. Why do you concatenate `fraudTrain` and `fraudTest` before computing rolling features — isn't that leakage?
No, because labels (`is_fraud`) are dropped before concatenation, features are strictly backward-looking (`past_ts < current_ts`), and the category vocabulary is fitted **strictly** on the 80% training split (`train_categories`). Concatenating prevents every card's history from artificially resetting to cold-start at the `fraudTrain -> fraudTest` boundary.

### 6. How do you prevent training-serving skew between Colab and FastAPI?
There is **zero copied feature code**. Colab clones this GitHub repo and imports `shared/features.py` directly. FastAPI (`api/app/scoring.py`) imports the exact same `shared/features.py`, and [ml/tests/test_feature_parity.py](ml/tests/test_feature_parity.py) asserts `compute_batch_features` matches `compute_single_features` row-by-row within `1e-9` across cold starts, 1h bursts, 24h windows, same-second collisions, and 30+ day gaps. We also verified Colab-to-Windows prediction parity at **`1.19e-07`** with pinned `xgboost==2.1.4`.

### 7. Why never feed `cc_num`, `first`, `last`, or `trans_num` into the model?
In Sparkov (and real life), identifiers let tree models memorize compromised cards or fake customer IDs, producing fake high accuracy that collapses on new cards. `FORBIDDEN_COLUMNS` in [shared/features.py](shared/features.py) blocks them, `cc_num` is only used to group past history (and SHA-256 hashed to `card_id` in `card_history.parquet`), and `test_no_forbidden_columns_in_features` enforces it in CI/pytest.

### 8. Why report PR-AUC and Recall @ 90% Precision instead of accuracy or ROC-AUC?
`fraudTest` is only `0.3860%` fraud — predicting "legitimate" every time gives `99.61%` accuracy and useless fraud protection. Even ROC-AUC stays artificially high (`0.9194` for LogReg!) because the massive true-negative count dominates the false-positive rate denominator. PR-AUC focuses strictly on the minority fraud class: LogReg scored `0.1281` PR-AUC and `0.0000` Recall@90%P, whereas `xgboost_smotenc` achieved **`0.9099` PR-AUC** and **`0.8047` Recall@90%P**.

### 9. Why did `xgboost_smotenc` beat both LogReg and standard XGBoost?
Logistic Regression cannot model non-linear interactions like "moderate amount + late night + `shopping_net` + high 24h velocity." Standard XGBoost (`scale_pos_weight`) got `0.9049` test PR-AUC and `$50,096.98` total cost. `SMOTENC` (applied **strictly to training rows only**, handling the categorical `category` column natively, resampled to 10% ratio) reduced missed-fraud dollars on `fraudTest` from `$26,126.98` to **`$19,319.61`**, dropping total cost to **`$43,364.61`** (`$6,732` savings over XGBoost and `$181,399` over LogReg).

### 10. Why is the champion threshold `0.0691` instead of `0.50`?
Two reasons: (1) missing a high-dollar fraud costs the entire transaction amount, whereas a false alarm costs a `$15` review fee; and (2) `SMOTENC` changes training class balance (~9.1% vs ~0.6%), shifting raw output probabilities. In [ml/evaluate.py](ml/evaluate.py), `select_threshold_by_cost` searches candidate thresholds on unresampled `val_thresh` to minimize `sum(FN amounts) + FP * review_fee`, locking `0.0691`.

### 11. Why export XGBoost as native `model.json` instead of `pickle` / `joblib`?
Pickle files break across Python/library versions and carry arbitrary code execution risk on load. Native JSON (`booster.save_model("model.json")`) is portable, safe, compact (`3.64 MB`), and reproduced Colab's predictions on Windows to `1.19e-07` when paired with pinned `xgboost==2.1.4`.

### 12. Why compute SHAP via XGBoost `pred_contribs=True` instead of the `shap` package?
`pred_contribs=True` computes exact TreeSHAP values inside XGBoost's C++ core with zero extra memory/dependency bloat on a free CPU Docker host. Each row returns `10 + 1` values (10 features + bias term) whose sum equals the raw margin (verified within `1.34e-05` on Windows float32 across 853 trees). `format_shap_reasons` in `shared/features.py` turns the top 5 into readable analyst sentences.

### 13. Why did validation PR-AUC (`0.9458`) drop to test PR-AUC (`0.9099`)?
That modest ~3.6 point drop is healthy and expected under a true out-of-time split! Fraud rate shifted from `0.6416%` (`val_thresh`) to `0.3860%` (`fraudTest`), plus unseen card behavior accumulates in late 2020. `audit_for_leakage` automatically flags any `val_pr_auc >= 0.98` as suspicious.

### 14. How do you prevent the LLM investigator from hallucinating numbers, wrong categories, or hiding evidence?
In [api/app/investigator.py](api/app/investigator.py), the LLM never sees raw CSVs and is offered 3 grounded tools (`card_history`, `shap_reasons`, `similar_cases`). SSE streams each tool step ONLY when Qwen actually calls that tool; any skipped tool supplied by code is labelled `"added by system"`. After generation, we run three validators: (1) `verify_report_numbers` checks every numeric token against tool outputs; (2) `verify_report_words` verifies the summary category matches `category_readable`, checks every raised/lowered claim against its SHAP direction, and requires the exact `X of 5 similar training cases were fraud` count on the side it supports; and (3) `_validate_report_format` enforces the 4-field schema and bans raw snake_case category codes. On any failure, it **retries once** with corrective feedback; if it still fails or Ollama errors, it falls back cleanly to `build_template_report`.

**Real bug caught in review (Prompt Leakage & Word Checker):** An early draft of `INVESTIGATOR_SYSTEM_PROMPT` mistakenly included `TX-0001956`'s real values (`$931.82`, `16.37x`, `$56.91`, `online shopping`) as a formatting example — so the model could echo the example instead of reading tools. Also, checking numbers alone missed `TX-0000276` mislabeling `entertainment` as `online shopping` and let `TX-0199122` omit its `4 of 5` similar-cases fraud count. We replaced the example with pure placeholders (`$<amount>`, `<category>`, `<ratio>`, `$<average>`), added `verify_report_words`, removed the artificial `0.18s` pre-call SSE delay, and added regression tests in `api/tests/test_api.py`.

### 15. Why hide the model's thinking text and keep the LLM out of scoring?
Internal `<think>` traces clutter analyst workflows and can contain discarded guesses or unverified math. `strip_thinking()` strips `<think>...</think>` and ignores `message.thinking`, showing only tool steps and the verified final report. And the risk score always comes verbatim from XGBoost — the LLM cannot modify `risk_score`, and `human_decision_required` is always `true`.

### 16. Why support `LLM_MODE=live|saved|template`?
A self-hosted open model (Qwen3 8B, `num_ctx=8192`) via Ollama is free and private on your own GPU or temporary Colab tunnel (`LLM_BASE_URL`), while free cloud CPU hosts cannot run 8B+ models. `saved` mode lets the public Vercel/Docker site serve real, pre-verified Qwen reports labelled `"Generated earlier by self-hosted open model (Qwen3 8B)"` (with unsaved cases labelled `"Generated from SHAP template"`), avoiding paid API keys completely.

### 17. How do you keep `similar_cases.parquet` leak-free and unbiased?
In [ml/train_pipeline.py](ml/train_pipeline.py), `similar_cases.parquet` is constructed **strictly from `tr_idx` (the 80% training split)** — never from `val_early`, `val_thresh`, or `fraudTest` — and `test_end_to_end_training_pipeline_on_synthetic_sample` asserts `sim_df["unix_time"].max() <= max_train_ts`. Nearest-neighbor matching in `api/app/scoring.py` uses only the 9 standardized numeric features plus `category` (never `is_fraud` or `risk_score`).

**Real bug caught in review (Biased Base Rate — `28.46%` vs `0.58%`):** The first version of `similar_cases.parquet` kept all `5,968` training frauds alongside only `15,000` legits (`28.46%` fraud rate — roughly 49x higher than the real `~0.58%` training base rate!), skewing neighbor counts toward fraud. We rebuilt it as a uniform random sample of `100,000` rows strictly from the training split (`99,414` legit + `586` fraud = `0.586%` fraud), preserving the true base rate without label bias.

### 18. How is SSE streaming implemented for both the feed and the AI investigator?
In [api/app/stream.py](api/app/stream.py), `GET /stream` emits `event: transaction` frames chronologically from held-out `test_replay.parquet` (or the 2-event `?mode=demo` sequence). In [api/app/investigator.py](api/app/investigator.py), `GET /investigate/{case_id}/stream` yields each `event: step` as tools run and offloads the blocking Ollama call to `asyncio.to_thread(...)` so the FastAPI event loop stays responsive while streaming `event: report`.

### 19. How are human decisions audited and API endpoints protected?
[api/app/audit.py](api/app/audit.py) persists every **Approve** / **Block** decision into SQLite (`audit_decisions` with `CHECK (action IN ('approve', 'block'))`, `analyst`, `note`, `model_score`, UTC timestamp) behind a thread lock. [api/app/main.py](api/app/main.py) validates every payload with Pydantic v2 (422 on bad amounts/actions), logs latency via `X-Latency-Ms`, and enforces a sliding-window per-IP rate limiter (`429`) on `/investigate` and `/investigate/{id}/stream`.

### 20. If you took FraudLens to production at a real bank, what would you change first?
1. Train on real, consented production transactions with delayed chargeback label maturity (30–90 day lag) and shadow-mode evaluation.
2. Add probability calibration (isotonic/Platt scaling on `val_thresh`) and PSI/PR-AUC drift monitoring.
3. Replace CSV/Parquet in-memory history with a low-latency feature store (Redis/Feast) guaranteeing point-in-time reads.
4. Add graph/device/IP/velocity features across shared merchants and devices.
5. Add analyst auth/RBAC, immutable append-only audit storage (Postgres), and bias/fairness audits across cardholder segments.
