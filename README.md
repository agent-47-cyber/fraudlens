# FraudLens

**Explainable credit card fraud detection on 1.85M simulated transactions, pairing chronological XGBoost + TreeSHAP with a tool-verified self-hosted open model (`Qwen3 8B`) investigator.**

**[Model Card](MODEL_CARD.md)** · **License:** [MIT](LICENSE)

![FraudLens Case Page — TX-0001956 Risk Score, TreeSHAP Feature Contributions, and Cardholder-to-Merchant Map](docs/case-page.png)

> **Simulated Data Disclosure:** FraudLens is trained and evaluated on the **Sparkov simulated credit card transaction dataset** (Kaggle: `kartik2112/fraud-detection`). Every cardholder, merchant, coordinate, and fraud label is **synthetic** (for portfolio and educational use only — never for real financial decisions). Sparkov prepends a literal `fraud_` prefix to every merchant string (both legitimate and fraudulent rows); FraudLens strips that prefix for display only, and `merchant` is in `FORBIDDEN_COLUMNS` and is never a model input.

---

## Key Results (Held-Out `fraudTest.csv` — 555,719 Simulated Rows, Evaluated Once)

- **`0.9099` Test PR-AUC & `80.47%` Recall @ 90% Precision** — `XGBoost + SMOTENC` outperformed baseline `XGBoost` (`0.9049` PR-AUC, `78.74%` R@90%P) and `Logistic Regression` (`0.1281` PR-AUC, `0.00%` R@90%P) under a strict out-of-time split. **Validation PR-AUC picked the champion model (`0.9458` vs `0.9400`); business cost picked each model's decision threshold; both used validation data, never test data.**
- **`$43,364.61` Total Test Cost (`$6,732` saved vs baseline XGBoost, `$181,399` vs LogReg)** — Locking the validation cost-optimal **`0.0691` threshold** (`missed fraud = transaction amount`, `false alarm = $15 review fee`) caught `1,976 / 2,145` test frauds (`92.12%` recall) with `1,603` false alarms across `555,719` transactions.
- **Tool-Verified Self-Hosted Open Model (`Qwen3 8B`) Investigator** — Calls 3 live tools (`card_history`, `shap_reasons`, `similar_cases`) and enforces code-level checks on every number, merchant category name, SHAP direction, contradiction, and `X of 5` similar-case count before a human analyst clicks **Approve** or **Block**.

---

## The Bug I Found (Biased `similar_cases` Base Rate: `28.46%` → `0.59%`)

During review of the AI investigator's `similar_cases()` tool, I found that about 1 in 4 normal payments showed at least one fraud match (sometimes reporting *"2 of 5 similar training cases were fraud"* on routine purchases).

The k-NN matching code itself was clean (standardized numeric features + category only, never using `is_fraud` or `risk_score`, drawn strictly from the 80% training split). **The bug was in how the lookup pool `artifacts/similar_cases.parquet` was sampled in commit `4accf1c`:** to keep the Parquet artifact compact, I had kept **all `5,968` training frauds** alongside only **`15,000` random legitimate rows** — inflating the pool's fraud base rate to **`28.46%`** (~49× higher than the real `0.58%` training fraud rate).

Rebuilding `similar_cases.parquet` as an **unbiased uniform random sample of `100,000` training rows** (`99,414` legit + `586` fraud = **`0.59%` fraud**) cut normal payments showing a fraud match from 460 to 15 of 1,800. Trade-off: frauds with 3+ matches also fell from 166 to 79 of 200, so this tool is supporting evidence, not a detector.

| Held-Out `test_replay.parquet` Audit (`k = 5`) | Before (`4accf1c`) | After (`HEAD`) |
| --- | ---: | ---: |
| Training pool size (`train` split only) | `20,968` rows | `100,000` rows |
| Pool fraud count (fraud base rate) | `5,968` (**`28.46%`**) | `586` (**`0.59%`**) |
| **1,800 legit test rows** with `≥ 1` fraud in top-5 similar cases | **`460` (`25.56%`)** | **`15` (`0.83%`)** |
| **200 fraud test rows** with `≥ 3` frauds in top-5 similar cases | **`166` (`83.00%`)** | **`79` (`39.50%`)** |

Reproduce this exact before/after audit locally in under a minute (reads `4accf1c:artifacts/similar_cases.parquet` directly from git):

```powershell
.\.venv\Scripts\python.exe -m ml.compare_similar_cases_bug
```

> **Second agent bug caught in the same audit:** An early system-prompt formatting example contained the real numbers of hero case `TX-0001956` (`$931.82`, `16.37x`, `$56.91`), and checking numbers alone missed a wrong category label (`entertainment` reported as `online shopping` on `TX-0000276`). I replaced prompt examples with `<amount>`/`<category>` placeholders, added `verify_report_words` (category, SHAP direction, mandatory `X of 5` similar-case disclosure, and contradiction checks), and switched `GET /investigate/{case_id}/stream` to emit tool steps only as `Qwen3 8B` actually calls them.

![FraudLens AI Investigator — Live Self-Hosted Qwen3 8B Report & What-If Simulator](docs/ai-investigator.png)

---

## Architecture & API Endpoints

```mermaid
flowchart LR
  subgraph Colab["Training (Google Colab T4 + High RAM)"]
    K["kagglehub<br/>kartik2112/fraud-detection"] --> TP["ml/train_pipeline.py<br/>imports shared/features.py"]
    TP --> AR["artifacts/<br/>model.json, metrics.json,<br/>threshold.json, parquets"]
  end

  subgraph API["FastAPI Backend (Docker, CPU-ready)"]
    AR --> SC["api/app/scoring.py<br/>XGBoost + pred_contribs SHAP"]
    SF["shared/features.py"] --> SC
    SC --> AG["api/app/investigator.py<br/>3 tools + numeric & word verifiers"]
    AG <--> OL["Self-hosted open model<br/>Qwen3 8B (Ollama, num_ctx=8192)"]
    SC --> AU["api/app/audit.py<br/>SQLite Audit Log"]
  end

  subgraph Web["Next.js + TypeScript + Tailwind (Vercel)"]
    UI1["/ Live Feed & 45s Demo"]
    UI2["/cases/[id] SHAP, Map, What-If, Agent"]
    UI3["/model Metrics, 201-pt PR Curve & Cost Slider"]
  end

  API <-->|"REST + SSE"| Web
```

| Method & Path | Response | Purpose |
| --- | --- | --- |
| `POST /score` | JSON | Compute strictly prior causal features, XGBoost risk score, decision, and top-5 `pred_contribs` SHAP reasons |
| `GET /stream` | SSE | Chronological replay of held-out `test_replay.parquet` (`?mode=replay` or `?mode=demo`) |
| `GET /cases` / `GET /cases/{case_id}` | JSON | List feed cases or fetch full case detail (SHAP, coordinates, strictly prior card timeline, audit log) |
| `POST /investigate` | JSON | Run tool-calling investigation (`live`, `saved`, or `template`) and return verified `InvestigateResponse` |
| `GET /investigate/{case_id}/stream` | SSE | Stream real-time `event: step` frames as tools run, followed by `event: report` |
| `POST /cases/{case_id}/decision` | JSON | Record human **Approve** or **Block** decision (SQLite locally; isolated per tab when `PUBLIC_DEMO=true`) |
| `GET /audit` | JSON | List recorded human decisions (`[]` when `PUBLIC_DEMO=true`) |
| `GET /model/metrics` | JSON | Return validation/test metrics, 201-point PR curves, global SHAP importance, and review-fee cost curves |
| `GET /health` | JSON | Health check, champion model, threshold, `llm_mode`, `public_demo`, and saved-report count |

---

## Full Model Evaluation (Sparkov Simulated Data)

**Chronological splits (zero overlap, zero random shuffling):**
- `train` (first 80% of `fraudTrain.csv`): `1,037,340` rows (`0.5753%` fraud)
- `val_early` (next 10% of `fraudTrain.csv`, early stopping): `129,667` rows (`0.5445%` fraud)
- `val_thresh` (last 10% of `fraudTrain.csv`, model selection by PR-AUC + threshold selection by dollar cost): `129,668` rows (`0.6416%` fraud)
- `test` (`fraudTest.csv`, evaluated **once**): `555,719` rows (`0.3860%` fraud)

**Leakage audit:** **PASSED** — zero forbidden columns (`cc_num`, `first`, `last`, `trans_num`, `merchant` blocked), monotonic split timestamps, validation PR-AUC `0.945755` (`suspicious_near_perfect: false`).

### Held-Out Test Set (`fraudTest.csv`, 555,719 rows, locked validation thresholds, review fee `$15`)

| Model | PR-AUC | Recall @ 90% Prec | ROC-AUC | Locked Thr | Confusion Matrix (`TN / FP / FN / TP`) | Missed Fraud | False Alarm | Total Cost |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Logistic Regression | `0.1281` | `0.0000` | `0.9194` | `0.7456` | `541,892 / 11,682 / 626 / 1,519` | `$49,533.66` | `$175,230.00` | `$224,763.66` |
| XGBoost (`scale_pos_weight`) | `0.9049` | `0.7874` | `0.9982` | `0.5271` | `551,976 / 1,598 / 171 / 1,974` | `$26,126.98` | `$23,970.00` | `$50,096.98` |
| **XGBoost + SMOTENC (champion)** | **`0.9099`** | **`0.8047`** | **`0.9973`** | **`0.0691`** | `551,971 / 1,603 / 169 / 1,976` | **`$19,319.61`** | `$24,045.00` | **`$43,364.61`** |

### Validation Set (`val_thresh`, 129,668 rows, review fee `$15`)

| Model | PR-AUC | Recall @ 90% Prec | Optimal Thr | Confusion Matrix (`TN / FP / FN / TP`) | Missed Fraud | False Alarm | Total Cost |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Logistic Regression | `0.2097` | `0.0000` | `0.7456` | `126,421 / 2,415 / 224 / 608` | `$17,795.29` | `$36,225.00` | `$54,020.29` |
| XGBoost (`scale_pos_weight`) | `0.9400` | `0.8389` | `0.5271` | `128,406 / 430 / 48 / 784` | `$8,665.84` | `$6,450.00` | `$15,115.84` |
| **XGBoost + SMOTENC** | **`0.9458`** | **`0.8834`** | **`0.0691`** | `128,438 / 398 / 44 / 788` | `$4,985.50` | `$5,970.00` | **`$10,955.50`** |

**Global SHAP importance (`mean |pred_contribs|` on 10k test sample):**
`amt` (`2.951`) · `category` (`1.413`) · `hour` (`1.106`) · `day_of_week` (`1.022`) · `tx_count_24h` (`0.811`) · `amt_vs_past_avg` (`0.788`) · `secs_since_last_tx` (`0.706`) · `age` (`0.380`) · `tx_count_1h` (`0.127`) · `distance_km` (`0.119`)

**Colab-to-Windows parity:** Re-scoring `test_replay.parquet` on Windows with pinned `xgboost==2.1.4` matched Colab probabilities within **`1.19e-07`**.

---

## Limitations & Honest Weaknesses

1. **Simulated data:** Sparkov generates cleaner fraud patterns (strong amount, category, and late-hour separation) than real bank traffic; production PR-AUC is typically lower and drifts faster.
2. **Probability calibration (`SMOTENC` score inflation):** `SMOTENC` oversamples training fraud from `0.58%` to `~9.1%` (`sampling_strategy=0.1`), which **inflates** raw predicted scores above the true `0.58%` base rate (though far less aggressively than baseline `XGBoost`'s `scale_pos_weight ≈ 167`, which inflates scores toward an ~50% prior and thus lands on a `0.5271` threshold). Because missing a `$300–$1,000` fraud costs far more than a `$15` review fee, locking the cost-optimal threshold (`0.0691`) on **unresampled** `val_thresh` aligns decisions to real dollar loss — so raw scores should be read relative to the threshold rather than as calibrated posterior probabilities.
3. **No graph or device signals:** Real card fraud engines also incorporate merchant compromise rings, IP/device fingerprints, AVS/CVV checks, and cross-card velocity.
4. **Compact deploy replay:** `artifacts/card_history_replay.parquet` stores the latest 40 transactions per replay card (`1.31 MB`) for lightweight Docker deploys, while the full `1.85M`-row `card_history.parquet` (`65.7 MB`) stays local and gitignored.

---

## Quickstart (Windows — One Command)

```powershell
# Starts FastAPI (:8000) + Next.js (:3000)
# Uses LLM_MODE=live if Ollama responds on :11434, else LLM_MODE=saved
.\start.ps1
```

Or double-click `start.bat`.

- **Live Feed & 45s Demo:** http://localhost:3000
- **Model Evaluation & Cost Slider:** http://localhost:3000/model
- **FastAPI Docs:** http://localhost:8000/docs

### Run Tests & Similar-Cases Bug Audit

```powershell
.\.venv\Scripts\python.exe -m pytest -v ml/tests/ api/tests/
.\.venv\Scripts\python.exe -m ml.compare_similar_cases_bug
cd web
npm run build
```

### Regenerate Saved Investigator Reports (Self-Hosted Open Model `Qwen3 8B`)

```powershell
.\.venv\Scripts\python.exe -m ml.generate_saved_reports --base-url http://localhost:11434 --model qwen3:8b
```

---

## Public Demo & Deployment

Public deployments run with **`LLM_MODE=saved`** and **`PUBLIC_DEMO=true`**:
- Pre-verified `Qwen3 8B` reports are labelled `"Generated earlier by self-hosted open model (Qwen3 8B)"`; other cases use `"Generated from SHAP template"`.
- Free-text analyst/note inputs are disabled on both UI and API, and **Approve / Block** decisions stay isolated to each visitor's own browser tab (`sessionStorage`), never exposing one visitor's decisions to another.

### 1. API (Free CPU Docker Host — Render / Railway / Fly.io)
Build from the repository root with [api/Dockerfile](api/Dockerfile) (`LLM_MODE=saved`, `PUBLIC_DEMO=true`, and `LLM_MODEL=qwen3:8b` are pre-set):

```bash
docker build -f api/Dockerfile -t fraudlens-api .
docker run -p 8000:8000 -e LLM_MODE=saved -e PUBLIC_DEMO=true fraudlens-api
```

Set `CORS_ORIGINS=https://<your-vercel-app>.vercel.app` in your host's environment settings. Never commit `.env` or temporary tunnel URLs.

### 2. Web Dashboard (Vercel)
- Import `agent-47-cyber/fraudlens` on Vercel with **Root Directory** set to `web`.
- Set `NEXT_PUBLIC_API_URL` to your deployed FastAPI HTTPS URL and deploy (`web/vercel.json` is preconfigured).

---

## Documentation, Dataset Credit & License

- [MODEL_CARD.md](MODEL_CARD.md) — intended use, simulated data disclosure, calibration & known weaknesses
- [ml/train_fraudlens_colab.ipynb](ml/train_fraudlens_colab.ipynb) — reproducible Google Colab T4 + High RAM training notebook
- **Dataset Credit:** Synthetic transaction data from [Kartik Shenoy — Credit Card Transactions Fraud Detection Dataset (`kartik2112/fraud-detection`)](https://www.kaggle.com/datasets/kartik2112/fraud-detection), generated with [Brandon Harris's Sparkov Data Generation](https://github.com/namebrandon/Sparkov_Data_Generation) tool.
- **Code License:** Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Yatin Khandelwal`).
