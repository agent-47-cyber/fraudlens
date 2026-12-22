# FraudLens

**Explainable credit card fraud detection with a grounded self-hosted open model (Qwen3 8B) investigator.**

> **Simulated Data Disclosure:** FraudLens is trained and evaluated on the **Sparkov simulated credit card transaction dataset** (Kaggle: `kartik2112/fraud-detection`). All transactions, merchants, cardholders, and fraud labels are **synthetic**. This project is built for portfolio, educational, and interview purposes only — never for real financial decisions. The Sparkov dataset adds a literal `fraud_` prefix to every merchant name (both legitimate and fraudulent rows); FraudLens strips this prefix for display only, and `merchant` is in `FORBIDDEN_COLUMNS` and is never a model input.

---

## Problem

Imbalanced fraud detection systems fail in three ways:
1. **Leakage & fake accuracy:** Random splits, future-looking aggregations, and raw accuracy (`>99.5%` by predicting "not fraud" everywhere) hide real-world failure.
2. **Wrong optimization target:** F1 or `0.50` thresholds ignore asymmetric dollar loss — missing a `$900` fraud costs far more than a `$15` analyst review.
3. **Opaque alerts & hallucinated LLM narratives:** Analysts need exact feature attributions (`pred_contribs` SHAP) and tool-grounded summaries where every number is verified before a human decides **Approve** or **Block**.

FraudLens solves all three with a single shared feature module (`shared/features.py`), strict chronological training on Google Colab (T4 + 50 GB RAM), a Dockerized FastAPI scoring + self-hosted open model (Qwen3 8B) agent backend, and a calm dark Next.js analyst console.

---

## Architecture

```mermaid
flowchart LR
  subgraph Colab["Training (Google Colab T4 + High RAM)"]
    K["kagglehub<br/>kartik2112/fraud-detection"] --> TP["ml/train_pipeline.py<br/>imports shared/features.py"]
    TP --> AR["artifacts/<br/>model.json, metrics.json,<br/>threshold.json, parquets"]
  end

  subgraph API["FastAPI Backend (Docker, CPU-ready)"]
    AR --> SC["api/app/scoring.py<br/>XGBoost + pred_contribs SHAP"]
    SF["shared/features.py"] --> SC
    SC --> AG["api/app/investigator.py<br/>3 tools + numeric verifier"]
    AG <--> OL["Self-hosted open model<br/>Qwen3 8B (Ollama, num_ctx=8192)"]
    SC --> AU["api/app/audit.py<br/>SQLite Audit Log"]
  end

  subgraph Web["Next.js + TypeScript + Tailwind (Vercel)"]
    UI1["/ Live Feed & 45s Demo"]
    UI2["/cases/[id] SHAP, Map, What-If, Agent"]
    UI3["/model Metrics & Cost Slider"]
  end

  API <-->|"REST + SSE"| Web
```

---

## Real Results (Sparkov Simulated Data)

**Chronological splits (zero overlap, zero random shuffling):**
- `train` (first 80% of `fraudTrain.csv`): `1,037,340` rows (`0.5753%` fraud)
- `val_early` (next 10% of `fraudTrain.csv`, early stopping): `129,667` rows (`0.5445%` fraud)
- `val_thresh` (last 10% of `fraudTrain.csv`, cost threshold selection): `129,668` rows (`0.6416%` fraud)
- `test` (`fraudTest.csv`, evaluated **once**): `555,719` rows (`0.3860%` fraud)

**Leakage audit:** **PASSED** — zero forbidden columns (`cc_num`, `first`, `last`, `trans_num` blocked), monotonic split timestamps, validation PR-AUC `0.945755` (`suspicious_near_perfect: false`).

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
| XGBoost | `0.9400` | `0.8389` | `0.5271` | `128,406 / 430 / 48 / 784` | `$8,665.84` | `$6,450.00` | `$15,115.84` |
| **XGBoost + SMOTENC** | **`0.9458`** | **`0.8834`** | **`0.0691`** | `128,438 / 398 / 44 / 788` | `$4,985.50` | `$5,970.00` | **`$10,955.50`** |

**Global SHAP importance (`mean |pred_contribs|` on 10k test sample):**
`amt` (`2.951`) · `category` (`1.413`) · `hour` (`1.106`) · `day_of_week` (`1.022`) · `tx_count_24h` (`0.811`) · `amt_vs_past_avg` (`0.788`) · `secs_since_last_tx` (`0.706`) · `age` (`0.380`) · `tx_count_1h` (`0.127`) · `distance_km` (`0.119`)

**Colab-to-Windows parity:** Re-scoring `test_replay.parquet` locally on Windows with pinned `xgboost==2.1.4` matched Colab probabilities to **`1.19e-07`**.

---

## Limitations & Honest Weaknesses

1. **Simulated data:** Sparkov generates cleaner fraud patterns (e.g., strong amount/category/hour separation) than real bank traffic; real production PR-AUC is typically lower and drifts faster.
2. **Probability calibration:** SMOTENC oversamples training fraud to ~9.1% (`fraud / (fraud + legit)`), shifting raw probabilities downward/out of calibration relative to the base rate (`0.58%`). We compensate by selecting a **cost-optimal threshold (`0.0691`)** on unresampled `val_thresh`, so the score should be interpreted relative to the threshold — not as an exact calibrated fraud probability.
3. **No graph or device signals:** Real card fraud systems also rely on merchant compromise rings, IP/device fingerprints, AVS/CVV, and velocity across shared devices.
4. **Compact deploy replay:** `artifacts/card_history_replay.parquet` stores the latest 40 transactions per replay card (`1.31 MB`) for lightweight Docker deploys, while the full `1.85M`-row `card_history.parquet` (`65.7 MB`) is kept local and gitignored.

---

## Quickstart (Windows — One Command)

```powershell
# Starts FastAPI (:8000) + Next.js (:3000)
# Automatically uses LLM_MODE=live if Ollama responds on :11434, else LLM_MODE=saved
.\start.ps1
```

Or double-click `start.bat`.

- **Live Feed & 45s Demo:** http://localhost:3000
- **Model Evaluation & Cost Slider:** http://localhost:3000/model
- **FastAPI Docs:** http://localhost:8000/docs

### Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v ml/tests/ api/tests/
cd web && npm run build
```

### Generate Saved Qwen Reports (Self-hosted Open Model via Ollama)

```powershell
# Against a self-hosted open model (Qwen3 8B) Ollama endpoint
.\.venv\Scripts\python.exe -m ml.generate_saved_reports --base-url http://localhost:11434 --model qwen3:8b
```

Public deployments run with `LLM_MODE=saved`, labelling saved reports `"Generated earlier by self-hosted open model (Qwen3 8B)"` and unsaved cases `"Generated from SHAP template"`.

---

## Deployment Guide

### API (Free CPU Docker Host — Render / Railway / Fly.io)
- Build with [api/Dockerfile](file:///C:/dev/fraudlens/api/Dockerfile) from the repository root:
  ```bash
  docker build -f api/Dockerfile -t fraudlens-api .
  docker run -p 8000:8000 -e LLM_MODE=saved fraudlens-api
  ```
- Set environment variables from `.env.example` (`LLM_MODE=saved`, `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`). Never commit `.env` or temporary tunnel URLs.

### Web Dashboard (Vercel)
- Import `agent-47-cyber/fraudlens` on Vercel.
- Set **Root Directory** to `web`.
- Set `NEXT_PUBLIC_API_URL` to your deployed FastAPI HTTPS URL.
- Deploy — `web/vercel.json` is preconfigured for Next.js.

---

## 45-Second Demo Video Script

1. **`0:00 – 0:08`:** Open `http://localhost:3000`. Point out the persistent **Simulated Data** footer and click **45s Scripted Demo**.
2. **`0:08 – 0:18`:** Watch the real held-out normal payment (`TX-0000076`) arrive first, followed by the real flagged fraud (`TX-0001956`).
3. **`0:18 – 0:30`:** Click **Open Flagged Case** (`?demo=1`). Show the **SHAP diverging bar chart**, **cardholder-to-merchant map**, and the **AI Investigator** streaming `card_history()`, `shap_reasons()`, and `similar_cases()` live with verified numbers and hidden thinking text.
4. **`0:30 – 0:38`:** Drag the **What-If Simulator** amount/hour slider to show live re-scoring via `POST /score`.
5. **`0:38 – 0:45`:** Click **Block** (human makes the final call), jump to **Model** (`/model`), and flash the real `PR-AUC 0.9099` table and **interactive Review-Fee Cost Slider**.

---

## Documentation
- [MODEL_CARD.md](MODEL_CARD.md) — intended use, simulated data disclosure, calibration & known weaknesses
- [INTERVIEW.md](INTERVIEW.md) — 20 likely ML + full-stack interview questions & answers tied directly to this code
- [ml/train_fraudlens_colab.ipynb](ml/train_fraudlens_colab.ipynb) — reproducible Google Colab T4 + High RAM notebook
