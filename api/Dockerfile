FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    LLM_MODE=saved \
    PUBLIC_DEMO=true \
    LLM_BASE_URL=http://localhost:11434 \
    LLM_MODEL=qwen3:8b \
    ARTIFACTS_DIR=/app/artifacts \
    AUDIT_DB_PATH=/app/data/audit.db

WORKDIR /app

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r /app/api/requirements.txt

COPY shared/ /app/shared/
COPY api/app/ /app/api/app/
COPY artifacts/model.json /app/artifacts/model.json
COPY artifacts/features.json /app/artifacts/features.json
COPY artifacts/threshold.json /app/artifacts/threshold.json
COPY artifacts/metrics.json /app/artifacts/metrics.json
COPY artifacts/similar_cases.parquet /app/artifacts/similar_cases.parquet
COPY artifacts/test_replay.parquet /app/artifacts/test_replay.parquet
COPY artifacts/card_history_replay.parquet /app/artifacts/card_history_replay.parquet
COPY artifacts/saved_reports.json /app/artifacts/saved_reports.json

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
