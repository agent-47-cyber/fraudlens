"""FraudLens FastAPI application — scoring, SHAP, SSE replay, Ollama agent & audit log."""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from shared.features import SIMULATED_DATA_NOTICE

from .audit import AuditStore
from .config import Settings, get_settings
from .investigator import investigate_case, investigate_case_stream, load_saved_reports
from .schemas import (
    AuditEntry,
    DecisionRequest,
    InvestigateRequest,
    InvestigateResponse,
    ScoreRequest,
    ScoreResponse,
)
from .scoring import ScoringEngine
from .stream import stream_transactions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("fraudlens.api")


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            return True


def create_app(settings_override: Settings | None = None) -> FastAPI:
    cfg = settings_override or get_settings()

    app = FastAPI(
        title="FraudLens API",
        version="1.0.0",
        description=(
            "Explainable credit card fraud detection API with XGBoost pred_contribs SHAP, "
            "Ollama tool-calling investigator, and human audit log. "
            + SIMULATED_DATA_NOTICE
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    engine = ScoringEngine(cfg.artifacts_dir)
    audit_store = AuditStore(cfg.audit_db_path)
    limiter = SlidingWindowRateLimiter(cfg.investigate_rate_limit, cfg.investigate_rate_window_seconds)

    app.state.settings = cfg
    app.state.engine = engine
    app.state.audit_store = audit_store
    app.state.rate_limiter = limiter

    @app.middleware("http")
    async def log_latency(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Latency-Ms"] = f"{elapsed_ms:.2f}"
        logger.info("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        saved = load_saved_reports(cfg.artifacts_dir)
        return {
            "status": "ok",
            "champion_model": engine.champion_model,
            "default_threshold": engine.default_threshold,
            "llm_mode": cfg.llm_mode,
            "llm_model": cfg.llm_model,
            "public_demo": cfg.public_demo,
            "saved_reports_count": len(saved.get("cases") or {}),
            "simulated_data_notice": SIMULATED_DATA_NOTICE,
        }

    @app.post("/score", response_model=ScoreResponse)
    def score(payload: ScoreRequest) -> dict[str, Any]:
        tx_dict = payload.model_dump()
        past_list = None
        if payload.past_txs is not None:
            past_list = [p.model_dump() for p in payload.past_txs]
        try:
            result = engine.score_transaction(tx_dict, past_txs=past_list, review_fee=payload.review_fee)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Scoring failed: {exc}") from exc
        return {
            "risk_score": result["risk_score"],
            "threshold": result["threshold"],
            "decision": result["decision"],
            "champion_model": result["champion_model"],
            "features": result["features"],
            "top_reasons": result["top_reasons"],
            "simulated_data_notice": result["simulated_data_notice"],
        }

    @app.get("/stream")
    async def stream(
        mode: str = Query(default="replay", pattern="^(replay|demo)$"),
        limit: int = Query(default=40, ge=1, le=200),
        delay: float = Query(default=0.4, ge=0.0, le=5.0),
    ) -> StreamingResponse:
        return StreamingResponse(
            stream_transactions(engine, mode=mode, limit=limit, delay_seconds=delay),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/cases")
    def list_cases(
        limit: int = Query(default=60, ge=1, le=500),
        flagged_only: bool = Query(default=False),
    ) -> dict[str, Any]:
        items = engine.list_cases(limit=limit, flagged_only=flagged_only)
        return {
            "cases": items,
            "demo_ids": engine.get_demo_case_ids(),
            "simulated_data_notice": SIMULATED_DATA_NOTICE,
        }

    @app.get("/cases/{case_id}")
    def get_case_detail(case_id: str) -> dict[str, Any]:
        case = engine.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
        case["public_demo"] = cfg.public_demo
        case["audit_history"] = (
            [] if cfg.public_demo else audit_store.list_decisions(case_id=case_id, limit=25)
        )
        case["simulated_data_notice"] = SIMULATED_DATA_NOTICE
        return case

    @app.post("/investigate", response_model=InvestigateResponse)
    def investigate(payload: InvestigateRequest, request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.allow(client_ip):
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        f"Rate limit exceeded: max {cfg.investigate_rate_limit} investigations "
                        f"per {cfg.investigate_rate_window_seconds}s."
                    )
                },
            )
        try:
            return investigate_case(engine, cfg, payload.case_id, requested_mode=payload.mode)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/investigate/{case_id}/stream")
    async def investigate_stream(
        case_id: str,
        request: Request,
        mode: str | None = Query(default=None, pattern="^(live|saved|template)$"),
    ):
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.allow(client_ip):
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        f"Rate limit exceeded: max {cfg.investigate_rate_limit} investigations "
                        f"per {cfg.investigate_rate_window_seconds}s."
                    )
                },
            )
        if engine.get_case(case_id) is None:
            raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")
        return StreamingResponse(
            investigate_case_stream(engine, cfg, case_id, requested_mode=mode),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/cases/{case_id}/decision", response_model=AuditEntry)
    def decide_case(case_id: str, payload: DecisionRequest) -> dict[str, Any]:
        case = engine.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
        if cfg.public_demo:
            return {
                "id": 0,
                "case_id": case_id,
                "action": payload.action,
                "analyst": "demo-visitor",
                "note": "",
                "model_score": float(case["risk_score"]),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        return audit_store.record_decision(
            case_id=case_id,
            action=payload.action,
            analyst=payload.analyst,
            note=payload.note,
            model_score=case["risk_score"],
        )

    @app.get("/audit")
    def get_audit(
        case_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        if cfg.public_demo:
            return {"entries": []}
        return {"entries": audit_store.list_decisions(case_id=case_id, limit=limit)}

    @app.get("/model/metrics")
    def get_model_metrics() -> dict[str, Any]:
        return {
            **engine.metrics_meta,
            "thresholds": engine.threshold_meta,
        }

    return app


app = create_app()
