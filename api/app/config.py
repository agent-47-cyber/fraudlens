"""Environment-driven configuration for FraudLens API (never hardcodes secrets/tunnels)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env", override=False)


def _parse_origins(raw: str) -> list[str]:
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["http://localhost:3000"]


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_mode: str = os.getenv("LLM_MODE", "live").strip().lower()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434").strip().rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "qwen3:8b").strip()
    llm_num_ctx: int = int(os.getenv("LLM_NUM_CTX", "8192"))
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "90.0"))
    review_fee: float = float(os.getenv("REVIEW_FEE", "15.0"))
    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", str(REPO_ROOT / "artifacts")))
    audit_db_path: Path = Path(os.getenv("AUDIT_DB_PATH", str(REPO_ROOT / "api" / "audit.db")))
    investigate_rate_limit: int = int(os.getenv("INVESTIGATE_RATE_LIMIT", "10"))
    investigate_rate_window_seconds: int = int(os.getenv("INVESTIGATE_RATE_WINDOW_SECONDS", "60"))
    cors_origins: tuple[str, ...] = tuple(_parse_origins(os.getenv("CORS_ORIGINS", "http://localhost:3000")))
    public_demo: bool = False


def get_settings() -> Settings:
    return Settings(
        llm_mode=os.getenv("LLM_MODE", "live").strip().lower(),
        llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", "qwen3:8b").strip(),
        llm_num_ctx=int(os.getenv("LLM_NUM_CTX", "8192")),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "90.0")),
        review_fee=float(os.getenv("REVIEW_FEE", "15.0")),
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", str(REPO_ROOT / "artifacts"))),
        audit_db_path=Path(os.getenv("AUDIT_DB_PATH", str(REPO_ROOT / "api" / "audit.db"))),
        investigate_rate_limit=int(os.getenv("INVESTIGATE_RATE_LIMIT", "10")),
        investigate_rate_window_seconds=int(os.getenv("INVESTIGATE_RATE_WINDOW_SECONDS", "60")),
        cors_origins=tuple(_parse_origins(os.getenv("CORS_ORIGINS", "http://localhost:3000"))),
        public_demo=_parse_bool(os.getenv("PUBLIC_DEMO", "false")),
    )
