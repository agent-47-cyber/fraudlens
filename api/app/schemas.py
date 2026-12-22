"""Strict Pydantic v2 request/response schemas for FraudLens API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class PastTransaction(BaseModel):
    unix_time: int = Field(..., ge=0)
    amt: float = Field(..., ge=0, le=1_000_000)


class ScoreRequest(BaseModel):
    """Input payload for scoring a single transaction (no card number/name/ID required)."""

    amt: float = Field(..., gt=0, le=1_000_000)
    trans_date_trans_time: str = Field(..., min_length=10, max_length=32)
    unix_time: int | None = Field(default=None, ge=0)
    dob: str = Field(..., min_length=8, max_length=32)
    category: str = Field(..., min_length=1, max_length=64)
    lat: float = Field(..., ge=-90, le=90)
    long: float = Field(..., ge=-180, le=180)
    merch_lat: float = Field(..., ge=-90, le=90)
    merch_long: float = Field(..., ge=-180, le=180)
    card_id: str | None = Field(default=None, max_length=64)
    past_txs: list[PastTransaction] | None = Field(default=None, max_length=5000)
    review_fee: float | None = Field(default=None, ge=0, le=10_000)


class ShapReason(BaseModel):
    feature: str
    value: Any
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]
    description: str


class ScoreResponse(BaseModel):
    risk_score: float
    threshold: float
    decision: Literal["flag", "approve"]
    champion_model: str
    features: dict[str, Any]
    top_reasons: list[ShapReason]
    simulated_data_notice: str


class InvestigateRequest(BaseModel):
    case_id: str = Field(..., min_length=1, max_length=64)
    mode: Literal["live", "saved", "template"] | None = None


class AgentStep(BaseModel):
    tool: str
    status: Literal["ok", "error"]
    source: Literal["model", "system"] = "model"
    note: str | None = None
    summary: str
    result: dict[str, Any]


class InvestigationReport(BaseModel):
    summary: str
    evidence_for_fraud: list[str]
    evidence_against: list[str]
    recommendation: str


class InvestigateResponse(BaseModel):
    case_id: str
    risk_score: float
    threshold: float
    decision: Literal["flag", "approve"]
    mode_used: Literal["live", "saved", "template"]
    source_label: str
    model_name: str | None = None
    generated_at: str | None = None
    fallback: bool = False
    numeric_check_passed: bool = True
    retries_used: int = 0
    human_decision_required: bool = True
    tools_called_by_model: list[str] = Field(default_factory=list)
    tools_added_by_system: list[str] = Field(default_factory=list)
    steps: list[AgentStep]
    report: InvestigationReport
    simulated_data_notice: str


class DecisionRequest(BaseModel):
    action: Literal["approve", "block"]
    analyst: str = Field(default="analyst", min_length=1, max_length=64)
    note: str = Field(default="", max_length=500)

    @field_validator("analyst")
    @classmethod
    def strip_analyst(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("analyst cannot be blank")
        return s


class AuditEntry(BaseModel):
    id: int
    case_id: str
    action: Literal["approve", "block"]
    analyst: str
    note: str
    model_score: float
    created_at: str
