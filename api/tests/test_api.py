"""Comprehensive Phase 2 FastAPI + Ollama investigator tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app.config import Settings
from api.app.investigator import strip_thinking, verify_report_numbers
from api.app.main import create_app


@pytest.fixture()
def client_ctx(tmp_path: Path):
    cfg = Settings(
        llm_mode="template",
        llm_base_url="http://localhost:11434",
        llm_model="qwen3:14b",
        llm_num_ctx=8192,
        llm_timeout_seconds=5.0,
        review_fee=15.0,
        artifacts_dir=Path("artifacts"),
        audit_db_path=tmp_path / "test_audit.db",
        investigate_rate_limit=5,
        investigate_rate_window_seconds=60,
        cors_origins=("http://localhost:3000",),
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        yield client, app, cfg


def test_health_and_metrics_and_latency_header(client_ctx):
    client, _, _ = client_ctx
    r = client.get("/health")
    assert r.status_code == 200
    assert "X-Latency-Ms" in r.headers
    body = r.json()
    assert body["status"] == "ok"
    assert body["champion_model"] == "xgboost_smotenc"
    assert "simulated" in body["simulated_data_notice"].lower()

    rm = client.get("/model/metrics")
    assert rm.status_code == 200
    m = rm.json()
    assert set(m["test"].keys()) == {"logistic_regression", "xgboost", "xgboost_smotenc"}
    assert m["leakage_audit"]["monotonic_split_boundaries"] is True


def test_score_returns_valid_shap_reasons_and_validates_inputs(client_ctx):
    client, _, _ = client_ctx
    payload = {
        "amt": 890.50,
        "trans_date_trans_time": "2020-08-15 02:15:00",
        "unix_time": 1597457700,
        "dob": "1988-03-10",
        "category": "shopping_net",
        "lat": 37.7749,
        "long": -122.4194,
        "merch_lat": 40.7128,
        "merch_long": -74.0060,
        "past_txs": [
            {"unix_time": 1597454000, "amt": 25.0},
            {"unix_time": 1597455000, "amt": 35.0},
        ],
    }
    r = client.post("/score", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert 0.0 <= data["risk_score"] <= 1.0
    assert data["decision"] in {"flag", "approve"}
    assert len(data["top_reasons"]) == 5
    for reason in data["top_reasons"]:
        assert reason["direction"] in {"increases_risk", "decreases_risk"}
        assert len(reason["description"]) > 10

    # Invalid negative amount rejected (422)
    bad = {**payload, "amt": -50.0}
    assert client.post("/score", json=bad).status_code == 422


def test_stream_replays_in_chronological_order_and_demo_mode(client_ctx):
    client, _, _ = client_ctx
    with client.stream("GET", "/stream?mode=replay&limit=10&delay=0") as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                obj = json.loads(line[6:])
                if "unix_time" in obj:
                    events.append(obj)
    assert len(events) == 10
    times = [e["unix_time"] for e in events]
    assert times == sorted(times)

    with client.stream("GET", "/stream?mode=demo&delay=0") as resp:
        assert resp.status_code == 200
        demo_steps = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                obj = json.loads(line[6:])
                if "demo_step" in obj:
                    demo_steps.append(obj["demo_step"])
    assert demo_steps == ["normal_payment", "flagged_fraud"]


def test_human_decision_and_sqlite_audit_log(client_ctx):
    client, _, _ = client_ctx
    cases = client.get("/cases?limit=5").json()
    cid = cases["demo_ids"]["fraud_case_id"]

    r = client.post(
        f"/cases/{cid}/decision",
        json={"action": "block", "analyst": "yatin", "note": "Confirmed high risk"},
    )
    assert r.status_code == 200
    entry = r.json()
    assert entry["action"] == "block"
    assert entry["case_id"] == cid

    audit = client.get(f"/audit?case_id={cid}").json()["entries"]
    assert len(audit) == 1
    assert audit[0]["analyst"] == "yatin"

    # Invalid action rejected
    assert client.post(f"/cases/{cid}/decision", json={"action": "ignore"}).status_code == 422


def test_investigate_template_and_saved_modes(client_ctx, tmp_path: Path):
    client, app, _ = client_ctx
    cid = client.get("/cases?limit=5").json()["demo_ids"]["fraud_case_id"]

    r_tpl = client.post("/investigate", json={"case_id": cid, "mode": "template"})
    assert r_tpl.status_code == 200
    body = r_tpl.json()
    assert body["mode_used"] == "template"
    assert body["source_label"] == "Generated from SHAP template"
    assert body["human_decision_required"] is True
    assert len(body["steps"]) == 3
    assert [s["tool"] for s in body["steps"]] == ["card_history", "shap_reasons", "similar_cases"]
    assert body["numeric_check_passed"] is True

    # Saved mode with no saved report falls back to labelled SHAP template
    r_saved_miss = client.post("/investigate", json={"case_id": cid, "mode": "saved"})
    assert r_saved_miss.status_code == 200
    assert r_saved_miss.json()["source_label"] == "Generated from SHAP template"
    assert r_saved_miss.json()["fallback"] is True

    # Saved mode WITH a saved Qwen report returns exact "Generated earlier by Qwen3 14B" label
    saved_dir = tmp_path / "artifacts_with_saved"
    saved_dir.mkdir()
    for p in Path("artifacts").iterdir():
        if p.is_file() and p.name != "saved_reports.json":
            (saved_dir / p.name).write_bytes(p.read_bytes())
    (saved_dir / "saved_reports.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-22T15:00:00Z",
                "model_name": "qwen3:14b",
                "cases": {
                    cid: {
                        "model_name": "qwen3:14b",
                        "generated_at": "2026-12-22T15:00:00Z",
                        "report": body["report"],
                        "steps": body["steps"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    saved_cfg = Settings(
        llm_mode="saved",
        artifacts_dir=saved_dir,
        audit_db_path=tmp_path / "saved_audit.db",
    )
    with TestClient(create_app(saved_cfg)) as sc:
        rs = sc.post("/investigate", json={"case_id": cid})
        assert rs.status_code == 200
        assert rs.json()["source_label"] == "Generated earlier by Qwen3 14B"
        assert rs.json()["fallback"] is False


def test_strip_thinking_and_numeric_verifier():
    raw = "<think>secret reasoning 999</think>\n{\"summary\": \"ok\"}"
    assert strip_thinking(raw) == '{"summary": "ok"}'

    tools = {"shap_reasons": {"amt": 250.5, "risk_score": 0.85}}
    ok, miss = verify_report_numbers(
        {"summary": "Amount $250.50 scored 85% risk.", "evidence": [], "recommendation": "Review."},
        tools,
    )
    assert ok and miss == []

    bad_ok, bad_miss = verify_report_numbers(
        {"summary": "Amount $999.99 scored 85% risk.", "evidence": [], "recommendation": "Review."},
        tools,
    )
    assert not bad_ok and 999.99 in bad_miss


def test_live_ollama_tool_calling_retry_and_fallback(client_ctx):
    client, app, _ = client_ctx
    cid = client.get("/cases?limit=5").json()["demo_ids"]["fraud_case_id"]
    case = app.state.engine.get_case(cid)
    real_amt = f"{case['amt']:,.2f}"
    real_score = f"{case['risk_score']:.4f}"

    # 1. Native tool call -> mismatch on attempt 1 (hallucinated 9876.54) -> clean retry succeeds!
    responses_retry_ok = [
        {
            "message": {
                "thinking": "HIDDEN_THOUGHT_MUST_NOT_LEAK",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "card_history", "arguments": {}}},
                    {"function": {"name": "shap_reasons", "arguments": {}}},
                    {"function": {"name": "similar_cases", "arguments": {}}},
                ],
            }
        },
        {
            "message": {
                "thinking": "MORE_HIDDEN_THOUGHT",
                "content": (
                    "<think>never show</think>"
                    + json.dumps(
                        {
                            "summary": "Amount was $9,876.54 (hallucinated).",
                            "evidence": ["Flagged."],
                            "recommendation": "Review.",
                        }
                    )
                ),
            }
        },
        {
            "message": {
                "content": json.dumps(
                    {
                        "summary": f"Transaction for ${real_amt} scored {real_score}.",
                        "evidence": [f"Model score {real_score} exceeded threshold."],
                        "recommendation": "Hold for human review before clearing.",
                    }
                )
            }
        },
    ]

    with patch("api.app.investigator._call_ollama_chat", side_effect=responses_retry_ok):
        r1 = client.post("/investigate", json={"case_id": cid, "mode": "live"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["fallback"] is False
    assert d1["retries_used"] == 1
    assert d1["numeric_check_passed"] is True
    assert d1["risk_score"] == case["risk_score"]  # LLM never changes score
    assert "HIDDEN_THOUGHT" not in json.dumps(d1)
    assert "never show" not in json.dumps(d1)

    # 2. Ollama unreachable -> falls back cleanly to SHAP template
    with patch("api.app.investigator._call_ollama_chat", side_effect=httpx.ConnectError("offline")):
        r2 = client.post("/investigate", json={"case_id": cid, "mode": "live"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["fallback"] is True
    assert "template" in d2["source_label"].lower()


def test_investigate_rate_limit_returns_429(client_ctx):
    client, _, cfg = client_ctx
    cid = client.get("/cases?limit=5").json()["demo_ids"]["normal_case_id"]
    statuses = [
        client.post("/investigate", json={"case_id": cid, "mode": "template"}).status_code
        for _ in range(cfg.investigate_rate_limit + 2)
    ]
    assert statuses[: cfg.investigate_rate_limit] == [200] * cfg.investigate_rate_limit
    assert 429 in statuses[cfg.investigate_rate_limit :]


def test_investigate_stream_emits_steps_then_report(client_ctx):
    client, _, _ = client_ctx
    cid = client.get("/cases?limit=5").json()["demo_ids"]["fraud_case_id"]
    with client.stream("GET", f"/investigate/{cid}/stream?mode=template") as resp:
        assert resp.status_code == 200
        events = []
        current_event = None
        for line in resp.iter_lines():
            if line.startswith("event: "):
                current_event = line[7:].strip()
            elif line.startswith("data: ") and current_event:
                events.append((current_event, json.loads(line[6:])))
                current_event = None
    event_names = [e[0] for e in events]
    assert event_names == ["step", "step", "step", "report"]
    assert [e[1]["tool"] for e in events[:3]] == ["card_history", "shap_reasons", "similar_cases"]
    assert events[3][1]["human_decision_required"] is True
