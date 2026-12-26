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
from api.app.investigator import (
    ALL_TOOLS,
    INVESTIGATOR_SYSTEM_PROMPT,
    _run_single_tool,
    strip_thinking,
    verify_report_numbers,
    verify_report_words,
)
from api.app.main import create_app


@pytest.fixture()
def client_ctx(tmp_path: Path):
    cfg = Settings(
        llm_mode="template",
        llm_base_url="http://localhost:11434",
        llm_model="qwen3:8b",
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

    # Saved mode on an UNSAVED case falls back to labelled SHAP template
    all_cases = client.get("/cases?limit=100").json()["cases"]
    unsaved_cid = next(c["case_id"] for c in all_cases if c["case_id"] not in {"TX-0000076", "TX-0001956", "TX-0002650", "TX-0011666", "TX-0000264", "TX-0000276", "TX-0199122"})
    r_saved_miss = client.post("/investigate", json={"case_id": unsaved_cid, "mode": "saved"})
    assert r_saved_miss.status_code == 200
    assert r_saved_miss.json()["source_label"] == "Generated from SHAP template"
    assert r_saved_miss.json()["fallback"] is True

    # Saved mode WITH a saved Qwen report returns exact "self-hosted open model" label
    saved_dir = tmp_path / "artifacts_with_saved"
    saved_dir.mkdir()
    for p in Path("artifacts").iterdir():
        if p.is_file() and p.name != "saved_reports.json":
            (saved_dir / p.name).write_bytes(p.read_bytes())
    (saved_dir / "saved_reports.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-22T15:00:00Z",
                "model_name": "qwen3:8b",
                "cases": {
                    cid: {
                        "model_name": "qwen3:8b",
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
        assert rs.json()["source_label"] == "Generated earlier by self-hosted open model (Qwen3 8B)"
        assert rs.json()["fallback"] is False


def test_strip_thinking_and_numeric_verifier():
    raw = "<think>secret reasoning 999</think>\n{\"summary\": \"ok\"}"
    assert strip_thinking(raw) == '{"summary": "ok"}'

    tools = {"shap_reasons": {"amt": 74.52, "past_avg_amt": 96.05, "amount_vs_avg_ratio": 0.78, "risk_score": 0.85}}
    ok, miss = verify_report_numbers(
        {
            "summary": "This $74.52 purchase is 0.78x the $96.05 average (85% risk).",
            "evidence_for_fraud": [],
            "evidence_against": [],
            "recommendation": "Approve. Low risk. Final decision: human analyst.",
        },
        tools,
    )
    assert ok and miss == []

    bad_ok, bad_miss = verify_report_numbers(
        {
            "summary": "Amount $999.99 scored 85% risk.",
            "evidence_for_fraud": [],
            "evidence_against": [],
            "recommendation": "Approve. Low risk. Final decision: human analyst.",
        },
        tools,
    )
    assert not bad_ok and 999.99 in bad_miss


def test_live_ollama_tool_calling_retry_and_fallback(client_ctx):
    client, app, _ = client_ctx
    cid = client.get("/cases?limit=5").json()["demo_ids"]["fraud_case_id"]
    case = app.state.engine.get_case(cid)
    real_amt = f"{case['amt']:,.2f}"
    real_avg = f"{case['card_history']['past_avg_amt']:,.2f}"
    real_ratio = f"{case['card_history']['amount_vs_avg_ratio']:.2f}"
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
                            "evidence_for_fraud": ["Flagged."],
                            "evidence_against": ["None."],
                            "recommendation": "Block. Check card. Final decision: human analyst.",
                        }
                    )
                ),
            }
        },
        {
            "message": {
                "content": json.dumps(
                    {
                        "summary": f"This ${real_amt} online shopping transaction is {real_ratio}x the ${real_avg} card average.",
                        "evidence_for_fraud": [
                            f"Model score {real_score} exceeded threshold.",
                            "5 of 5 similar training cases were fraud.",
                        ],
                        "evidence_against": ["Day of week (Sunday) lowered fraud risk."],
                        "recommendation": "Block. Strong fraud signals warrant review. Final decision: human analyst.",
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
    assert d1["tools_called_by_model"] == ["card_history", "shap_reasons", "similar_cases"]
    assert d1["tools_added_by_system"] == []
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
    assert all(e[1]["source"] == "system" and e[1]["note"] == "added by system" for e in events[:3])
    assert events[3][1]["tools_called_by_model"] == []
    assert events[3][1]["tools_added_by_system"] == ["card_history", "shap_reasons", "similar_cases"]
    assert events[3][1]["human_decision_required"] is True


def test_system_prompt_contains_no_showcase_case_data():
    forbidden_literals = [
        "931.82",
        "56.91",
        "16.37",
        "967.86",
        "87.13",
        "864.37",
        "74.52",
        "790.54",
        "102.43",
        "57.53",
        "online shopping",
    ]
    low = INVESTIGATOR_SYSTEM_PROMPT.lower()
    for val in forbidden_literals:
        assert val.lower() not in low, f"Showcase literal leaked into system prompt: {val}"
    for placeholder in ("<amount>", "<category>", "<ratio>", "<average>"):
        assert placeholder in INVESTIGATOR_SYSTEM_PROMPT


def test_verify_report_words_tx_0000276_category_shap_and_similar_cases(client_ctx):
    _, app, _ = client_ctx
    engine = app.state.engine
    case_276 = engine.get_case("TX-0000276")
    assert case_276["category"] == "entertainment"
    cache: dict = {}
    tool_results = {
        name: _run_single_tool(engine, case_276, name, source="system", note=None, cache=cache)[0]
        for name in ALL_TOOLS
    }

    # 1. Exact buggy TX-0000276 report (entertainment reported as online shopping, missing 0 of 5)
    buggy = {
        "summary": "This $102.43 online shopping purchase is 1.76x the card's $58.36 past average.",
        "evidence_for_fraud": [],
        "evidence_against": ["Transaction amount of $102.43 lowered fraud risk"],
        "recommendation": "Approve. Low risk. Final decision: human analyst.",
    }
    ok_buggy, issues_buggy = verify_report_words(buggy, tool_results)
    assert not ok_buggy
    assert any("wrong category" in s and "online shopping" in s for s in issues_buggy)
    assert any("0 of 5" in s for s in issues_buggy)

    # 2. Inverted SHAP direction (category is decreases_risk on TX-0000276)
    inverted = {
        "summary": f"This ${case_276['amt']:,.2f} entertainment purchase is {tool_results['card_history']['amount_vs_avg_ratio']:.2f}x the card's ${tool_results['card_history']['past_avg_amt']:,.2f} past average.",
        "evidence_for_fraud": ["Merchant category 'entertainment' raised fraud risk"],
        "evidence_against": ["0 of 5 similar training cases were fraud."],
        "recommendation": "Approve. Low risk. Final decision: human analyst.",
    }
    ok_inv, issues_inv = verify_report_words(inverted, tool_results)
    assert not ok_inv
    assert any("category" in s and "decreases_risk" in s for s in issues_inv)

    # 3. Missing 4 of 5 similar fraud cases on TX-0199122 must fail
    case_fp = engine.get_case("TX-0199122")
    fp_cache: dict = {}
    fp_tools = {
        name: _run_single_tool(engine, case_fp, name, source="system", note=None, cache=fp_cache)[0]
        for name in ALL_TOOLS
    }
    assert fp_tools["similar_cases"]["fraud_count_in_similar"] == 4
    hiding_fp = {
        "summary": f"This ${case_fp['amt']:,.2f} online shopping purchase is {fp_tools['card_history']['amount_vs_avg_ratio']:.2f}x the card's ${fp_tools['card_history']['past_avg_amt']:,.2f} past average.",
        "evidence_for_fraud": [f"Transaction amount of ${case_fp['amt']:,.2f} raised fraud risk"],
        "evidence_against": ["Merchant category 'online shopping' lowered fraud risk"],
        "recommendation": "Approve. Offsetting factors lowered risk. Final decision: human analyst.",
    }
    ok_hide, issues_hide = verify_report_words(hiding_fp, fp_tools)
    assert not ok_hide
    assert any("4 of 5" in s and "evidence_for_fraud" in s for s in issues_hide)

    # 4. Clean accurate TX-0000276 report passes both numeric & word checks
    clean = {
        "summary": f"This ${case_276['amt']:,.2f} entertainment purchase is {tool_results['card_history']['amount_vs_avg_ratio']:.2f}x the card's ${tool_results['card_history']['past_avg_amt']:,.2f} past average.",
        "evidence_for_fraud": [],
        "evidence_against": [
            f"Transaction amount of ${case_276['amt']:,.2f} lowered fraud risk",
            "0 of 5 similar training cases were fraud.",
        ],
        "recommendation": "Approve. Low fraud risk and offsetting signals outweigh concerns. Final decision: human analyst.",
    }
    assert verify_report_numbers(clean, tool_results)[0] is True
    assert verify_report_words(clean, tool_results) == (True, [])


def test_live_stream_emits_only_model_called_tools_and_labels_system_additions(client_ctx):
    client, app, _ = client_ctx
    cid = "TX-0001956"
    case = app.state.engine.get_case(cid)
    cache: dict = {}
    tool_results = {
        name: _run_single_tool(app.state.engine, case, name, source="system", note=None, cache=cache)[0]
        for name in ALL_TOOLS
    }
    hist = tool_results["card_history"]
    real_amt = f"{case['amt']:,.2f}"
    real_avg = f"{hist['past_avg_amt']:,.2f}"
    real_ratio = f"{hist['amount_vs_avg_ratio']:.2f}"

    # Qwen calls ONLY card_history & shap_reasons; skips similar_cases.
    responses = [
        {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "card_history", "arguments": {}}},
                    {"function": {"name": "shap_reasons", "arguments": {}}},
                ],
            }
        },
        {
            "message": {
                "content": "",
                "tool_calls": [],
            }
        },
        {
            "message": {
                "content": json.dumps(
                    {
                        "summary": f"This ${real_amt} online shopping purchase is {real_ratio}x the card's ${real_avg} past average.",
                        "evidence_for_fraud": [
                            f"Transaction amount of ${real_amt} raised fraud risk.",
                            "5 of 5 similar training cases were fraud.",
                        ],
                        "evidence_against": ["Day of week (Sunday) lowered fraud risk."],
                        "recommendation": "Block. High risk score and 5 of 5 similar training cases being fraud support holding it. Final decision: human analyst.",
                    }
                )
            }
        },
    ]

    with patch("api.app.investigator._call_ollama_chat", side_effect=responses):
        with client.stream("GET", f"/investigate/{cid}/stream?mode=live") as resp:
            assert resp.status_code == 200
            events = []
            current_event = None
            for line in resp.iter_lines():
                if line.startswith("event: "):
                    current_event = line[7:].strip()
                elif line.startswith("data: ") and current_event:
                    events.append((current_event, json.loads(line[6:])))
                    current_event = None

    assert [e[0] for e in events] == ["step", "step", "step", "report"]
    assert [(e[1]["tool"], e[1]["source"], e[1]["note"]) for e in events[:3]] == [
        ("card_history", "model", None),
        ("shap_reasons", "model", None),
        ("similar_cases", "system", "added by system"),
    ]
    report_ev = events[3][1]
    assert report_ev["fallback"] is False
    assert report_ev["tools_called_by_model"] == ["card_history", "shap_reasons"]
    assert report_ev["tools_added_by_system"] == ["similar_cases"]


def test_merchant_names_strip_fraud_prefix_in_api(client_ctx):
    client, _, _ = client_ctx
    cases = client.get("/cases?limit=40").json()["cases"]
    assert len(cases) > 0
    for c in cases:
        assert not str(c["merchant"]).lower().startswith("fraud_"), f"Prefix leaked: {c['merchant']}"

    detail = client.get(f"/cases/{cases[0]['case_id']}").json()
    assert not str(detail["merchant"]).lower().startswith("fraud_")
    for tx in detail["card_history"]["recent_transactions"]:
        assert not str(tx["merchant"]).lower().startswith("fraud_"), f"History prefix leaked: {tx['merchant']}"


def test_verify_report_words_rejects_no_mitigating_contradiction_and_bad_shap_order(client_ctx):
    _, app, _ = client_ctx
    engine = app.state.engine
    case_1956 = engine.get_case("TX-0001956")
    cache: dict = {}
    tools = {
        name: _run_single_tool(engine, case_1956, name, source="system", note=None, cache=cache)[0]
        for name in ALL_TOOLS
    }

    # 1. Exact contradiction from previous live run
    contradictory = {
        "summary": "This $931.82 online shopping purchase is 16.37x the card's $56.91 past average.",
        "evidence_for_fraud": [
            "Transaction amount of $931.82 raised fraud risk",
            "Transaction hour (23:00) raised fraud risk",
            "5 of 5 similar training cases were fraud.",
        ],
        "evidence_against": ["Merchant category 'online shopping' lowered fraud risk"],
        "recommendation": (
            "Block. This transaction has a high risk score (96.37%) due to a large amount, late hour, "
            "and no mitigating factors, despite the category lowering risk. Final decision: human analyst."
        ),
    }
    ok_c, issues_c = verify_report_words(contradictory, tools)
    assert not ok_c
    assert any("no mitigating factors" in s.lower() for s in issues_c)
    assert any("strongest risk-lowering SHAP feature" in s for s in issues_c)

    # 2. Out-of-order evidence_against (age -0.970 before day_of_week -0.991)
    bad_order = {
        "summary": "This $931.82 online shopping purchase is 16.37x the card's $56.91 past average.",
        "evidence_for_fraud": [
            "Transaction amount of $931.82 raised fraud risk",
            "Transaction hour (23:00) raised fraud risk",
            "5 of 5 similar training cases were fraud.",
        ],
        "evidence_against": [
            "Cardholder age (26 yrs) lowered fraud risk",
            "Day of week (Sunday) lowered fraud risk",
        ],
        "recommendation": "Block. High risk score (96.37%) and 5 of 5 similar training cases were fraud. Final decision: human analyst.",
    }
    ok_o, issues_o = verify_report_words(bad_order, tools)
    assert not ok_o
    assert any("ordered strongest first" in s for s in issues_o)

    # 3. Clean properly ordered TX-0001956 report passes
    good = {
        "summary": "This $931.82 online shopping purchase is 16.37x the card's $56.91 past average.",
        "evidence_for_fraud": [
            "Transaction amount of $931.82 raised fraud risk",
            "Transaction hour (23:00) raised fraud risk",
            "5 of 5 similar training cases were fraud.",
        ],
        "evidence_against": [
            "Day of week (Sunday) lowered fraud risk",
            "Cardholder age (26 yrs) lowered fraud risk",
        ],
        "recommendation": "Block. High risk score (96.37%) and 5 of 5 similar training cases were fraud. Final decision: human analyst.",
    }
    assert verify_report_words(good, tools) == (True, [])


def test_public_demo_disables_notes_and_isolates_visitor_decisions(tmp_path: Path):
    audit_db = tmp_path / "public_demo_audit.db"
    cfg = Settings(
        llm_mode="saved",
        llm_model="qwen3:8b",
        artifacts_dir=Path("artifacts"),
        audit_db_path=audit_db,
        public_demo=True,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["public_demo"] is True
        assert h["llm_mode"] == "saved"

        cid = "TX-0001956"
        # Visitor A submits a decision attempting to inject custom analyst & free-text note
        r = client.post(
            f"/cases/{cid}/decision",
            json={"action": "block", "analyst": "visitor_a", "note": "Unsolicited public text"},
        )
        assert r.status_code == 200
        entry = r.json()
        assert entry["action"] == "block"
        assert entry["analyst"] == "demo-visitor"
        assert entry["note"] == ""

        # Visitor B fetches the same case and global audit log — sees zero decisions from Visitor A
        detail = client.get(f"/cases/{cid}").json()
        assert detail["public_demo"] is True
        assert detail["audit_history"] == []
        assert client.get(f"/audit?case_id={cid}").json()["entries"] == []
        assert app.state.audit_store.list_decisions() == []


def test_similar_cases_pool_after_fix_is_unbiased():
    from ml.compare_similar_cases_bug import evaluate_similar_pool

    replay_df = pd.read_parquet("artifacts/test_replay.parquet")
    after_df = pd.read_parquet("artifacts/similar_cases.parquet")
    stats = evaluate_similar_pool(after_df, replay_df, k=5)
    assert stats["pool_rows"] == 100_000
    assert stats["pool_frauds"] == 586
    assert stats["legit_total"] == 1_800
    assert stats["fraud_total"] == 200
    assert stats["legit_with_1plus_fraud"] == 15
    assert stats["fraud_with_3plus_fraud"] == 79
