"""FraudLens AI Investigator using Ollama native /api/chat tool calling.

Rules enforced:
- Local Ollama ONLY (no Groq, no paid APIs). `num_ctx=8192`.
- Three grounded tools: `card_history`, `shap_reasons`, `similar_cases`.
- Thinking text (`message.thinking` and inline `<think>...</think>`) is always hidden.
- Every number in the final report is checked against numbers returned by the tools.
  On mismatch, retries ONCE with corrective feedback; if it still mismatches or
  Ollama fails, falls back cleanly to a deterministic SHAP template report.
- The LLM NEVER changes the model score. A human analyst makes the final decision.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from shared.features import SIMULATED_DATA_NOTICE

from .config import Settings
from .scoring import ScoringEngine

OLLAMA_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "card_history",
            "description": "Fetch strictly prior transaction history statistics for this card.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shap_reasons",
            "description": "Fetch the XGBoost model's risk score, threshold, decision, and top 5 SHAP reasons.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "similar_cases",
            "description": "Fetch the 5 nearest historical transactions from the training period only.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z_])|(?<![A-Za-z_])[-+]?\$?\d+(?:\.\d+)?%?(?![A-Za-z_])")


def strip_thinking(text: str) -> str:
    """Remove any inline `<think>...</think>` blocks or stray opening think tags."""
    cleaned = _THINK_TAG_RE.sub("", text or "")
    idx = cleaned.lower().find("<think>")
    if idx != -1:
        cleaned = cleaned[:idx]
    return cleaned.strip()


def format_model_label(model_name: str | None) -> str:
    if not model_name:
        return "Qwen3 14B"
    if "qwen3:14b" in model_name.lower():
        return "Qwen3 14B"
    if "qwen3:8b" in model_name.lower():
        return "Qwen3 8B"
    return model_name


def load_saved_reports(artifacts_dir: Path) -> dict[str, Any]:
    path = Path(artifacts_dir) / "saved_reports.json"
    if not path.exists():
        return {"generated_at": None, "model_name": None, "cases": {}}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"generated_at": None, "model_name": None, "cases": {}}
        return data
    except Exception:
        return {"generated_at": None, "model_name": None, "cases": {}}


def _collect_numbers_from_obj(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(float(obj)):
            v = float(obj)
            out.add(v)
            out.add(abs(v))
            # Allow percentage forms (e.g. 0.85 -> 85.0)
            if 0.0 <= abs(v) <= 1.0:
                out.add(abs(v) * 100.0)
        return
    if isinstance(obj, dict):
        for val in obj.values():
            _collect_numbers_from_obj(val, out)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_numbers_from_obj(item, out)
        return
    if isinstance(obj, str):
        for tok in _extract_numeric_tokens(obj):
            out.add(tok)
            out.add(abs(tok))


def _extract_numeric_tokens(text: str) -> list[float]:
    values: list[float] = []
    # Strip ISO dates/times like 2020-06-21 12:14:25 so date parts aren't flagged as ungrounded metrics
    scrubbed = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b", " ", text or "")
    # Strip case IDs like TX-0001234 or TR-001234
    scrubbed = re.sub(r"\b(?:TX|TR)-\d+\b", " ", scrubbed)
    for m in _NUMBER_RE.finditer(scrubbed):
        raw = m.group(0).replace("$", "").replace(",", "").replace("%", "")
        if not raw or raw in {"+", "-", "."}:
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def verify_report_numbers(report: dict[str, Any], tool_results: dict[str, Any]) -> tuple[bool, list[float]]:
    """Verify every number appearing in summary/evidence/recommendation exists in tool_results."""
    allowed: set[float] = set()
    _collect_numbers_from_obj(tool_results, allowed)
    # Allow tiny structural numbers like "top 5", "1h", "24h"
    allowed.update({0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 24.0, 60.0, 100.0})

    combined_text = " ".join(
        [
            str(report.get("summary", "")),
            *[str(e) for e in report.get("evidence", [])],
            str(report.get("recommendation", "")),
        ]
    )
    found = _extract_numeric_tokens(combined_text)
    mismatches: list[float] = []
    for num in found:
        ok = False
        for a in allowed:
            tol = max(0.02, abs(a) * 0.005)
            if abs(num - a) <= tol or abs(abs(num) - abs(a)) <= tol:
                ok = True
                break
        if not ok:
            mismatches.append(num)
    return len(mismatches) == 0, mismatches


def _execute_tools(engine: ScoringEngine, case: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    hist = engine.summarize_card_history(case["card_id"], case["unix_time"], limit=8)
    shap_info = {
        "case_id": case["case_id"],
        "risk_score": case["risk_score"],
        "risk_score_pct": round(case["risk_score"] * 100.0, 2),
        "threshold": case["threshold"],
        "threshold_pct": round(case["threshold"] * 100.0, 2),
        "decision": case["decision"],
        "amt": case["amt"],
        "category": case["category"],
        "hour": int(float(case["features"]["hour"])),
        "distance_km": round(float(case["features"]["distance_km"]), 1),
        "top_reasons": case["top_reasons"],
    }
    similar = engine.find_similar_cases(case["features"], k=5)

    tool_results = {
        "card_history": hist,
        "shap_reasons": shap_info,
        "similar_cases": similar,
    }
    steps = [
        {
            "tool": "card_history",
            "status": "ok",
            "summary": (
                f"{hist['prior_tx_count']} prior tx(s), avg ${hist['past_avg_amt']:,.2f}, "
                f"{hist['tx_count_24h']} in last 24h"
            ),
            "result": hist,
        },
        {
            "tool": "shap_reasons",
            "status": "ok",
            "summary": (
                f"score {shap_info['risk_score']:.4f} ({shap_info['risk_score_pct']:.2f}%) vs "
                f"threshold {shap_info['threshold']:.4f} -> {shap_info['decision'].upper()}"
            ),
            "result": shap_info,
        },
        {
            "tool": "similar_cases",
            "status": "ok",
            "summary": (
                f"{similar['fraud_count_in_similar']}/{similar['k']} nearest training-period cases were fraud"
            ),
            "result": similar,
        },
    ]
    return tool_results, steps


def build_template_report(tool_results: dict[str, Any]) -> dict[str, Any]:
    """Deterministic report grounded 100% in tool outputs (used for template & fallback)."""
    shap_info = tool_results["shap_reasons"]
    hist = tool_results["card_history"]
    sim = tool_results["similar_cases"]

    decision_word = "flagged for analyst review" if shap_info["decision"] == "flag" else "scored below the alert threshold"
    summary = (
        f"Transaction {shap_info['case_id']} for ${shap_info['amt']:,.2f} in category "
        f"'{shap_info['category']}' scored {shap_info['risk_score_pct']:.2f}% risk "
        f"(model score {shap_info['risk_score']:.4f} vs threshold {shap_info['threshold']:.4f}) "
        f"and was {decision_word}."
    )
    evidence = [r["description"] for r in shap_info["top_reasons"][:5]]
    evidence.append(
        f"Card history before this event: {hist['prior_tx_count']} prior transaction(s), "
        f"past average ${hist['past_avg_amt']:,.2f}, {hist['tx_count_1h']} in the last 1h, "
        f"and {hist['tx_count_24h']} in the last 24h."
    )
    evidence.append(
        f"Nearest training-period cases: {sim['fraud_count_in_similar']} of {sim['k']} were confirmed simulated fraud."
    )
    if shap_info["decision"] == "flag":
        recommendation = (
            "Hold for human review before clearing; confirm transaction legitimacy with the "
            "cardholder before choosing Approve or Block."
        )
    else:
        recommendation = (
            "Low risk based on current model score and history; a human analyst may Approve "
            "unless external signals warrant escalation."
        )
    return {
        "summary": summary,
        "evidence": evidence,
        "recommendation": recommendation,
    }


def _parse_report_json(raw_text: str) -> dict[str, Any] | None:
    cleaned = strip_thinking(raw_text)
    if not cleaned:
        return None
    # Strip optional markdown code fences
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
    candidate = fence.group(1) if fence else cleaned
    if not candidate.strip().startswith("{"):
        brace_start = candidate.find("{")
        brace_end = candidate.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidate = candidate[brace_start : brace_end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if not isinstance(parsed.get("summary"), str) or not isinstance(parsed.get("recommendation"), str):
        return None
    ev = parsed.get("evidence")
    if not isinstance(ev, list) or not all(isinstance(x, str) for x in ev):
        return None
    return {
        "summary": parsed["summary"].strip(),
        "evidence": [x.strip() for x in ev if x.strip()],
        "recommendation": parsed["recommendation"].strip(),
    }


def _call_ollama_chat(
    settings: Settings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": False,
        "options": {
            "num_ctx": settings.llm_num_ctx,
            "temperature": 0.1,
        },
    }
    if tools:
        payload["tools"] = tools

    with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
        resp = client.post(f"{settings.llm_base_url}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()


def _run_live_ollama_agent(
    engine: ScoringEngine,
    case: dict[str, Any],
    settings: Settings,
    tool_results: dict[str, Any],
    all_steps: list[dict[str, Any]],
) -> tuple[dict[str, Any], bool, bool, int, str | None]:
    """Run native Ollama tool-calling loop with strict numeric verification & 1 retry.

    Returns: `(report, fallback_used, numeric_check_passed, retries_used, error_note)`
    """
    system_prompt = (
        "You are FraudLens, a careful fraud analyst investigator. "
        "First call all three tools: card_history, shap_reasons, and similar_cases. "
        "Then respond ONLY with valid JSON containing keys: "
        '"summary" (1-2 sentences), "evidence" (list of 3-6 concise bullet strings), '
        'and "recommendation" (1 sentence recommending human Approve or Block review). '
        "STRICT RULES: Every single number in your report MUST copy an exact number returned "
        "by the tools. Do NOT invent percentages, ratios, or dollar totals. "
        "Never change the risk score; a human makes the final decision."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Investigate transaction {case['case_id']} using the tools and return the JSON case report."
            ),
        },
    ]

    try:
        # Turn 1: let Qwen invoke native Ollama tools
        first = _call_ollama_chat(settings, messages, tools=OLLAMA_TOOLS)
        msg1 = first.get("message") or {}
        tool_calls = msg1.get("tool_calls") or []
        called_names: set[str] = set()

        if tool_calls:
            # Strip thinking before adding assistant message back into history
            assistant_turn = {
                "role": "assistant",
                "content": strip_thinking(msg1.get("content") or ""),
                "tool_calls": tool_calls,
            }
            messages.append(assistant_turn)
            for tc in tool_calls:
                fn_name = (tc.get("function") or {}).get("name", "")
                if fn_name in tool_results:
                    called_names.add(fn_name)
                    messages.append(
                        {
                            "role": "tool",
                            "content": json.dumps(tool_results[fn_name]),
                        }
                    )

        # Ensure all 3 grounded tool outputs are present even if the model skipped one
        missing = [name for name in ("card_history", "shap_reasons", "similar_cases") if name not in called_names]
        if missing:
            supplemental = {name: tool_results[name] for name in missing}
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Here are the remaining tool results so you have complete evidence: "
                        + json.dumps(supplemental)
                        + "\nNow return ONLY the JSON report with summary, evidence, and recommendation."
                    ),
                }
            )

        # Attempt 1 (+ at most 1 retry on JSON or numeric verification mismatch)
        retries_used = 0
        for attempt in range(2):
            resp = _call_ollama_chat(settings, messages, tools=None)
            raw_content = (resp.get("message") or {}).get("content") or ""
            parsed = _parse_report_json(raw_content)

            if parsed is None:
                if attempt == 0:
                    retries_used = 1
                    messages.append({"role": "assistant", "content": strip_thinking(raw_content)})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your response was not valid JSON matching "
                                '{"summary": string, "evidence": [string], "recommendation": string}. '
                                "Retry once and copy every number verbatim from the tool results."
                            ),
                        }
                    )
                    continue
                return build_template_report(tool_results), True, False, retries_used, "invalid_json"

            ok, mismatches = verify_report_numbers(parsed, tool_results)
            if ok:
                return parsed, False, True, retries_used, None

            if attempt == 0:
                retries_used = 1
                messages.append({"role": "assistant", "content": json.dumps(parsed)})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Numeric verification failed. These numbers did NOT match any tool result: {mismatches}. "
                            "Rewrite the JSON report copying every single number verbatim from the tool outputs only."
                        ),
                    }
                )
                continue

            return build_template_report(tool_results), True, False, retries_used, f"numeric_mismatch:{mismatches}"

    except Exception as exc:
        return build_template_report(tool_results), True, True, 0, f"ollama_error:{type(exc).__name__}"

    return build_template_report(tool_results), True, False, 1, "exhausted"


def investigate_case(
    engine: ScoringEngine,
    settings: Settings,
    case_id: str,
    requested_mode: str | None = None,
) -> dict[str, Any]:
    case = engine.get_case(case_id)
    if case is None:
        raise KeyError(f"Case not found: {case_id}")

    mode = (requested_mode or settings.llm_mode or "live").strip().lower()
    if mode not in {"live", "saved", "template"}:
        mode = "template"

    tool_results, steps = _execute_tools(engine, case)

    # Default fields
    fallback = False
    numeric_ok = True
    retries_used = 0
    model_name: str | None = None
    generated_at: str | None = None

    if mode == "saved":
        saved_store = load_saved_reports(settings.artifacts_dir)
        saved_entry = (saved_store.get("cases") or {}).get(case_id)
        if saved_entry and isinstance(saved_entry.get("report"), dict):
            model_name = saved_entry.get("model_name") or saved_store.get("model_name") or settings.llm_model
            generated_at = saved_entry.get("generated_at") or saved_store.get("generated_at")
            source_label = f"Generated earlier by {format_model_label(model_name)}"
            report = saved_entry["report"]
            if isinstance(saved_entry.get("steps"), list) and saved_entry["steps"]:
                steps = saved_entry["steps"]
            numeric_ok, _ = verify_report_numbers(report, tool_results)
        else:
            fallback = True
            source_label = "Generated from SHAP template"
            report = build_template_report(tool_results)
            generated_at = datetime.now(timezone.utc).isoformat()
    elif mode == "template":
        source_label = "Generated from SHAP template"
        report = build_template_report(tool_results)
        generated_at = datetime.now(timezone.utc).isoformat()
    else:
        report, fallback, numeric_ok, retries_used, _ = _run_live_ollama_agent(
            engine, case, settings, tool_results, steps
        )
        generated_at = datetime.now(timezone.utc).isoformat()
        if fallback:
            source_label = "Generated from SHAP template (live LLM fallback)"
        else:
            model_name = settings.llm_model
            source_label = f"Generated live by {format_model_label(model_name)}"

    return {
        "case_id": case["case_id"],
        "risk_score": case["risk_score"],
        "threshold": case["threshold"],
        "decision": case["decision"],
        "mode_used": mode,
        "source_label": source_label,
        "model_name": model_name,
        "generated_at": generated_at,
        "fallback": fallback,
        "numeric_check_passed": numeric_ok,
        "retries_used": retries_used,
        "human_decision_required": True,
        "steps": steps,
        "report": report,
        "simulated_data_notice": SIMULATED_DATA_NOTICE,
    }


async def investigate_case_stream(
    engine: ScoringEngine,
    settings: Settings,
    case_id: str,
    requested_mode: str | None = None,
) -> AsyncIterator[str]:
    """Stream each grounded tool step live via SSE, followed by the final report."""
    case = engine.get_case(case_id)
    if case is None:
        yield f"event: error\ndata: {json.dumps({'detail': f'Case not found: {case_id}'})}\n\n"
        return

    tool_results, steps = _execute_tools(engine, case)
    for step in steps:
        yield f"event: step\ndata: {json.dumps(step)}\n\n"
        await asyncio.sleep(0.18)

    # Run the final report step in a worker thread so live Ollama calls never block the event loop
    result = await asyncio.to_thread(investigate_case, engine, settings, case_id, requested_mode)
    yield f"event: report\ndata: {json.dumps(result)}\n\n"
