"""FraudLens AI Investigator using Ollama native /api/chat tool calling.

Rules enforced:
- Self-hosted open model via Ollama native /api/chat (no Groq, no paid APIs). `num_ctx=8192`.
- Three grounded tools: `card_history`, `shap_reasons`, `similar_cases`.
- Thinking text (`message.thinking` and inline `<think>...</think>`) is always hidden.
- Every number, category name, SHAP direction claim, and similar-cases count in the
  final report is checked against tool outputs. On mismatch, retries ONCE with
  corrective feedback; if it still mismatches or Ollama fails, falls back cleanly
  to a deterministic SHAP template report.
- Agent steps stream ONLY when the model actually calls each tool; any skipped tool
  supplied by code is labelled "added by system".
- The LLM NEVER changes the model score. A human analyst makes the final decision.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from shared.features import READABLE_CATEGORIES, SIMULATED_DATA_NOTICE, readable_category

from .config import Settings
from .scoring import ScoringEngine

logger = logging.getLogger("fraudlens.investigator")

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

ALL_TOOLS: tuple[str, ...] = ("card_history", "shap_reasons", "similar_cases")

INVESTIGATOR_SYSTEM_PROMPT = (
    "You are FraudLens, an independent fraud analyst investigator. "
    "First call all three tools: card_history, shap_reasons, and similar_cases. "
    "Then respond ONLY with valid JSON having EXACTLY these 4 keys:\n"
    '1. "summary": ONE complete English sentence naming the exact transaction amount ($<amount>), '
    "exact plain-English category name from shap_reasons.category_readable (<category>), "
    "card's past average ($<average>), and exact 2-decimal ratio from card_history.amount_vs_avg_ratio "
    "copied verbatim (all digits intact). "
    'Template: "This $<amount> <category> purchase is <ratio>x the card\'s $<average> past average."\n'
    '2. "evidence_for_fraud": JSON array with HARD LIMIT of 0 to 3 strings TOTAL (including the similar-cases line). '
    'Keep only the strongest points that RAISED risk (sorted by |shap_value|). '
    'If similar_cases.fraud_count_in_similar >= 3, you MUST include "<X> of 5 similar training cases were fraud." here '
    "(using the exact count from similar_cases.fraud_count_in_similar and similar_cases.k), leaving room for at most 2 other items.\n"
    '3. "evidence_against": JSON array with HARD LIMIT of 1 to 2 strings TOTAL (including the similar-cases line). '
    'Keep only the strongest points that LOWERED risk or were benign (never hide offsetting evidence). '
    'If similar_cases.fraud_count_in_similar == 0, you MUST include "0 of 5 similar training cases were fraud." here, leaving room for at most 1 other item.\n'
    'When similar_cases.fraud_count_in_similar is 1 or 2, you MUST still state "<X> of 5 similar training cases were fraud." '
    "on whichever side it supports (evidence_for_fraud or evidence_against).\n"
    '4. "recommendation": Start with either "Block." or "Approve.", followed by ONE concise sentence grounded in the risk score and evidence, '
    'and end with "Final decision: human analyst."\n'
    "Decision neutrality:\n"
    "- Weigh all evidence honestly: risk score vs threshold, amount vs card average, SHAP drivers for and against, and the similar_cases fraud count.\n"
    "- Recommend Block when fraud signals outweigh benign signals; recommend Approve when benign signals clearly outweigh fraud signals.\n"
    "- Never hide contrary evidence on either side.\n"
    "- Never write 'no mitigating factors' (or claim no factors lowered risk) when evidence_against is non-empty.\n"
    "- List SHAP items in evidence_against strongest first by |shap_value|.\n"
    "- Match every raised/lowered claim strictly to its SHAP direction in shap_reasons.top_reasons.\n"
    "- Always use the exact plain-English category from shap_reasons.category_readable. Never emit raw snake_case category codes.\n"
    "- Every single number MUST be copied verbatim from tool outputs. Never calculate math yourself."
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z_])[-+]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?(?=[xX]\b|(?![A-Za-z0-9_]))"
    r"|(?<![A-Za-z_])[-+]?\$?\d+(?:\.\d+)?%?(?=[xX]\b|(?![A-Za-z0-9_]))"
)
_RAISED_RE = re.compile(
    r"\b(?:raised|increased|elevated|heightened|drove\s+up|pushed\s+up|raises|increases)\b(?:\s+\w+){0,3}\s+\brisk\b"
    r"|\bhigher\s+fraud\s+risk\b",
    re.IGNORECASE,
)
_LOWERED_RE = re.compile(
    r"\b(?:lowered|decreased|reduced|lessened|mitigated|lowers|decreases)\b(?:\s+\w+){0,3}\s+\brisk\b"
    r"|\blower\s+fraud\s+risk\b",
    re.IGNORECASE,
)
_NO_MITIGATING_RE = re.compile(
    r"\bno\s+(?:mitigating|offsetting|benign|exculpatory|countervailing|risk[- ]lowering)\s+(?:factors?|evidence|signals?)\b"
    r"|\bno\s+factors?\s+(?:lowered|reduced|decreased)\s+(?:fraud\s+)?risk\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"[;.]|\b(?:but|although|while|despite|whereas|however)\b", re.IGNORECASE)
_SIMILAR_COUNT_RE = re.compile(
    r"(?:(?<!\d)(\d+)\s*(?:of|/)\s*(\d+)\b[^.;\n]{0,60}\b(?:similar|nearest|training|fraud))|"
    r"(?:\b(?:similar|nearest|training)\b[^.;\n]{0,60}(?<!\d)(\d+)\s*(?:of|/)\s*(\d+)\b)",
    re.IGNORECASE,
)
_RAW_CATEGORIES = tuple(READABLE_CATEGORIES.keys())
_READABLE_CAT_SET = {v.lower() for v in READABLE_CATEGORIES.values()}


def strip_thinking(text: str) -> str:
    """Remove any inline `<think>...</think>` blocks or stray opening think tags."""
    cleaned = _THINK_TAG_RE.sub("", text or "")
    idx = cleaned.lower().find("<think>")
    if idx != -1:
        cleaned = cleaned[:idx]
    return cleaned.strip()


def format_model_label(model_name: str | None) -> str:
    if not model_name:
        return "self-hosted open model (Qwen3 8B)"
    low = model_name.lower()
    if "qwen3:14b" in low:
        return "self-hosted open model (Qwen3 14B)"
    if "qwen3:8b" in low:
        return "self-hosted open model (Qwen3 8B)"
    return f"self-hosted open model ({model_name})"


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
            *[str(e) for e in report.get("evidence_for_fraud", [])],
            *[str(e) for e in report.get("evidence_against", [])],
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


def _extract_similar_counts(text: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for m in _SIMILAR_COUNT_RE.finditer(text or ""):
        if m.group(1) is not None and m.group(2) is not None:
            pairs.append((int(m.group(1)), int(m.group(2))))
        elif m.group(3) is not None and m.group(4) is not None:
            pairs.append((int(m.group(3)), int(m.group(4))))
    return pairs


def _clause_features(clause: str, expected_cat: str) -> set[str]:
    low = clause.lower()
    feats: set[str] = set()
    has_ratio = bool(re.search(r"\b(?:past\s+average|avg|ratio|vs\.?\s+past)\b|\d+\.\d+\s*x\b", low))
    if has_ratio:
        feats.add("amt_vs_past_avg")
    elif re.search(r"\b(?:transaction\s+amount|amount|purchase\s+amount)\b|\$\d", low):
        feats.add("amt")
    if re.search(r"\b(?:hour|time\s+of\s+day)\b|\b\d{1,2}:00\b", low):
        feats.add("hour")
    if re.search(r"\b(?:day\s+of\s+week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low):
        feats.add("day_of_week")
    if re.search(r"\b(?:cardholder\s+age|age)\b|\b\d+\s*yrs?\b", low):
        feats.add("age")
    if re.search(r"\b(?:distance|km)\b", low):
        feats.add("distance_km")
    if re.search(r"\b1\s*h\b|\b1-hour\b|\blast\s+hour\b", low):
        feats.add("tx_count_1h")
    if re.search(r"\b24\s*h\b|\b24-hour\b|\blast\s+24\s*h(?:ours?)?\b", low):
        feats.add("tx_count_24h")
    if re.search(r"\btime\s+since\s+last\b|\bsecs?\s+since\b|\bsince\s+the\s+last\b", low):
        feats.add("secs_since_last_tx")
    if re.search(r"\b(?:merchant\s+category|category)\b", low) or (expected_cat and expected_cat in low):
        feats.add("category")
    return feats


def verify_report_words(
    report: dict[str, Any],
    tool_results: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify category name, SHAP raised/lowered directions, and similar-cases count/placement."""
    issues: list[str] = []
    shap_info = tool_results["shap_reasons"]
    sim = tool_results["similar_cases"]

    expected_cat = (
        shap_info.get("category_readable") or readable_category(shap_info.get("category"))
    ).strip().lower()
    summary_low = str(report.get("summary", "")).lower()

    # 1. Summary category must match transaction category exactly and not name another category.
    if expected_cat and expected_cat not in summary_low:
        issues.append(f"summary must name exact category '{expected_cat}'")
    for other_cat in sorted(_READABLE_CAT_SET - {expected_cat}):
        if re.search(rf"\b{re.escape(other_cat)}\b", summary_low):
            issues.append(f"summary names wrong category '{other_cat}' (expected '{expected_cat}')")

    # 2. SHAP direction check across evidence_for_fraud, evidence_against, and recommendation.
    shap_dir = {r["feature"]: r["direction"] for r in shap_info.get("top_reasons", [])}
    evidence_for = [str(x) for x in report.get("evidence_for_fraud", [])]
    evidence_against = [str(x) for x in report.get("evidence_against", [])]
    recommendation = str(report.get("recommendation", ""))

    for item in evidence_for:
        if _LOWERED_RE.search(item) and not _RAISED_RE.search(item):
            issues.append(f"evidence_for_fraud item describes lowering risk: '{item}'")
    for item in evidence_against:
        if _RAISED_RE.search(item) and not _LOWERED_RE.search(item):
            issues.append(f"evidence_against item describes raising risk: '{item}'")

    for section_name, texts in (
        ("evidence_for_fraud", evidence_for),
        ("evidence_against", evidence_against),
        ("recommendation", [recommendation]),
    ):
        for text in texts:
            for clause in _CLAUSE_SPLIT_RE.split(text):
                clause = clause.strip()
                if not clause:
                    continue
                claims_raised = bool(_RAISED_RE.search(clause))
                claims_lowered = bool(_LOWERED_RE.search(clause))
                if claims_raised == claims_lowered:
                    continue
                matched_feats = _clause_features(clause, expected_cat)
                for feat in sorted(matched_feats):
                    if feat not in shap_dir:
                        continue
                    actual_dir = shap_dir[feat]
                    if claims_raised and actual_dir == "decreases_risk":
                        issues.append(
                            f"{section_name} claims '{feat}' raised risk, but SHAP direction is decreases_risk"
                        )
                    elif claims_lowered and actual_dir == "increases_risk":
                        issues.append(
                            f"{section_name} claims '{feat}' lowered risk, but SHAP direction is increases_risk"
                        )

    # 3. Contradiction check: never claim "no mitigating factors" when evidence_against is non-empty.
    if evidence_against:
        for sec_name, text in (("summary", str(report.get("summary", ""))), ("recommendation", recommendation)):
            m_no_mit = _NO_MITIGATING_RE.search(text)
            if m_no_mit:
                issues.append(
                    f"{sec_name} contradicts non-empty evidence_against by saying '{m_no_mit.group(0)}'"
                )

    # 4. evidence_against SHAP items must be ordered strongest first by |shap_value|.
    neg_shap = {
        r["feature"]: abs(float(r["shap_value"]))
        for r in shap_info.get("top_reasons", [])
        if r["direction"] == "decreases_risk"
    }
    if neg_shap:
        listed_feats: list[str] = []
        listed_mags: list[float] = []
        for item in evidence_against:
            if _SIMILAR_COUNT_RE.search(item):
                continue
            item_feats = [f for f in _clause_features(item, expected_cat) if f in neg_shap]
            if item_feats:
                best_f = max(item_feats, key=lambda f: neg_shap[f])
                listed_feats.append(best_f)
                listed_mags.append(neg_shap[best_f])
        for i in range(len(listed_mags) - 1):
            if listed_mags[i] + 1e-6 < listed_mags[i + 1]:
                issues.append(
                    f"evidence_against must be ordered strongest first by |shap_value|: "
                    f"'{listed_feats[i]}' ({listed_mags[i]:.3f}) appeared before "
                    f"'{listed_feats[i+1]}' ({listed_mags[i+1]:.3f})"
                )
        if listed_feats:
            strongest_neg_feat = max(neg_shap, key=lambda f: neg_shap[f])
            if listed_mags[0] + 1e-6 < neg_shap[strongest_neg_feat]:
                issues.append(
                    f"evidence_against skipped strongest risk-lowering SHAP feature "
                    f"'{strongest_neg_feat}' ({neg_shap[strongest_neg_feat]:.3f}) "
                    f"in favor of weaker '{listed_feats[0]}' ({listed_mags[0]:.3f})"
                )

    # 5. Mandatory similar-cases count ("X of 5 ... fraud") on the side it supports.
    fraud_n = int(sim["fraud_count_in_similar"])
    k = int(sim["k"])
    for_text = " ".join(evidence_for)
    against_text = " ".join(evidence_against)
    rec_text = recommendation
    all_pairs = _extract_similar_counts(f"{for_text} | {against_text} | {rec_text}")
    for x_val, k_val in all_pairs:
        if k_val == k and x_val != fraud_n:
            issues.append(
                f"similar_cases count mismatch: report says {x_val} of {k_val}, actual is {fraud_n} of {k}"
            )

    for_matches = any(x == fraud_n and kv == k for x, kv in _extract_similar_counts(for_text))
    against_matches = any(x == fraud_n and kv == k for x, kv in _extract_similar_counts(against_text))

    if fraud_n == 0:
        if not against_matches:
            issues.append(
                f"evidence_against must explicitly state '{fraud_n} of {k} similar training cases were fraud'"
            )
        if for_matches:
            issues.append(
                f"'{fraud_n} of {k}' similar cases belongs in evidence_against, not evidence_for_fraud"
            )
    elif fraud_n >= 3:
        if not for_matches:
            issues.append(
                f"evidence_for_fraud must explicitly state '{fraud_n} of {k} similar training cases were fraud'"
            )
        if against_matches:
            issues.append(
                f"'{fraud_n} of {k}' similar cases belongs in evidence_for_fraud, not evidence_against"
            )
    else:
        if not (for_matches or against_matches):
            issues.append(
                f"report must explicitly state '{fraud_n} of {k} similar training cases were fraud' "
                "in evidence_for_fraud or evidence_against"
            )

    return len(issues) == 0, issues


def _run_single_tool(
    engine: ScoringEngine,
    case: dict[str, Any],
    tool_name: str,
    *,
    source: str,
    note: str | None,
    cache: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one grounded tool on demand and return (raw_result, step_payload)."""
    if tool_name == "card_history":
        if "card_history" not in cache:
            cache["card_history"] = engine.summarize_card_history(
                case["card_id"], case["unix_time"], current_amt=case["amt"], limit=8
            )
        hist = cache["card_history"]
        step = {
            "tool": "card_history",
            "status": "ok",
            "source": source,
            "note": note,
            "summary": (
                f"{hist['prior_tx_count']} prior tx(s), avg ${hist['past_avg_amt']:,.2f} "
                f"({hist['amount_vs_avg_ratio']:.2f}x avg), {hist['tx_count_24h']} in last 24h"
            ),
            "result": hist,
        }
        return hist, step

    if tool_name == "shap_reasons":
        if "card_history" not in cache:
            cache["card_history"] = engine.summarize_card_history(
                case["card_id"], case["unix_time"], current_amt=case["amt"], limit=8
            )
        hist = cache["card_history"]
        cat_readable = readable_category(case["category"])
        shap_info = {
            "case_id": case["case_id"],
            "risk_score": case["risk_score"],
            "risk_score_pct": round(case["risk_score"] * 100.0, 2),
            "threshold": case["threshold"],
            "threshold_pct": round(case["threshold"] * 100.0, 2),
            "decision": case["decision"],
            "amt": case["amt"],
            "past_avg_amt": hist["past_avg_amt"],
            "amount_vs_avg_ratio": hist["amount_vs_avg_ratio"],
            "category": case["category"],
            "category_readable": cat_readable,
            "hour": int(float(case["features"]["hour"])),
            "distance_km": round(float(case["features"]["distance_km"]), 1),
            "top_reasons": [
                {
                    **r,
                    "value_readable": (
                        readable_category(r["value"])
                        if r["feature"] == "category"
                        else r["value"]
                    ),
                }
                for r in case["top_reasons"]
            ],
        }
        step = {
            "tool": "shap_reasons",
            "status": "ok",
            "source": source,
            "note": note,
            "summary": (
                f"score {shap_info['risk_score']:.4f} ({shap_info['risk_score_pct']:.2f}%) vs "
                f"threshold {shap_info['threshold']:.4f} -> {shap_info['decision'].upper()}"
            ),
            "result": shap_info,
        }
        return shap_info, step

    if tool_name == "similar_cases":
        similar = engine.find_similar_cases(case["features"], k=5)
        step = {
            "tool": "similar_cases",
            "status": "ok",
            "source": source,
            "note": note,
            "summary": (
                f"{similar['fraud_count_in_similar']}/{similar['k']} nearest training-period cases were fraud"
            ),
            "result": similar,
        }
        return similar, step

    raise ValueError(f"Unknown tool: {tool_name}")


def _ensure_all_tools(
    engine: ScoringEngine,
    case: dict[str, Any],
    tool_results: dict[str, Any],
    steps: list[dict[str, Any]],
    cache: dict[str, Any],
    tools_added_by_system: list[str],
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    for name in ALL_TOOLS:
        if name not in tool_results:
            res, step = _run_single_tool(
                engine, case, name, source="system", note="added by system", cache=cache
            )
            tool_results[name] = res
            steps.append(step)
            tools_added_by_system.append(name)
            if on_step is not None:
                on_step(step)


def build_template_report(tool_results: dict[str, Any]) -> dict[str, Any]:
    """Deterministic report grounded 100% in tool outputs (used for template & fallback)."""
    shap_info = tool_results["shap_reasons"]
    hist = tool_results["card_history"]
    sim = tool_results["similar_cases"]

    cat_label = shap_info.get("category_readable") or readable_category(shap_info.get("category"))
    summary = (
        f"This ${shap_info['amt']:,.2f} {cat_label} transaction is "
        f"{hist['amount_vs_avg_ratio']:.2f}x the card's ${hist['past_avg_amt']:,.2f} "
        f"past average ({shap_info['risk_score_pct']:.2f}% risk vs {shap_info['threshold_pct']:.2f}% threshold)."
    )

    pos_reasons = [
        r for r in shap_info["top_reasons"] if r["direction"] == "increases_risk"
    ]
    neg_reasons = [
        r for r in shap_info["top_reasons"] if r["direction"] == "decreases_risk"
    ]
    pos_reasons.sort(key=lambda r: abs(float(r["shap_value"])), reverse=True)
    neg_reasons.sort(key=lambda r: abs(float(r["shap_value"])), reverse=True)

    fraud_n = int(sim["fraud_count_in_similar"])
    k = int(sim["k"])
    sim_line = f"{fraud_n} of {k} similar training cases were fraud."

    if fraud_n > 0:
        evidence_for = [r["description"] for r in pos_reasons[:2]]
        evidence_for.append(sim_line)
    else:
        evidence_for = [r["description"] for r in pos_reasons[:3]]
    if not evidence_for:
        evidence_for = ["No top SHAP feature raised fraud risk above baseline."]

    if fraud_n == 0:
        evidence_against = [r["description"] for r in neg_reasons[:1]]
        evidence_against.append(sim_line)
    else:
        evidence_against = [r["description"] for r in neg_reasons[:2]]
    if not evidence_against:
        evidence_against = [
            f"Card history shows {hist['prior_tx_count']} prior transaction(s) with average ${hist['past_avg_amt']:,.2f}."
        ]

    should_block = (
        shap_info["risk_score"] >= 0.50
        or fraud_n >= 3
        or (shap_info["decision"] == "flag" and len(pos_reasons) > len(neg_reasons) and fraud_n >= 1)
    )
    if should_block:
        if fraud_n > 0:
            sim_clause = f"and {fraud_n} of {k} similar training cases being fraud"
        else:
            sim_clause = f"despite {fraud_n} of {k} similar training cases being fraud"
        recommendation = (
            f"Block. High risk score ({shap_info['risk_score_pct']:.2f}%) {sim_clause} "
            "support holding this payment. Final decision: human analyst."
        )
    else:
        recommendation = (
            f"Approve. {k - fraud_n} of {k} similar training cases were legitimate "
            f"and offsetting signals weigh against blocking this ${shap_info['amt']:,.2f} transaction. "
            "Final decision: human analyst."
        )
    return {
        "summary": summary,
        "evidence_for_fraud": evidence_for[:3],
        "evidence_against": evidence_against[:2],
        "recommendation": recommendation,
    }


def _parse_report_json(raw_text: str) -> dict[str, Any] | None:
    cleaned = strip_thinking(raw_text)
    if not cleaned:
        return None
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
    ef = parsed.get("evidence_for_fraud")
    ea = parsed.get("evidence_against")
    if not isinstance(ef, list) or not all(isinstance(x, str) for x in ef):
        return None
    if not isinstance(ea, list) or not all(isinstance(x, str) for x in ea):
        return None
    return {
        "summary": parsed["summary"].strip(),
        "evidence_for_fraud": [x.strip() for x in ef if x.strip()],
        "evidence_against": [x.strip() for x in ea if x.strip()],
        "recommendation": parsed["recommendation"].strip(),
    }


def _validate_report_format(report: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if len(report["evidence_for_fraud"]) > 3:
        issues.append("evidence_for_fraud must have 0 to 3 items")
    if len(report["evidence_against"]) > 2 or len(report["evidence_against"]) == 0:
        issues.append("evidence_against must have 1 to 2 items")
    summary = report["summary"].strip()
    if len(summary) < 25 or " is " not in summary.lower() and " was " not in summary.lower() and " scored " not in summary.lower():
        issues.append("summary must be one complete English sentence with amount, past average, and ratio")
    rec = report["recommendation"].strip()
    if not (rec.startswith("Block") or rec.startswith("Approve")):
        issues.append("recommendation must start with 'Block.' or 'Approve.'")
    if "final decision: human analyst" not in rec.lower():
        issues.append("recommendation must end with 'Final decision: human analyst.'")
    raw_blob = json.dumps(report)
    leaked_cats = [c for c in _RAW_CATEGORIES if "_" in c and c in raw_blob]
    if leaked_cats:
        issues.append(f"replace raw category codes {leaked_cats} with plain English names")
    return issues


def _call_ollama_chat(
    settings: Settings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Call Ollama native `/api/chat` with streaming NDJSON to keep connections alive."""
    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "num_ctx": settings.llm_num_ctx,
            "temperature": 0.1,
            "num_predict": 420,
        },
    }
    if "qwen3" in settings.llm_model.lower():
        # Keeps tool calls & JSON crisp and well under 30s; thinking is also stripped below.
        payload["think"] = False
    if tools:
        payload["tools"] = tools

    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
        with client.stream("POST", f"{settings.llm_base_url}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.strip():
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                msg = chunk.get("message") or {}
                if isinstance(msg.get("content"), str):
                    content_parts.append(msg["content"])
                if isinstance(msg.get("tool_calls"), list):
                    tool_calls.extend(msg["tool_calls"])

    return {
        "message": {
            "role": "assistant",
            "content": "".join(content_parts),
            "tool_calls": tool_calls,
        }
    }


def _compact_tool_for_llm(tool_name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Send compact exact-number summaries to the LLM (UI/verifier still get full outputs)."""
    if tool_name == "card_history":
        return {
            "prior_tx_count": data.get("prior_tx_count"),
            "current_amt": data.get("current_amt"),
            "past_avg_amt": data.get("past_avg_amt"),
            "amount_vs_avg_ratio": data.get("amount_vs_avg_ratio"),
            "past_max_amt": data.get("past_max_amt"),
            "tx_count_1h": data.get("tx_count_1h"),
            "tx_count_24h": data.get("tx_count_24h"),
            "secs_since_last_tx": data.get("secs_since_last_tx"),
            "mins_since_last_tx": data.get("mins_since_last_tx"),
            "hours_since_last_tx": data.get("hours_since_last_tx"),
        }
    if tool_name == "similar_cases":
        return {
            "source_split": data.get("source_split"),
            "k": data.get("k"),
            "fraud_count_in_similar": data.get("fraud_count_in_similar"),
            "fraud_rate_in_similar": data.get("fraud_rate_in_similar"),
        }
    return data


def _run_live_ollama_agent(
    engine: ScoringEngine,
    case: dict[str, Any],
    settings: Settings,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[
    dict[str, Any],
    bool,
    bool,
    int,
    str | None,
    list[dict[str, Any]],
    list[str],
    list[str],
]:
    """Run native Ollama tool-calling loop with real on-demand streaming & strict verification."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": INVESTIGATOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Investigate transaction {case['case_id']} using the tools and return the JSON case report."
            ),
        },
    ]

    tool_results: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    cache: dict[str, Any] = {}
    tools_called_by_model: list[str] = []
    tools_added_by_system: list[str] = []
    pending_content = ""

    try:
        # Up to 4 native Ollama tool-calling turns; execute & emit a step ONLY when Qwen calls it.
        for _turn in range(4):
            resp = _call_ollama_chat(settings, messages, tools=OLLAMA_TOOLS)
            msg = resp.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                pending_content = strip_thinking(msg.get("content") or "")
                break

            assistant_turn = {
                "role": "assistant",
                "content": strip_thinking(msg.get("content") or ""),
                "tool_calls": tool_calls,
            }
            messages.append(assistant_turn)
            for tc in tool_calls:
                fn_name = (tc.get("function") or {}).get("name", "")
                if fn_name not in ALL_TOOLS:
                    continue
                if fn_name not in tool_results:
                    res, step = _run_single_tool(
                        engine, case, fn_name, source="model", note=None, cache=cache
                    )
                    tool_results[fn_name] = res
                    steps.append(step)
                    tools_called_by_model.append(fn_name)
                    if on_step is not None:
                        on_step(step)
                messages.append(
                    {
                        "role": "tool",
                        "content": json.dumps(_compact_tool_for_llm(fn_name, tool_results[fn_name])),
                    }
                )
            if len(tools_called_by_model) == len(ALL_TOOLS):
                break

        # Supply any tool that Qwen skipped and label it clearly as "added by system".
        missing_before = [n for n in ALL_TOOLS if n not in tool_results]
        _ensure_all_tools(engine, case, tool_results, steps, cache, tools_added_by_system, on_step)
        if missing_before:
            supplemental = {name: _compact_tool_for_llm(name, tool_results[name]) for name in missing_before}
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Here are the remaining tool results (added by system) so you have complete evidence: "
                        + json.dumps(supplemental)
                        + "\nNow return ONLY the JSON report with summary, evidence_for_fraud, evidence_against, and recommendation."
                    ),
                }
            )
            pending_content = ""

        # Attempt 1 (+ at most 1 retry on JSON, numeric, format, category, SHAP direction, or similar-cases failure)
        retries_used = 0
        for attempt in range(2):
            if attempt == 0 and pending_content:
                raw_content = pending_content
                pending_content = ""
            else:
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
                                '{"summary": string, "evidence_for_fraud": [0-3 strings], '
                                '"evidence_against": [1-2 strings], "recommendation": string}. '
                                "Retry once and copy every number and category verbatim from tool outputs."
                            ),
                        }
                    )
                    continue
                return (
                    build_template_report(tool_results),
                    True,
                    False,
                    retries_used,
                    "invalid_json",
                    steps,
                    tools_called_by_model,
                    tools_added_by_system,
                )

            ok, mismatches = verify_report_numbers(parsed, tool_results)
            fmt_issues = _validate_report_format(parsed)
            words_ok, word_issues = verify_report_words(parsed, tool_results)
            if ok and not fmt_issues and words_ok:
                return (
                    parsed,
                    False,
                    True,
                    retries_used,
                    None,
                    steps,
                    tools_called_by_model,
                    tools_added_by_system,
                )

            if attempt == 0:
                retries_used = 1
                messages.append({"role": "assistant", "content": json.dumps(parsed)})
                reasons_msg = []
                if not ok:
                    reasons_msg.append(
                        f"Numbers not copied verbatim from tool results: {mismatches}. "
                        f"Exact ratio is {tool_results['card_history']['amount_vs_avg_ratio']} "
                        f"(never round ratios or calculate math yourself)."
                    )
                if len(parsed["evidence_for_fraud"]) > 3:
                    reasons_msg.append(
                        f"Your evidence_for_fraud array had {len(parsed['evidence_for_fraud'])} items, exceeding the maximum of 3. "
                        "Drop the weakest trailing SHAP item(s) so evidence_for_fraud has AT MOST 3 items total "
                        "(keep the 2 strongest SHAP reasons + the similar-cases line)."
                    )
                if len(parsed["evidence_against"]) > 2:
                    reasons_msg.append(
                        f"Your evidence_against array had {len(parsed['evidence_against'])} items, exceeding the maximum of 2. "
                        "Drop the weakest trailing SHAP item(s) so evidence_against has AT MOST 2 items total."
                    )
                other_fmt = [
                    i for i in fmt_issues
                    if "evidence_for_fraud must have 0 to 3 items" not in i
                    and "evidence_against must have 1 to 2 items" not in i
                ]
                if other_fmt:
                    reasons_msg.append(f"Format issues: {'; '.join(other_fmt)}")
                if word_issues:
                    reasons_msg.append(f"Content/word issues: {'; '.join(word_issues)}")
                retry_tail = "Rewrite the JSON report fixing every issue above and return ONLY valid JSON."
                if word_issues:
                    retry_tail += (
                        f" Use the exact category '{tool_results['shap_reasons']['category_readable']}', "
                        "match each feature's SHAP direction, and state "
                        f"'{tool_results['similar_cases']['fraud_count_in_similar']} of {tool_results['similar_cases']['k']} similar training cases were fraud' "
                        "on the side it supports."
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": f"Verification failed ({' | '.join(reasons_msg)}). {retry_tail}",
                    }
                )
                continue

            return (
                build_template_report(tool_results),
                True,
                ok,
                retries_used,
                f"check_failed:{mismatches}|{fmt_issues}|{word_issues}",
                steps,
                tools_called_by_model,
                tools_added_by_system,
            )

    except Exception as exc:
        logger.warning("Live Ollama error for %s: %s: %s", settings.llm_model, type(exc).__name__, exc)
        _ensure_all_tools(engine, case, tool_results, steps, cache, tools_added_by_system, on_step)
        return (
            build_template_report(tool_results),
            True,
            True,
            0,
            f"ollama_error:{type(exc).__name__}",
            steps,
            tools_called_by_model,
            tools_added_by_system,
        )

    _ensure_all_tools(engine, case, tool_results, steps, cache, tools_added_by_system, on_step)
    return (
        build_template_report(tool_results),
        True,
        False,
        1,
        "exhausted",
        steps,
        tools_called_by_model,
        tools_added_by_system,
    )


def investigate_case(
    engine: ScoringEngine,
    settings: Settings,
    case_id: str,
    requested_mode: str | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    case = engine.get_case(case_id)
    if case is None:
        raise KeyError(f"Case not found: {case_id}")

    mode = (requested_mode or settings.llm_mode or "live").strip().lower()
    if mode not in {"live", "saved", "template"}:
        mode = "template"

    fallback = False
    numeric_ok = True
    retries_used = 0
    model_name: str | None = None
    generated_at: str | None = None
    steps: list[dict[str, Any]] = []
    tools_called_by_model: list[str] = []
    tools_added_by_system: list[str] = []

    if mode == "saved":
        saved_store = load_saved_reports(settings.artifacts_dir)
        saved_entry = (saved_store.get("cases") or {}).get(case_id)
        tool_results: dict[str, Any] = {}
        cache: dict[str, Any] = {}
        if saved_entry and isinstance(saved_entry.get("report"), dict):
            model_name = saved_entry.get("model_name") or saved_store.get("model_name") or settings.llm_model
            generated_at = saved_entry.get("generated_at") or saved_store.get("generated_at")
            source_label = f"Generated earlier by {format_model_label(model_name)}"
            report = saved_entry["report"]
            saved_steps = saved_entry.get("steps")
            if isinstance(saved_steps, list) and saved_steps:
                steps = saved_steps
                tools_called_by_model = list(saved_entry.get("tools_called_by_model") or [])
                tools_added_by_system = list(saved_entry.get("tools_added_by_system") or [])
                for s in steps:
                    if s.get("tool") in ALL_TOOLS and isinstance(s.get("result"), dict):
                        tool_results[s["tool"]] = s["result"]
                    if on_step is not None:
                        on_step(s)
            else:
                _ensure_all_tools(engine, case, tool_results, steps, cache, tools_added_by_system, on_step)
            numeric_ok, _ = verify_report_numbers(report, tool_results)
        else:
            _ensure_all_tools(engine, case, tool_results, steps, cache, tools_added_by_system, on_step)
            fallback = True
            source_label = "Generated from SHAP template"
            report = build_template_report(tool_results)
            generated_at = datetime.now(timezone.utc).isoformat()
    elif mode == "template":
        tool_results = {}
        cache = {}
        _ensure_all_tools(engine, case, tool_results, steps, cache, tools_added_by_system, on_step)
        source_label = "Generated from SHAP template"
        report = build_template_report(tool_results)
        generated_at = datetime.now(timezone.utc).isoformat()
    else:
        (
            report,
            fallback,
            numeric_ok,
            retries_used,
            error_note,
            steps,
            tools_called_by_model,
            tools_added_by_system,
        ) = _run_live_ollama_agent(engine, case, settings, on_step=on_step)
        if error_note:
            logger.warning("Case %s used fallback: %s", case_id, error_note)
        generated_at = datetime.now(timezone.utc).isoformat()
        if fallback:
            source_label = "Generated from SHAP template (self-hosted open model fallback)"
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
        "tools_called_by_model": tools_called_by_model,
        "tools_added_by_system": tools_added_by_system,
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
    """Stream each tool step via SSE at the exact moment it is invoked (no artificial delay)."""
    if engine.get_case(case_id) is None:
        yield f"event: error\ndata: {json.dumps({'detail': f'Case not found: {case_id}'})}\n\n"
        return

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    def _emit_step(step: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ("step", step))

    async def _worker() -> None:
        try:
            result = await asyncio.to_thread(
                investigate_case, engine, settings, case_id, requested_mode, _emit_step
            )
            await queue.put(("report", result))
        except Exception as exc:
            await queue.put(("error", {"detail": str(exc)}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(_worker())
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            event_name, payload = item
            yield f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
    finally:
        if not task.done():
            task.cancel()
