"""Generate real saved Qwen investigator reports for all FraudLens demo/showcase cases.

Usage:
  python -m ml.generate_saved_reports --base-url http://localhost:11434 --model qwen3:14b
  python -m ml.generate_saved_reports --base-url http://localhost:11434 --model qwen3:8b

The saved JSON powers `LLM_MODE=saved` on the public deployment, labelling reports
"Generated earlier by self-hosted open model (Qwen3 8B)" (or whichever model produced them).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from api.app.config import get_settings
from api.app.investigator import format_model_label, investigate_case
from api.app.scoring import ScoringEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate saved Qwen reports for FraudLens demo cases.")
    parser.add_argument("--base-url", default="http://localhost:11434", help="Ollama base URL")
    parser.add_argument("--model", default="qwen3:8b", help="Ollama model name (e.g. qwen3:8b or qwen3:14b)")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Path to artifacts directory")
    parser.add_argument("--out", default="artifacts/saved_reports.json", help="Output JSON path")
    args = parser.parse_args()

    base_settings = get_settings()
    settings = type(base_settings)(
        llm_mode="live",
        llm_base_url=args.base_url.rstrip("/"),
        llm_model=args.model,
        llm_num_ctx=8192,
        llm_timeout_seconds=120.0,
        review_fee=base_settings.review_fee,
        artifacts_dir=Path(args.artifacts_dir),
        audit_db_path=base_settings.audit_db_path,
        investigate_rate_limit=base_settings.investigate_rate_limit,
        investigate_rate_window_seconds=base_settings.investigate_rate_window_seconds,
        cors_origins=base_settings.cors_origins,
    )

    engine = ScoringEngine(settings.artifacts_dir)
    demo_ids = engine.get_demo_case_ids()["showcase_case_ids"]
    print(f"Generating live reports with {args.model} via {args.base_url} for {len(demo_ids)} cases...")

    saved_cases: dict[str, dict] = {}
    for cid in demo_ids:
        res = investigate_case(engine, settings, cid, requested_mode="live")
        status = "FALLBACK" if res["fallback"] else "LIVE_OK"
        print(
            f"  {cid}: {status} | numeric_ok={res['numeric_check_passed']} | retries={res['retries_used']} "
            f"| model_tools={res['tools_called_by_model']} | system_tools={res['tools_added_by_system']}",
            flush=True,
        )
        print(f"    SUMMARY: {res['report']['summary']}", flush=True)
        print(f"    FOR:     {res['report']['evidence_for_fraud']}", flush=True)
        print(f"    AGAINST: {res['report']['evidence_against']}", flush=True)
        print(f"    REC:     {res['report']['recommendation']}", flush=True)
        if not res["fallback"]:
            saved_cases[cid] = {
                "case_id": cid,
                "model_name": args.model,
                "source_label": f"Generated earlier by {format_model_label(args.model)}",
                "generated_at": res["generated_at"],
                "numeric_check_passed": res["numeric_check_passed"],
                "tools_called_by_model": res["tools_called_by_model"],
                "tools_added_by_system": res["tools_added_by_system"],
                "steps": res["steps"],
                "report": res["report"],
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model,
        "cases": saved_cases,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(saved_cases)}/{len(demo_ids)} verified reports to {out_path}")


if __name__ == "__main__":
    main()
