"""SSE chronological replay of held-out fraudTest rows (+ scripted 45s demo sequence)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from .scoring import ScoringEngine


def _row_to_event(row: Any, threshold: float, demo_step: str | None = None) -> dict[str, Any]:
    score = float(row["model_score"])
    event = {
        "case_id": str(row["case_id"]),
        "card_id": str(row["card_id"]),
        "unix_time": int(row["unix_time"]),
        "trans_date_trans_time": str(row["trans_date_trans_time"]),
        "merchant": str(row["merchant"]),
        "category": str(row["category"]),
        "amt": round(float(row["amt"]), 2),
        "distance_km": round(float(row["distance_km"]), 1),
        "risk_score": round(score, 6),
        "threshold": round(threshold, 6),
        "decision": "flag" if score >= threshold else "approve",
        "actual_label_simulated": int(row["is_fraud"]),
    }
    if demo_step:
        event["demo_step"] = demo_step
    return event


async def stream_transactions(
    engine: ScoringEngine,
    *,
    mode: str = "live",
    limit: int = 50,
    delay_seconds: float = 0.6,
) -> AsyncIterator[str]:
    """Yield Server-Sent Events replaying held-out test rows in time order."""
    safe_limit = max(1, min(int(limit), 200))
    safe_delay = max(0.0, min(float(delay_seconds), 5.0))
    thr = engine.default_threshold

    if mode == "demo":
        ids = engine.get_demo_case_ids()
        seq = [
            (ids["normal_case_id"], "normal_payment"),
            (ids["fraud_case_id"], "flagged_fraud"),
        ]
        for cid, label in seq:
            match = engine.replay_df[engine.replay_df["case_id"] == cid]
            if not match.empty:
                ev = _row_to_event(match.iloc[0], thr, demo_step=label)
                yield f"event: transaction\ndata: {json.dumps(ev)}\n\n"
                if safe_delay > 0:
                    await asyncio.sleep(safe_delay)
        yield f"event: done\ndata: {json.dumps({'mode': 'demo', 'count': len(seq)})}\n\n"
        return

    subset = engine.replay_df.head(safe_limit)
    for _, row in subset.iterrows():
        ev = _row_to_event(row, thr)
        yield f"event: transaction\ndata: {json.dumps(ev)}\n\n"
        if safe_delay > 0:
            await asyncio.sleep(safe_delay)
    yield f"event: done\ndata: {json.dumps({'mode': 'replay', 'count': len(subset)})}\n\n"
