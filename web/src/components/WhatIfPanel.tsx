"use client";

import { useState } from "react";
import {
  CATEGORIES,
  CaseDetail,
  ScoreResponse,
  fetchJson,
  formatMoney,
  formatPct,
  readableCategory,
} from "@/lib/api";

export function WhatIfPanel({ detail }: { detail: CaseDetail }) {
  const initialHour = Number(detail.features.hour ?? 12);
  const [amt, setAmt] = useState(detail.amt);
  const [hour, setHour] = useState(initialHour);
  const [category, setCategory] = useState(detail.category);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<ScoreResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const runScore = async (nextAmt: number, nextHour: number, nextCat: string) => {
    setLoading(true);
    setError(null);
    try {
      const datePart = detail.trans_date_trans_time.split(" ")[0] || "2020-08-01";
      const hh = String(nextHour).padStart(2, "0");
      const timeRest = detail.trans_date_trans_time.split(" ")[1]?.slice(2) || ":00:00";
      const payload = {
        amt: Math.max(1, nextAmt),
        trans_date_trans_time: `${datePart} ${hh}${timeRest}`,
        unix_time: detail.unix_time,
        dob: detail.dob,
        category: nextCat,
        lat: detail.lat,
        long: detail.long,
        merch_lat: detail.merch_lat,
        merch_long: detail.merch_long,
        card_id: detail.card_id,
      };
      const resp = await fetchJson<ScoreResponse>("/score", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to score what-if");
    } finally {
      setLoading(false);
    }
  };

  const displayScore = result ? result.risk_score : detail.risk_score;
  const displayDecision = result ? result.decision : detail.decision;
  const delta = displayScore - detail.risk_score;

  return (
    <section className="rounded-lg border border-line bg-panel p-5">
      <div className="mb-4 flex items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold text-ink">What-If Simulator</h2>
        <span className="text-xs text-muted">Calls live POST /score</span>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <label className="space-y-1 text-sm">
          <span className="text-muted">Amount ({formatMoney(amt)})</span>
          <input
            type="range"
            min={5}
            max={1500}
            step={5}
            value={amt}
            onChange={(e) => {
              const v = Number(e.target.value);
              setAmt(v);
              runScore(v, hour, category);
            }}
            className="w-full accent-accent"
          />
        </label>

        <label className="space-y-1 text-sm">
          <span className="text-muted">
            Hour ({String(hour).padStart(2, "0")}:00)
          </span>
          <input
            type="range"
            min={0}
            max={23}
            step={1}
            value={hour}
            onChange={(e) => {
              const v = Number(e.target.value);
              setHour(v);
              runScore(amt, v, category);
            }}
            className="w-full accent-accent"
          />
        </label>

        <label className="space-y-1 text-sm">
          <span className="block text-muted">Category</span>
          <select
            value={category}
            onChange={(e) => {
              const v = e.target.value;
              setCategory(v);
              runScore(amt, hour, v);
            }}
            className="w-full rounded-md border border-line bg-elev px-3 py-1.5 text-sm text-ink outline-none focus:border-accent"
          >
            {CATEGORIES.map((c) => (
              <option key={c} value={c}>
                {readableCategory(c)}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-md border border-line bg-canvas px-4 py-3">
        <div className="flex flex-wrap items-baseline gap-6 tabular-nums">
          <div>
            <div className="text-xs text-muted">Original</div>
            <div className="text-lg font-semibold text-ink">
              {formatPct(detail.risk_score, 2)}
            </div>
          </div>
          <div>
            <div className="text-xs text-muted">What-If</div>
            <div
              className={`text-lg font-semibold ${
                displayDecision === "flag" ? "text-fraud" : "text-ink"
              }`}
            >
              {formatPct(displayScore, 2)}
            </div>
          </div>
          <div>
            <div className="text-xs text-muted">Delta</div>
            <div
              className={`text-sm font-medium ${
                delta > 0.001
                  ? "text-fraud"
                  : delta < -0.001
                  ? "text-accent"
                  : "text-muted"
              }`}
            >
              {delta >= 0 ? "+" : ""}
              {(delta * 100).toFixed(2)} pts
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {loading && <span className="text-xs text-muted">Scoring...</span>}
          <span
            className={`rounded-md border px-2.5 py-1 text-xs font-semibold uppercase ${
              displayDecision === "flag"
                ? "border-fraud/60 bg-fraud/10 text-fraud"
                : "border-line bg-elev text-ink"
            }`}
          >
            {displayDecision}
          </span>
        </div>
      </div>

      {error && <p className="mt-2 text-xs text-fraud">{error}</p>}
    </section>
  );
}
