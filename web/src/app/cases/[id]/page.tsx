"use client";

import Link from "next/link";
import { useParams, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { GeoMap } from "@/components/GeoMap";
import { InvestigatorPanel } from "@/components/InvestigatorPanel";
import { ShapChart } from "@/components/ShapChart";
import { WhatIfPanel } from "@/components/WhatIfPanel";
import {
  AuditEntry,
  CaseDetail,
  cleanMerchantName,
  fetchJson,
  formatMoney,
  formatPct,
  readableCategory,
} from "@/lib/api";

export default function CaseDetailPage() {
  const params = useParams<{ id: string }>();
  const searchParams = useSearchParams();
  const caseId = decodeURIComponent(params.id || "");
  const isDemo = searchParams.get("demo") === "1";

  const [detail, setDetail] = useState<CaseDetail | null>(null);
  const [sessionAudit, setSessionAudit] = useState<AuditEntry[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [analyst, setAnalyst] = useState("analyst");
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [demoInvestigated, setDemoInvestigated] = useState(false);
  const [demoBlocked, setDemoBlocked] = useState(false);

  const loadCase = useCallback(async () => {
    if (!caseId) return;
    try {
      const data = await fetchJson<CaseDetail>(
        `/cases/${encodeURIComponent(caseId)}`
      );
      setDetail(data);
      if (data.public_demo && typeof window !== "undefined") {
        try {
          const raw = window.sessionStorage.getItem(
            `fraudlens_demo_audit:${data.case_id}`
          );
          setSessionAudit(raw ? (JSON.parse(raw) as AuditEntry[]) : []);
        } catch {
          setSessionAudit([]);
        }
      } else {
        setSessionAudit([]);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load case.");
    }
  }, [caseId]);

  useEffect(() => {
    loadCase();
  }, [loadCase]);

  const submitDecision = async (action: "approve" | "block") => {
    if (!detail) return;
    setSaving(true);
    setFeedback(null);
    const isPublicDemo = Boolean(detail.public_demo);
    try {
      const entry = await fetchJson<AuditEntry>(
        `/cases/${encodeURIComponent(detail.case_id)}/decision`,
        {
          method: "POST",
          body: JSON.stringify({
            action,
            analyst: isPublicDemo
              ? "demo-visitor"
              : analyst.trim() || "analyst",
            note: isPublicDemo ? "" : note.trim(),
          }),
        }
      );
      if (isPublicDemo) {
        const localEntry: AuditEntry = {
          ...entry,
          id: Date.now(),
          analyst: "You (this tab)",
          note: "",
        };
        setSessionAudit((prev) => {
          const next = [localEntry, ...prev];
          try {
            window.sessionStorage.setItem(
              `fraudlens_demo_audit:${detail.case_id}`,
              JSON.stringify(next)
            );
          } catch {}
          return next;
        });
        if (action === "block") setDemoBlocked(true);
        setFeedback(
          `Recorded ${action.toUpperCase()} in this browser session only.`
        );
      } else {
        setDetail((prev) =>
          prev
            ? { ...prev, audit_history: [entry, ...prev.audit_history] }
            : prev
        );
        setNote("");
        if (action === "block") setDemoBlocked(true);
        setFeedback(
          `Recorded human decision: ${action.toUpperCase()} (#${entry.id})`
        );
      }
    } catch (err) {
      setFeedback(
        err instanceof Error ? err.message : "Failed to save decision."
      );
    } finally {
      setSaving(false);
    }
  };

  if (error) {
    return (
      <div className="space-y-4">
        <Link href="/" className="text-sm text-accent hover:underline">
          ← Back to Live Feed
        </Link>
        <div className="rounded-lg border border-fraud/50 bg-fraud/10 p-5 text-sm text-fraud">
          {error}
        </div>
      </div>
    );
  }

  if (!detail) {
    return (
      <div className="py-12 text-center text-sm text-muted">
        Loading case {caseId}...
      </div>
    );
  }

  const isFlag = detail.decision === "flag";
  const isPublicDemo = Boolean(detail.public_demo);
  const visibleAuditHistory = isPublicDemo
    ? sessionAudit
    : detail.audit_history;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <Link href="/" className="text-sm text-accent hover:underline">
            ← Back to Live Feed
          </Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-mono text-2xl font-semibold text-ink">
              {detail.case_id}
            </h1>
            <span
              className={`rounded-md border px-2.5 py-0.5 text-xs font-semibold uppercase ${
                isFlag
                  ? "border-fraud/60 bg-fraud/10 text-fraud"
                  : "border-line bg-elev text-ink"
              }`}
            >
              {detail.decision}
            </span>
            {isDemo && (
              <span className="rounded-md border border-accent/60 bg-elev px-2.5 py-0.5 text-xs font-medium text-accent">
                Scripted Demo Case
              </span>
            )}
          </div>
          <p className="text-sm text-muted">
            {detail.trans_date_trans_time} · {readableCategory(detail.category)} ·{" "}
            {cleanMerchantName(detail.merchant)}
          </p>
        </div>

        <div className="rounded-lg border border-line bg-panel px-5 py-3 text-right tabular-nums">
          <div className="text-xs uppercase tracking-wider text-muted">
            Risk Score
          </div>
          <div
            className={`text-3xl font-semibold ${
              isFlag ? "text-fraud" : "text-ink"
            }`}
          >
            {formatPct(detail.risk_score, 2)}
          </div>
          <div className="text-xs text-muted">
            Threshold: {formatPct(detail.threshold, 2)} ·{" "}
            {formatMoney(detail.amt)}
          </div>
        </div>
      </div>

      {/* Scripted Demo progress checklist */}
      {isDemo && (
        <section className="rounded-lg border border-accent/50 bg-elev px-4 py-3 text-sm">
          <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-accent">
            Scripted 45s Demo Progress (Real Held-Out Test Rows)
          </div>
          <div className="flex flex-wrap gap-4 text-xs sm:text-sm">
            <span className="text-ink">1. Normal payment [done]</span>
            <span className="text-ink">2. Flagged fraud [done]</span>
            <span className={demoInvestigated ? "text-ink" : "text-accent"}>
              3. AI Investigation {demoInvestigated ? "[done]" : "[running...]"}
            </span>
            <span className={demoBlocked ? "text-ink" : "text-fraud"}>
              4. Click Block below {demoBlocked ? "[done]" : "[pending]"}
            </span>
          </div>
        </section>
      )}

      {/* Analyst decision controls */}
      <section className="rounded-lg border border-line bg-panel p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          {isPublicDemo ? (
            <div className="flex-1 space-y-1">
              <div className="text-sm font-semibold text-ink">
                Human Analyst Decision
              </div>
              <p className="text-xs text-muted">
                Public demo: free-text notes are disabled, and your Approve or
                Block choices stay in this browser tab only.
              </p>
            </div>
          ) : (
            <div className="grid flex-1 gap-3 sm:grid-cols-2">
              <label className="text-xs text-muted">
                Analyst
                <input
                  type="text"
                  value={analyst}
                  onChange={(e) => setAnalyst(e.target.value)}
                  className="mt-1 w-full rounded-md border border-line bg-elev px-3 py-2 text-sm text-ink outline-none focus:border-accent"
                />
              </label>
              <label className="text-xs text-muted">
                Decision note (optional)
                <input
                  type="text"
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  placeholder="Reason for approve/block"
                  className="mt-1 w-full rounded-md border border-line bg-elev px-3 py-2 text-sm text-ink outline-none focus:border-accent"
                />
              </label>
            </div>
          )}
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={saving}
              onClick={() => submitDecision("approve")}
              className="rounded-md border border-line bg-elev px-5 py-2 text-sm font-semibold text-ink hover:border-accent disabled:opacity-50"
            >
              Approve
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={() => submitDecision("block")}
              className="rounded-md bg-fraud px-5 py-2 text-sm font-semibold text-white hover:bg-red-500 disabled:opacity-50"
            >
              Block
            </button>
          </div>
        </div>
        {feedback && (
          <p className="mt-3 text-sm text-accent">{feedback}</p>
        )}
      </section>

      {/* Main 2-column grid */}
      <div className="grid gap-6 lg:grid-cols-2">
        <ShapChart reasons={detail.top_reasons} />
        <GeoMap
          lat={detail.lat}
          lon={detail.long}
          merchLat={detail.merch_lat}
          merchLon={detail.merch_long}
          distanceKm={Number(detail.features.distance_km ?? 0)}
          decision={detail.decision}
          history={detail.card_history.recent_transactions}
        />
      </div>

      {/* Live AI Investigator */}
      <InvestigatorPanel
        caseId={detail.case_id}
        autoRun={isDemo}
        onComplete={() => setDemoInvestigated(true)}
      />

      {/* What-If Simulator */}
      <WhatIfPanel detail={detail} />

      {/* Card Timeline */}
      <section className="rounded-lg border border-line bg-panel p-5">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-base font-semibold text-ink">
            Card History Timeline (Strictly Prior)
          </h2>
          <div className="flex flex-wrap gap-4 text-xs text-muted tabular-nums">
            <span>Prior txs: {detail.card_history.prior_tx_count}</span>
            <span>Past avg: {formatMoney(detail.card_history.past_avg_amt)}</span>
            <span>1h count: {detail.card_history.tx_count_1h}</span>
            <span>24h count: {detail.card_history.tx_count_24h}</span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-line text-xs uppercase tracking-wider text-muted">
              <tr>
                <th className="py-2 pr-4">Timestamp</th>
                <th className="py-2 pr-4">Category</th>
                <th className="py-2 pr-4">Merchant</th>
                <th className="py-2 text-right">Amount</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {detail.card_history.recent_transactions.length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-4 text-muted">
                    No prior transactions recorded for this card.
                  </td>
                </tr>
              ) : (
                detail.card_history.recent_transactions
                  .slice()
                  .reverse()
                  .map((h, i) => (
                    <tr key={`${h.unix_time}-${i}`}>
                      <td className="whitespace-nowrap py-2 pr-4 tabular-nums text-muted">
                        {h.trans_date_trans_time}
                      </td>
                      <td className="py-2 pr-4 text-ink">{readableCategory(h.category)}</td>
                      <td className="py-2 pr-4 text-muted">{cleanMerchantName(h.merchant)}</td>
                      <td className="py-2 text-right tabular-nums text-ink">
                        {formatMoney(h.amt)}
                      </td>
                    </tr>
                  ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Case audit log */}
      {visibleAuditHistory.length > 0 && (
        <section className="rounded-lg border border-line bg-panel p-5">
          <h2 className="mb-3 text-base font-semibold text-ink">
            {isPublicDemo ? "Case Audit Log (This Browser Session)" : "Case Audit Log"}
          </h2>
          <div className="space-y-2 text-sm">
            {visibleAuditHistory.map((a) => (
              <div
                key={a.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-line bg-elev px-3 py-2"
              >
                <div className="flex items-center gap-3">
                  <span
                    className={`rounded border px-2 py-0.5 text-xs font-semibold uppercase ${
                      a.action === "block"
                        ? "border-fraud/60 bg-fraud/10 text-fraud"
                        : "border-line bg-panel text-ink"
                    }`}
                  >
                    {a.action}
                  </span>
                  <span className="text-ink">{a.analyst}</span>
                  {!isPublicDemo && (
                    <span className="text-muted">{a.note || "No note"}</span>
                  )}
                </div>
                <span className="text-xs tabular-nums text-muted">
                  {new Date(a.created_at).toLocaleString()}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
