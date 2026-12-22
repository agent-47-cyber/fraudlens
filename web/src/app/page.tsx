"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  API_BASE,
  AuditEntry,
  FeedCase,
  fetchJson,
  formatMoney,
  formatPct,
  readableCategory,
} from "@/lib/api";

interface CasesResponse {
  cases: FeedCase[];
  demo_ids: {
    normal_case_id: string;
    fraud_case_id: string;
    showcase_case_ids: string[];
  };
}

export default function LiveFeedPage() {
  const [cases, setCases] = useState<FeedCase[]>([]);
  const [demoIds, setDemoIds] = useState<CasesResponse["demo_ids"] | null>(null);
  const [audit, setAudit] = useState<AuditEntry[]>([]);
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [demoActive, setDemoActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  const loadInitial = useCallback(async () => {
    try {
      const [cData, aData] = await Promise.all([
        fetchJson<CasesResponse>("/cases?limit=40"),
        fetchJson<{ entries: AuditEntry[] }>("/audit?limit=15"),
      ]);
      setCases(cData.cases);
      setDemoIds(cData.demo_ids);
      setAudit(aData.entries);
      setError(null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to connect to FraudLens API."
      );
    }
  }, []);

  useEffect(() => {
    loadInitial();
    return () => {
      esRef.current?.close();
    };
  }, [loadInitial]);

  const stopStream = () => {
    esRef.current?.close();
    esRef.current = null;
    setStreaming(false);
  };

  const startStream = (mode: "replay" | "demo") => {
    stopStream();
    setDemoActive(mode === "demo");
    setStreaming(true);
    setError(null);
    if (mode === "demo") {
      setCases([]);
    }

    const url =
      mode === "demo"
        ? `${API_BASE}/stream?mode=demo&delay=1.2`
        : `${API_BASE}/stream?mode=replay&limit=60&delay=0.45`;

    const es = new EventSource(url);
    esRef.current = es;

    es.addEventListener("transaction", (ev) => {
      try {
        const tx = JSON.parse((ev as MessageEvent).data) as FeedCase;
        setCases((prev) => {
          const deduped = prev.filter((p) => p.case_id !== tx.case_id);
          return [tx, ...deduped].slice(0, 80);
        });
      } catch {
        // ignore bad frame
      }
    });

    es.addEventListener("done", () => {
      setStreaming(false);
      es.close();
    });

    es.addEventListener("error", () => {
      setStreaming(false);
      es.close();
    });
  };

  const visible = flaggedOnly
    ? cases.filter((c) => c.decision === "flag")
    : cases;
  const flaggedCount = cases.filter((c) => c.decision === "flag").length;
  const flaggedDollars = cases
    .filter((c) => c.decision === "flag")
    .reduce((acc, c) => acc + c.amt, 0);

  return (
    <div className="space-y-6">
      {/* Top heading & controls */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-ink">
            Live Transaction Feed
          </h1>
          <p className="mt-1 text-sm text-muted">
            Chronological replay from held-out simulated test data (fraudTest.csv).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!streaming ? (
            <button
              type="button"
              onClick={() => startStream("replay")}
              className="rounded-md bg-accent px-4 py-2 text-sm font-medium text-white hover:bg-blue-500"
            >
              Start Replay
            </button>
          ) : (
            <button
              type="button"
              onClick={stopStream}
              className="rounded-md border border-line bg-elev px-4 py-2 text-sm font-medium text-ink hover:bg-panel"
            >
              Pause
            </button>
          )}
          <button
            type="button"
            onClick={() => startStream("demo")}
            className="rounded-md border border-accent/60 bg-elev px-4 py-2 text-sm font-medium text-ink hover:border-accent"
          >
            45s Scripted Demo
          </button>
          <button
            type="button"
            onClick={() => setFlaggedOnly((v) => !v)}
            className={`rounded-md border px-3 py-2 text-sm font-medium ${
              flaggedOnly
                ? "border-fraud/70 bg-fraud/10 text-fraud"
                : "border-line bg-elev text-muted hover:text-ink"
            }`}
          >
            Flagged Only
          </button>
        </div>
      </div>

      {demoActive && demoIds && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-accent/50 bg-elev px-4 py-3 text-sm">
          <div>
            <span className="font-semibold text-accent">
              SCRIPTED DEMO (REAL TEST ROWS):
            </span>{" "}
            <span className="text-ink">
              1. Normal payment ({demoIds.normal_case_id}) → 2. Flagged fraud (
              {demoIds.fraud_case_id}) → 3. Investigate &amp; Block
            </span>
          </div>
          <Link
            href={`/cases/${encodeURIComponent(demoIds.fraud_case_id)}?demo=1`}
            className="rounded-md bg-fraud px-3.5 py-1.5 text-sm font-medium text-white hover:bg-red-500"
          >
            Open Flagged Case
          </Link>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-fraud/50 bg-fraud/10 px-4 py-3 text-sm text-fraud">
          {error} — make sure the FastAPI backend is running on {API_BASE}.
        </div>
      )}

      {/* Summary KPIs */}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-lg border border-line bg-panel p-4">
          <div className="text-xs uppercase tracking-wider text-muted">
            Loaded Transactions
          </div>
          <div className="mt-1 text-2xl font-semibold tabular-nums text-ink">
            {cases.length}
          </div>
        </div>
        <div className="rounded-lg border border-line bg-panel p-4">
          <div className="text-xs uppercase tracking-wider text-muted">
            Flagged for Review
          </div>
          <div className="mt-1 text-2xl font-semibold tabular-nums text-fraud">
            {flaggedCount}
          </div>
        </div>
        <div className="rounded-lg border border-line bg-panel p-4">
          <div className="text-xs uppercase tracking-wider text-muted">
            Flagged Exposure
          </div>
          <div className="mt-1 text-2xl font-semibold tabular-nums text-ink">
            {formatMoney(flaggedDollars)}
          </div>
        </div>
      </div>

      {/* Transactions table */}
      <div className="overflow-x-auto rounded-lg border border-line bg-panel">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-line bg-elev text-xs uppercase tracking-wider text-muted">
            <tr>
              <th className="px-4 py-3">Case</th>
              <th className="px-4 py-3">Timestamp</th>
              <th className="px-4 py-3">Category</th>
              <th className="px-4 py-3 text-right">Amount</th>
              <th className="px-4 py-3 text-right">Distance</th>
              <th className="px-4 py-3 text-right">Risk Score</th>
              <th className="px-4 py-3">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {visible.map((c) => {
              const isFlag = c.decision === "flag";
              return (
                <tr
                  key={c.case_id}
                  className={`transition-colors hover:bg-elev/60 ${
                    isFlag ? "bg-fraud/[0.04]" : ""
                  }`}
                >
                  <td className="px-4 py-3 font-mono text-xs">
                    <Link
                      href={`/cases/${encodeURIComponent(c.case_id)}`}
                      className="text-accent hover:underline"
                    >
                      {c.case_id}
                    </Link>
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 tabular-nums text-muted">
                    {c.trans_date_trans_time}
                  </td>
                  <td className="px-4 py-3 text-ink">{readableCategory(c.category)}</td>
                  <td className="px-4 py-3 text-right font-medium tabular-nums text-ink">
                    {formatMoney(c.amt)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-muted">
                    {c.distance_km.toFixed(1)} km
                  </td>
                  <td
                    className={`px-4 py-3 text-right font-semibold tabular-nums ${
                      isFlag ? "text-fraud" : "text-ink"
                    }`}
                  >
                    {formatPct(c.risk_score, 2)}
                  </td>
                  <td className="px-4 py-3">
                    <Link
                      href={`/cases/${encodeURIComponent(c.case_id)}`}
                      className={`inline-block rounded border px-2 py-0.5 text-xs font-semibold uppercase ${
                        isFlag
                          ? "border-fraud/60 bg-fraud/10 text-fraud"
                          : "border-line bg-elev text-muted"
                      }`}
                    >
                      {c.decision}
                    </Link>
                  </td>
                </tr>
              );
            })}
            {visible.length === 0 && (
              <tr>
                <td colSpan={7} className="px-4 py-8 text-center text-muted">
                  No matching transactions loaded yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Audit log */}
      <section className="rounded-lg border border-line bg-panel p-5">
        <div className="mb-3 flex items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-ink">
            Recent Human Decisions (SQLite Audit Log)
          </h2>
          <button
            type="button"
            onClick={loadInitial}
            className="text-xs text-accent hover:underline"
          >
            Refresh
          </button>
        </div>

        {audit.length === 0 ? (
          <p className="text-sm text-muted">
            No analyst decisions recorded yet. Open a case to Approve or Block.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-line text-xs uppercase tracking-wider text-muted">
                <tr>
                  <th className="py-2 pr-4">Case</th>
                  <th className="py-2 pr-4">Action</th>
                  <th className="py-2 pr-4">Analyst</th>
                  <th className="py-2 pr-4">Score</th>
                  <th className="py-2 pr-4">Note</th>
                  <th className="py-2">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {audit.map((a) => (
                  <tr key={a.id}>
                    <td className="py-2 pr-4 font-mono text-xs text-accent">
                      <Link href={`/cases/${encodeURIComponent(a.case_id)}`}>
                        {a.case_id}
                      </Link>
                    </td>
                    <td className="py-2 pr-4">
                      <span
                        className={`rounded border px-2 py-0.5 text-xs font-semibold uppercase ${
                          a.action === "block"
                            ? "border-fraud/60 bg-fraud/10 text-fraud"
                            : "border-line bg-elev text-ink"
                        }`}
                      >
                        {a.action}
                      </span>
                    </td>
                    <td className="py-2 pr-4 text-ink">{a.analyst}</td>
                    <td className="py-2 pr-4 tabular-nums text-muted">
                      {formatPct(a.model_score, 2)}
                    </td>
                    <td className="py-2 pr-4 text-muted">{a.note || "—"}</td>
                    <td className="py-2 text-xs tabular-nums text-muted">
                      {new Date(a.created_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
