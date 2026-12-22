"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { API_BASE, AgentStep, InvestigateResponse } from "@/lib/api";

export function InvestigatorPanel({
  caseId,
  autoRun = false,
  onComplete,
}: {
  caseId: string;
  autoRun?: boolean;
  onComplete?: () => void;
}) {
  const [running, setRunning] = useState(false);
  const [steps, setSteps] = useState<AgentStep[]>([]);
  const [result, setResult] = useState<InvestigateResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const autoRanRef = useRef(false);
  const esRef = useRef<EventSource | null>(null);

  const runInvestigation = useCallback(() => {
    esRef.current?.close();
    setRunning(true);
    setSteps([]);
    setResult(null);
    setError(null);

    const es = new EventSource(`${API_BASE}/investigate/${encodeURIComponent(caseId)}/stream`);
    esRef.current = es;

    es.addEventListener("step", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as AgentStep;
        setSteps((prev) => [...prev, parsed]);
      } catch {
        // ignore malformed frame
      }
    });

    es.addEventListener("report", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as InvestigateResponse;
        setResult(parsed);
        setSteps(parsed.steps);
        setRunning(false);
        es.close();
        onComplete?.();
      } catch {
        setError("Failed to parse final investigation report.");
        setRunning(false);
        es.close();
      }
    });

    es.addEventListener("error", () => {
      if (es.readyState === EventSource.CLOSED) return;
      setError("Investigation stream interrupted or rate limit reached.");
      setRunning(false);
      es.close();
    });
  }, [caseId, onComplete]);

  useEffect(() => {
    if (autoRun && !autoRanRef.current) {
      autoRanRef.current = true;
      runInvestigation();
    }
    return () => {
      esRef.current?.close();
    };
  }, [autoRun, runInvestigation]);

  return (
    <section className="rounded-lg border border-line bg-panel p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-ink">AI Investigator</h2>
          <p className="text-xs text-muted">
            Tool steps and grounded report only. The model score is never altered.
          </p>
        </div>
        <button
          type="button"
          onClick={runInvestigation}
          disabled={running}
          className="rounded-md bg-accent px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-blue-500 disabled:opacity-50"
        >
          {running ? "Investigating..." : result ? "Re-run Investigate" : "Investigate"}
        </button>
      </div>

      {error && (
        <div className="mb-4 rounded-md border border-fraud/50 bg-fraud/10 px-4 py-3 text-sm text-fraud">
          {error}
        </div>
      )}

      {running && steps.length === 0 && (
        <div className="mb-4 rounded-md border border-line bg-elev px-3 py-2 text-xs text-muted">
          Waiting for self-hosted open model to call tools...
        </div>
      )}

      {steps.length > 0 && (
        <div className="mb-4 space-y-2">
          <div className="text-xs font-medium uppercase tracking-wider text-muted">
            Agent Tool Calls
          </div>
          {steps.map((s, idx) => (
            <div
              key={`${s.tool}-${idx}`}
              className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-line bg-elev px-3 py-2 text-sm"
            >
              <div className="flex items-center gap-2">
                <span className="font-mono text-xs text-accent">{s.tool}()</span>
                {(s.source === "system" || s.note) && (
                  <span className="rounded border border-line bg-canvas px-1.5 py-0.5 text-[10px] font-medium text-muted">
                    {s.note || "added by system"}
                  </span>
                )}
              </div>
              <span className="text-ink">{s.summary}</span>
            </div>
          ))}
        </div>
      )}

      {result && (
        <div className="space-y-4 rounded-md border border-line bg-canvas p-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="rounded border border-line bg-elev px-2 py-0.5 font-medium text-ink">
              {result.source_label}
            </span>
            <span className="rounded border border-line bg-elev px-2 py-0.5 text-muted">
              {result.numeric_check_passed ? "Numbers verified" : "Template fallback"}
            </span>
            {result.tools_called_by_model && (
              <span className="rounded border border-line bg-elev px-2 py-0.5 text-muted">
                {result.tools_added_by_system && result.tools_added_by_system.length > 0
                  ? `${result.tools_called_by_model.length}/3 called by model, ${result.tools_added_by_system.length} added by system`
                  : `${result.tools_called_by_model.length}/3 tools called by model`}
              </span>
            )}
            {result.generated_at && (
              <span className="text-muted tabular-nums">
                {new Date(result.generated_at).toLocaleString()}
              </span>
            )}
          </div>

          <div>
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-muted">
              Summary
            </h3>
            <p className="text-sm text-ink">{result.report.summary}</p>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="rounded-md border border-fraud/30 bg-fraud/[0.04] p-3">
              <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-fraud">
                Evidence for Fraud
              </h3>
              <ul className="list-disc space-y-1 pl-5 text-sm text-ink">
                {result.report.evidence_for_fraud.map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            </div>

            <div className="rounded-md border border-line bg-elev p-3">
              <h3 className="mb-1.5 text-xs font-semibold uppercase tracking-wider text-accent">
                Evidence Against
              </h3>
              <ul className="list-disc space-y-1 pl-5 text-sm text-ink">
                {result.report.evidence_against.map((item, i) => (
                  <li key={i}>{item}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="rounded-md border border-line bg-elev px-3 py-2.5">
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-muted">
              Recommendation
            </h3>
            <p className="text-sm text-ink">{result.report.recommendation}</p>
          </div>
        </div>
      )}

      {!running && !result && steps.length === 0 && !error && (
        <p className="text-sm text-muted">
          Click <span className="text-ink">Investigate</span> to run card_history,
          shap_reasons, and similar_cases step by step.
        </p>
      )}
    </section>
  );
}
