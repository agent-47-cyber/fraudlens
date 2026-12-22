"use client";

import { useEffect, useState } from "react";
import {
  ModelMetricsResponse,
  fetchJson,
  formatModelName,
  formatMoney,
  formatPct,
} from "@/lib/api";

const MODEL_ORDER = ["logistic_regression", "xgboost", "xgboost_smotenc"];
const MODEL_COLORS: Record<string, string> = {
  logistic_regression: "#94A3B8",
  xgboost: "#F59E0B",
  xgboost_smotenc: "#3B82F6",
};

export default function ModelPage() {
  const [data, setData] = useState<ModelMetricsResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState("xgboost_smotenc");
  const [reviewFee, setReviewFee] = useState(15);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchJson<ModelMetricsResponse>("/model/metrics")
      .then((res) => {
        setData(res);
        setSelectedModel(res.champion_model);
        setReviewFee(res.review_fee || 15);
      })
      .catch((err) =>
        setError(err instanceof Error ? err.message : "Failed to load metrics.")
      );
  }, []);

  if (error) {
    return (
      <div className="rounded-lg border border-fraud/50 bg-fraud/10 p-5 text-sm text-fraud">
        {error}
      </div>
    );
  }
  if (!data) {
    return (
      <div className="py-12 text-center text-sm text-muted">
        Loading model metrics from /model/metrics...
      </div>
    );
  }

  const testRow = data.test[selectedModel];
  const cm = testRow.confusion_matrix;
  const shapEntries = Object.entries(data.global_shap_importance);
  const maxShap = Math.max(...shapEntries.map(([, v]) => v), 0.001);

  // Recompute cost curve interactively for the chosen review fee slider
  const champCurve =
    data.thresholds.models[selectedModel]?.cost_curve ||
    data.thresholds.models[data.champion_model]?.cost_curve ||
    [];
  const recomputedCurve = champCurve.map((pt) => {
    const falseAlarm = pt.fp * reviewFee;
    return {
      threshold: pt.threshold,
      missedFraud: pt.missed_fraud_cost,
      falseAlarm,
      total: pt.missed_fraud_cost + falseAlarm,
      fp: pt.fp,
      fn: pt.fn,
    };
  });
  const bestPoint = recomputedCurve.reduce(
    (best, cur) => (cur.total < best.total ? cur : best),
    recomputedCurve[0] || {
      threshold: testRow.threshold,
      missedFraud: 0,
      falseAlarm: 0,
      total: 0,
      fp: 0,
      fn: 0,
    }
  );
  const maxCurveCost = Math.max(...recomputedCurve.map((p) => p.total), 1);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-ink">
            Model Evaluation &amp; Cost Analysis
          </h1>
          <p className="mt-1 text-sm text-muted">
            Real metrics loaded from metrics.json (chronological split ·{" "}
            {data.splits.test_rows.toLocaleString()} held-out test rows).
          </p>
        </div>
        <span className="rounded-md border border-line bg-elev px-3 py-1.5 text-xs font-medium text-ink">
          Champion: {formatModelName(data.champion_model)}
        </span>
      </div>

      {/* Model comparison table (Held-out Test) */}
      <section className="overflow-x-auto rounded-lg border border-line bg-panel">
        <div className="border-b border-line px-5 py-3">
          <h2 className="text-base font-semibold text-ink">
            Held-Out Test Comparison (fraudTest.csv — evaluated once)
          </h2>
        </div>
        <table className="w-full text-left text-sm">
          <thead className="border-b border-line bg-elev text-xs uppercase tracking-wider text-muted">
            <tr>
              <th className="px-4 py-3">Model</th>
              <th className="px-4 py-3 text-right">PR-AUC</th>
              <th className="px-4 py-3 text-right">Recall @ 90% Prec</th>
              <th className="px-4 py-3 text-right">ROC-AUC</th>
              <th className="px-4 py-3 text-right">Locked Thr</th>
              <th className="px-4 py-3 text-right">Missed Fraud</th>
              <th className="px-4 py-3 text-right">False Alarm</th>
              <th className="px-4 py-3 text-right">Total Cost</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {MODEL_ORDER.filter((m) => data.test[m]).map((m) => {
              const row = data.test[m];
              const isChamp = m === data.champion_model;
              const isSel = m === selectedModel;
              return (
                <tr
                  key={m}
                  onClick={() => setSelectedModel(m)}
                  className={`cursor-pointer transition-colors hover:bg-elev/60 ${
                    isSel ? "bg-elev/80" : ""
                  }`}
                >
                  <td className="px-4 py-3 font-medium text-ink">
                    {formatModelName(m)}
                    {isChamp && (
                      <span className="ml-2 rounded border border-accent/60 bg-accent/10 px-1.5 py-0.5 text-[11px] font-semibold text-accent">
                        Champion
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold tabular-nums text-ink">
                    {row.pr_auc.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-ink">
                    {formatPct(row.recall_at_90_precision, 2)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-muted">
                    {row.roc_auc.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-muted">
                    {row.threshold.toFixed(4)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-fraud">
                    {formatMoney(row.missed_fraud_cost)}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-muted">
                    {formatMoney(row.false_alarm_cost)}
                  </td>
                  <td className="px-4 py-3 text-right font-semibold tabular-nums text-ink">
                    {formatMoney(row.total_cost)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      {/* Confusion matrix + PR Curve */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-lg border border-line bg-panel p-5">
          <h2 className="mb-4 text-base font-semibold text-ink">
            Confusion Matrix — {formatModelName(selectedModel)}
          </h2>
          <div className="grid grid-cols-2 gap-3 tabular-nums">
            <div className="rounded-md border border-line bg-elev p-4">
              <div className="text-xs uppercase text-muted">True Negative</div>
              <div className="mt-1 text-2xl font-semibold text-ink">
                {cm.tn.toLocaleString()}
              </div>
              <div className="text-xs text-muted">Legit cleared</div>
            </div>
            <div className="rounded-md border border-line bg-elev p-4">
              <div className="text-xs uppercase text-muted">False Positive</div>
              <div className="mt-1 text-2xl font-semibold text-ink">
                {cm.fp.toLocaleString()}
              </div>
              <div className="text-xs text-muted">Review false alarms</div>
            </div>
            <div className="rounded-md border border-fraud/40 bg-fraud/[0.06] p-4">
              <div className="text-xs uppercase text-fraud">False Negative</div>
              <div className="mt-1 text-2xl font-semibold text-fraud">
                {cm.fn.toLocaleString()}
              </div>
              <div className="text-xs text-muted">Missed fraud</div>
            </div>
            <div className="rounded-md border border-accent/40 bg-accent/[0.06] p-4">
              <div className="text-xs uppercase text-accent">True Positive</div>
              <div className="mt-1 text-2xl font-semibold text-ink">
                {cm.tp.toLocaleString()}
              </div>
              <div className="text-xs text-muted">Fraud caught</div>
            </div>
          </div>
          <div className="mt-4 flex flex-wrap gap-6 text-sm tabular-nums text-muted">
            <span>Precision: {formatPct(testRow.precision, 2)}</span>
            <span>Recall: {formatPct(testRow.recall, 2)}</span>
            <span>F1: {testRow.f1.toFixed(4)}</span>
          </div>
        </section>

        <section className="rounded-lg border border-line bg-panel p-5">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-base font-semibold text-ink">
              Precision-Recall Curves (Test)
            </h2>
            <div className="flex flex-wrap gap-3 text-xs text-muted">
              {MODEL_ORDER.map((m) => (
                <span key={m} className="flex items-center gap-1.5">
                  <span
                    className="inline-block h-2 w-3 rounded-[1px]"
                    style={{ background: MODEL_COLORS[m] }}
                  />
                  {formatModelName(m)}
                </span>
              ))}
            </div>
          </div>

          <svg viewBox="0 0 460 220" className="h-auto w-full rounded bg-canvas">
            {[0.25, 0.5, 0.75].map((t) => (
              <line
                key={t}
                x1={40}
                y1={190 - t * 170}
                x2={440}
                y2={190 - t * 170}
                stroke="#1A2232"
                strokeWidth={1}
              />
            ))}
            <line x1={40} y1={190} x2={440} y2={190} stroke="#253045" />
            <line x1={40} y1={20} x2={40} y2={190} stroke="#253045" />
            {/* 90% precision line */}
            <line
              x1={40}
              y1={190 - 0.9 * 170}
              x2={440}
              y2={190 - 0.9 * 170}
              stroke="#475569"
              strokeDasharray="4 4"
            />
            {MODEL_ORDER.map((m) => {
              const pts = data.test_pr_curves[m] || [];
              if (!pts.length) return null;
              const pathD = pts
                .map((p, idx) => {
                  const x = 40 + p.recall * 400;
                  const y = 190 - p.precision * 170;
                  return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
                })
                .join(" ");
              return (
                <path
                  key={m}
                  d={pathD}
                  fill="none"
                  stroke={MODEL_COLORS[m]}
                  strokeWidth={m === selectedModel ? 2.8 : 2.0}
                  strokeDasharray={m === "xgboost" ? "5 3" : undefined}
                  opacity={m === selectedModel ? 1 : 0.85}
                />
              );
            })}
            <text x={240} y={212} fill="#8D9AB0" fontSize={11} textAnchor="middle">
              Recall
            </text>
            <text x={14} y={108} fill="#8D9AB0" fontSize={11} textAnchor="middle" transform="rotate(-90 14 108)">
              Precision
            </text>
          </svg>
        </section>
      </div>

      {/* Interactive cost slider */}
      <section className="rounded-lg border border-line bg-panel p-5">
        <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-ink">
              Interactive Review-Fee Cost Slider (Validation Set)
            </h2>
            <p className="text-xs text-muted">
              Cost = sum(missed fraud transaction amounts) + (false alarms × review fee).
            </p>
          </div>
          <label className="flex items-center gap-3 text-sm tabular-nums">
            <span className="text-muted">Review fee:</span>
            <input
              type="range"
              min={5}
              max={100}
              step={5}
              value={reviewFee}
              onChange={(e) => setReviewFee(Number(e.target.value))}
              className="w-40 accent-accent"
            />
            <span className="font-semibold text-ink">${reviewFee}</span>
          </label>
        </div>

        <div className="mb-4 grid gap-3 sm:grid-cols-3 tabular-nums">
          <div className="rounded-md border border-line bg-elev px-4 py-3">
            <div className="text-xs text-muted">Optimal Threshold</div>
            <div className="text-xl font-semibold text-accent">
              {bestPoint.threshold.toFixed(4)}
            </div>
          </div>
          <div className="rounded-md border border-line bg-elev px-4 py-3">
            <div className="text-xs text-muted">Validation Total Cost</div>
            <div className="text-xl font-semibold text-ink">
              {formatMoney(bestPoint.total)}
            </div>
          </div>
          <div className="rounded-md border border-line bg-elev px-4 py-3">
            <div className="text-xs text-muted">Missed / False Alarms</div>
            <div className="text-sm font-medium text-ink">
              {bestPoint.fn} FN ({formatMoney(bestPoint.missedFraud)}) ·{" "}
              {bestPoint.fp} FP ({formatMoney(bestPoint.falseAlarm)})
            </div>
          </div>
        </div>

        <svg viewBox="0 0 600 180" className="h-auto w-full rounded bg-canvas">
          <line x1={50} y1={150} x2={580} y2={150} stroke="#253045" />
          <line x1={50} y1={20} x2={50} y2={150} stroke="#253045" />
          {recomputedCurve.length > 1 && (
            <path
              d={recomputedCurve
                .map((p, idx) => {
                  const x = 50 + (idx / (recomputedCurve.length - 1)) * 530;
                  const y = 150 - (p.total / maxCurveCost) * 125;
                  return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
                })
                .join(" ")}
              fill="none"
              stroke="#3B82F6"
              strokeWidth={2.5}
            />
          )}
          <text x={315} y={172} fill="#8D9AB0" fontSize={11} textAnchor="middle">
            Candidate Threshold (0.01 → 0.99)
          </text>
          <text x={16} y={90} fill="#8D9AB0" fontSize={11} textAnchor="middle" transform="rotate(-90 16 90)">
            USD Cost
          </text>
        </svg>
      </section>

      {/* Global SHAP + Leakage Audit */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-lg border border-line bg-panel p-5">
          <h2 className="mb-4 text-base font-semibold text-ink">
            Global SHAP Importance (mean |contrib|)
          </h2>
          <div className="space-y-2.5">
            {shapEntries.map(([feat, val]) => (
              <div key={feat} className="space-y-1">
                <div className="flex justify-between text-sm">
                  <span className="font-mono text-xs text-ink">{feat}</span>
                  <span className="tabular-nums text-xs text-muted">
                    {val.toFixed(3)}
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-sm bg-elev">
                  <div
                    className="h-full bg-accent"
                    style={{ width: `${(val / maxShap) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-lg border border-line bg-panel p-5">
          <h2 className="mb-4 text-base font-semibold text-ink">
            Leakage Audit &amp; Chronological Splits
          </h2>
          <div className="space-y-3 text-sm">
            <div className="rounded-md border border-line bg-elev p-3">
              <div className="text-xs uppercase text-muted">Audit Status</div>
              <div className="mt-1 font-medium text-ink">
                {data.leakage_audit.suspicious_near_perfect
                  ? "WARNING: Near-perfect score detected"
                  : "PASSED"}
              </div>
              <p className="mt-1 text-xs text-muted">
                {data.leakage_audit.notes}
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3 tabular-nums text-xs">
              <div className="rounded border border-line bg-elev p-3">
                <div className="text-muted">Train (80%)</div>
                <div className="mt-0.5 text-base font-semibold text-ink">
                  {data.splits.train_rows.toLocaleString()}
                </div>
                <div className="text-muted">
                  Fraud {formatPct(data.splits.train_fraud_rate, 3)}
                </div>
              </div>
              <div className="rounded border border-line bg-elev p-3">
                <div className="text-muted">Early Stop (10%)</div>
                <div className="mt-0.5 text-base font-semibold text-ink">
                  {data.splits.val_early_rows.toLocaleString()}
                </div>
                <div className="text-muted">
                  Fraud {formatPct(data.splits.val_early_fraud_rate, 3)}
                </div>
              </div>
              <div className="rounded border border-line bg-elev p-3">
                <div className="text-muted">Threshold (10%)</div>
                <div className="mt-0.5 text-base font-semibold text-ink">
                  {data.splits.val_thresh_rows.toLocaleString()}
                </div>
                <div className="text-muted">
                  Fraud {formatPct(data.splits.val_thresh_fraud_rate, 3)}
                </div>
              </div>
              <div className="rounded border border-line bg-elev p-3">
                <div className="text-muted">Final Test (once)</div>
                <div className="mt-0.5 text-base font-semibold text-ink">
                  {data.splits.test_rows.toLocaleString()}
                </div>
                <div className="text-muted">
                  Fraud {formatPct(data.splits.test_fraud_rate, 3)}
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
