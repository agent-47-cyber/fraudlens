"use client";

import { ShapReason, readableCategory } from "@/lib/api";

export function ShapChart({
  reasons,
  title = "Top SHAP Feature Contributions",
}: {
  reasons: ShapReason[];
  title?: string;
}) {
  const maxAbs = Math.max(
    ...reasons.map((r) => Math.abs(r.shap_value)),
    0.001
  );

  return (
    <section className="rounded-lg border border-line bg-panel p-5">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold text-ink">{title}</h2>
        <div className="flex items-center gap-4 text-xs text-muted">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-fraud" />
            Raises risk
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-accent" />
            Lowers risk
          </span>
        </div>
      </div>

      <div className="space-y-4">
        {reasons.map((r) => {
          const pct = Math.min(100, (Math.abs(r.shap_value) / maxAbs) * 100);
          const isRisk = r.direction === "increases_risk";
          return (
            <div key={r.feature} className="space-y-1.5">
              <div className="flex items-baseline justify-between gap-3 text-sm">
                <span className="font-medium text-ink">
                  {r.feature}
                  <span className="ml-2 font-normal text-muted">
                    ({r.feature === "category" ? readableCategory(String(r.value)) : String(r.value)})
                  </span>
                </span>
                <span
                  className={`tabular-nums font-medium ${
                    isRisk ? "text-fraud" : "text-accent"
                  }`}
                >
                  {r.shap_value > 0 ? "+" : ""}
                  {r.shap_value.toFixed(3)}
                </span>
              </div>

              <div className="grid h-3 w-full grid-cols-2 overflow-hidden rounded-sm bg-elev">
                <div className="flex justify-end border-r border-line">
                  {!isRisk && (
                    <div
                      className="h-full bg-accent"
                      style={{ width: `${pct}%` }}
                    />
                  )}
                </div>
                <div className="flex justify-start">
                  {isRisk && (
                    <div
                      className="h-full bg-fraud"
                      style={{ width: `${pct}%` }}
                    />
                  )}
                </div>
              </div>

              <p className="text-xs text-muted">{r.description}</p>
            </div>
          );
        })}
      </div>
    </section>
  );
}
