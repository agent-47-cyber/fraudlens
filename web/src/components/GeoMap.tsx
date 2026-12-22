"use client";

import { HistoryItem } from "@/lib/api";

interface Point {
  lat: number;
  lon: number;
  label: string;
  kind: "cardholder" | "merchant" | "history";
}

export function GeoMap({
  lat,
  lon,
  merchLat,
  merchLon,
  distanceKm,
  decision,
  history,
}: {
  lat: number;
  lon: number;
  merchLat: number;
  merchLon: number;
  distanceKm: number;
  decision: "flag" | "approve";
  history: HistoryItem[];
}) {
  const pts: Point[] = [
    { lat, lon, label: "Cardholder", kind: "cardholder" },
    { lat: merchLat, lon: merchLon, label: "Merchant", kind: "merchant" },
  ];
  for (const h of history.slice(-6)) {
    if (h.merch_lat !== null && h.merch_long !== null) {
      pts.push({
        lat: h.merch_lat,
        lon: h.merch_long,
        label: h.merchant,
        kind: "history",
      });
    }
  }

  const lats = pts.map((p) => p.lat);
  const lons = pts.map((p) => p.lon);
  const rawMinLat = Math.min(...lats);
  const rawMaxLat = Math.max(...lats);
  const rawMinLon = Math.min(...lons);
  const rawMaxLon = Math.max(...lons);

  const padLat = Math.max((rawMaxLat - rawMinLat) * 0.3, 0.25);
  const padLon = Math.max((rawMaxLon - rawMinLon) * 0.3, 0.25);
  const minLat = rawMinLat - padLat;
  const maxLat = rawMaxLat + padLat;
  const minLon = rawMinLon - padLon;
  const maxLon = rawMaxLon + padLon;

  const W = 520;
  const H = 260;
  const project = (pLat: number, pLon: number) => {
    const x = ((pLon - minLon) / (maxLon - minLon)) * (W - 60) + 30;
    const y = H - (((pLat - minLat) / (maxLat - minLat)) * (H - 60) + 30);
    return { x, y };
  };

  const c = project(lat, lon);
  const m = project(merchLat, merchLon);
  const accentStroke = decision === "flag" ? "#EF4444" : "#3B82F6";

  return (
    <section className="rounded-lg border border-line bg-panel p-5">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold text-ink">
          Cardholder to Merchant Map
        </h2>
        <span className="tabular-nums text-sm font-medium text-ink">
          {distanceKm.toFixed(1)} km
        </span>
      </div>

      <div className="overflow-hidden rounded-md border border-line bg-canvas">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full"
          role="img"
          aria-label={`Coordinate map showing ${distanceKm.toFixed(1)} km between cardholder and merchant`}
        >
          {/* Subtle coordinate grid */}
          {[0.2, 0.4, 0.6, 0.8].map((t) => (
            <g key={t}>
              <line
                x1={0}
                y1={H * t}
                x2={W}
                y2={H * t}
                stroke="#1A2232"
                strokeWidth={1}
              />
              <line
                x1={W * t}
                y1={0}
                x2={W * t}
                y2={H}
                stroke="#1A2232"
                strokeWidth={1}
              />
            </g>
          ))}

          {/* Prior merchant locations */}
          {pts
            .filter((p) => p.kind === "history")
            .map((p, idx) => {
              const xy = project(p.lat, p.lon);
              return (
                <circle
                  key={`${p.label}-${idx}`}
                  cx={xy.x}
                  cy={xy.y}
                  r={4}
                  fill="#475569"
                  opacity={0.75}
                />
              );
            })}

          {/* Distance vector */}
          <line
            x1={c.x}
            y1={c.y}
            x2={m.x}
            y2={m.y}
            stroke={accentStroke}
            strokeWidth={2}
            strokeDasharray="6 4"
          />

          {/* Cardholder */}
          <circle cx={c.x} cy={c.y} r={7} fill="#3B82F6" />
          <text
            x={Math.min(W - 88, Math.max(12, c.x + 11))}
            y={Math.max(20, c.y - 6)}
            fill="#E6ECF5"
            fontSize={12}
            fontWeight={600}
          >
            Cardholder
          </text>

          {/* Current merchant */}
          <circle cx={m.x} cy={m.y} r={7} fill={accentStroke} />
          <text
            x={Math.min(W - 76, Math.max(12, m.x + 11))}
            y={Math.min(H - 12, m.y + 16)}
            fill={accentStroke}
            fontSize={12}
            fontWeight={600}
          >
            Merchant
          </text>
        </svg>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-3 text-xs text-muted tabular-nums">
        <div>
          <span className="text-ink">Home:</span> {lat.toFixed(3)},{" "}
          {lon.toFixed(3)}
        </div>
        <div>
          <span className="text-ink">Merchant:</span> {merchLat.toFixed(3)},{" "}
          {merchLon.toFixed(3)}
        </div>
      </div>
    </section>
  );
}
