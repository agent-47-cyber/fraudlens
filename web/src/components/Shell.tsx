"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { fetchJson, HealthResponse, SIMULATED_NOTICE } from "@/lib/api";

export function Shell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let active = true;
    fetchJson<HealthResponse>("/health")
      .then((h) => {
        if (active) {
          setHealth(h);
          setOffline(false);
        }
      })
      .catch(() => {
        if (active) setOffline(true);
      });
    return () => {
      active = false;
    };
  }, [pathname]);

  const navItems = [
    { href: "/", label: "Live Feed" },
    { href: "/model", label: "Model" },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-canvas text-ink">
      <header className="sticky top-0 z-30 border-b border-line bg-panel">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-6">
            <Link
              href="/"
              className="text-lg font-semibold tracking-tight text-ink"
            >
              Fraud<span className="text-accent">Lens</span>
            </Link>
            <nav className="flex items-center gap-1" aria-label="Main">
              {navItems.map((item) => {
                const isActive =
                  item.href === "/"
                    ? pathname === "/" || pathname.startsWith("/cases/")
                    : pathname.startsWith(item.href);
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                      isActive
                        ? "bg-elev text-ink border border-line"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    {item.label}
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
            <span className="rounded-md border border-line bg-elev px-2.5 py-1 font-medium text-muted">
              Simulated Data
            </span>
            {health?.public_demo && (
              <span className="rounded-md border border-accent/50 bg-elev px-2.5 py-1 font-medium text-accent">
                Public Demo
              </span>
            )}
            {health ? (
              <span className="rounded-md border border-line bg-elev px-2.5 py-1 tabular-nums text-ink">
                {health.champion_model} · LLM: {health.llm_mode}
                {health.llm_mode === "live" ? ` (${health.llm_model})` : ""}
              </span>
            ) : offline ? (
              <span className="rounded-md border border-fraud/50 bg-fraud/10 px-2.5 py-1 text-fraud">
                API Offline
              </span>
            ) : (
              <span className="rounded-md border border-line bg-elev px-2.5 py-1">
                Connecting...
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        {children}
      </main>

      <footer className="border-t border-line bg-panel">
        <div className="mx-auto flex max-w-7xl flex-col gap-1 px-4 py-4 text-sm text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <p>{SIMULATED_NOTICE}</p>
          <p className="tabular-nums text-xs">
            Model never blocks automatically · Human decision required
          </p>
        </div>
      </footer>
    </div>
  );
}
