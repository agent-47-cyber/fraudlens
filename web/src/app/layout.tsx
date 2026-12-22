import type { Metadata } from "next";
import "./globals.css";
import { Shell } from "@/components/Shell";

export const metadata: Metadata = {
  title: "FraudLens — Explainable Fraud Detection Console",
  description:
    "Analyst console for explainable credit card fraud detection using XGBoost SHAP and a self-hosted open model (Qwen3 8B). Uses simulated Sparkov transaction data.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-canvas text-ink">
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
