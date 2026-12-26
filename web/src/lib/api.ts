export const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export const SIMULATED_NOTICE =
  "Simulated data: Sparkov synthetic credit card transactions (Kaggle kartik2112/fraud-detection). For portfolio and educational use only.";

export const CATEGORIES = [
  "entertainment",
  "food_dining",
  "gas_transport",
  "grocery_net",
  "grocery_pos",
  "health_fitness",
  "home",
  "kids_pets",
  "misc_net",
  "misc_pos",
  "personal_care",
  "shopping_net",
  "shopping_pos",
  "travel",
];

export const READABLE_CATEGORIES: Record<string, string> = {
  entertainment: "entertainment",
  food_dining: "food and dining",
  gas_transport: "gas and transport",
  grocery_net: "online grocery",
  grocery_pos: "in-store grocery",
  health_fitness: "health and fitness",
  home: "home goods",
  kids_pets: "kids and pets",
  misc_net: "online miscellaneous",
  misc_pos: "in-store miscellaneous",
  personal_care: "personal care",
  shopping_net: "online shopping",
  shopping_pos: "in-store shopping",
  travel: "travel",
};

export function readableCategory(cat: string | null | undefined): string {
  const key = String(cat || "").trim();
  return READABLE_CATEGORIES[key] || key.replace(/_/g, " ");
}

export function cleanMerchantName(merchant: string | null | undefined): string {
  return String(merchant || "").trim().replace(/^fraud_/i, "");
}

export interface ShapReason {
  feature: string;
  value: string | number | null;
  shap_value: number;
  direction: "increases_risk" | "decreases_risk";
  description: string;
}

export interface HistoryItem {
  trans_date_trans_time: string;
  unix_time: number;
  amt: number;
  category: string;
  merchant: string;
  lat: number | null;
  long: number | null;
  merch_lat: number | null;
  merch_long: number | null;
}

export interface CardHistory {
  card_id: string;
  prior_tx_count: number;
  past_avg_amt: number;
  past_max_amt: number;
  tx_count_1h: number;
  tx_count_24h: number;
  secs_since_last_tx: number | null;
  recent_transactions: HistoryItem[];
}

export interface FeedCase {
  case_id: string;
  card_id: string;
  unix_time: number;
  trans_date_trans_time: string;
  merchant: string;
  category: string;
  amt: number;
  distance_km: number;
  risk_score: number;
  threshold: number;
  decision: "flag" | "approve";
  actual_label_simulated: number;
  demo_step?: string;
}

export interface AuditEntry {
  id: number;
  case_id: string;
  action: "approve" | "block";
  analyst: string;
  note: string;
  model_score: number;
  created_at: string;
}

export interface CaseDetail extends FeedCase {
  dob: string;
  lat: number;
  long: number;
  merch_lat: number;
  merch_long: number;
  champion_model: string;
  features: Record<string, number | string>;
  top_reasons: ShapReason[];
  all_shap: ShapReason[];
  bias: number;
  card_history: CardHistory;
  audit_history: AuditEntry[];
  public_demo?: boolean;
  simulated_data_notice: string;
}

export interface ScoreResponse {
  risk_score: number;
  threshold: number;
  decision: "flag" | "approve";
  champion_model: string;
  features: Record<string, number | string>;
  top_reasons: ShapReason[];
  simulated_data_notice: string;
}

export interface AgentStep {
  tool: string;
  status: "ok" | "error";
  source?: "model" | "system";
  note?: string | null;
  summary: string;
  result: Record<string, unknown>;
}

export interface InvestigateResponse {
  case_id: string;
  risk_score: number;
  threshold: number;
  decision: "flag" | "approve";
  mode_used: "live" | "saved" | "template";
  source_label: string;
  model_name: string | null;
  generated_at: string | null;
  fallback: boolean;
  numeric_check_passed: boolean;
  retries_used: number;
  human_decision_required: boolean;
  tools_called_by_model?: string[];
  tools_added_by_system?: string[];
  steps: AgentStep[];
  report: {
    summary: string;
    evidence_for_fraud: string[];
    evidence_against: string[];
    recommendation: string;
  };
  simulated_data_notice: string;
}

export interface ModelMetricRow {
  threshold: number;
  review_fee: number;
  pr_auc: number;
  roc_auc: number;
  recall_at_90_precision: number;
  recall_at_90_precision_threshold: number;
  precision: number;
  recall: number;
  f1: number;
  alert_rate: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  missed_fraud_cost: number;
  false_alarm_cost: number;
  total_cost: number;
}

export interface CostCurvePoint {
  threshold: number;
  missed_fraud_cost: number;
  false_alarm_cost: number;
  total_cost: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ModelMetricsResponse {
  simulated_data_notice: string;
  trained_at_utc: string;
  dataset: string;
  champion_model: string;
  review_fee: number;
  splits: {
    train_rows: number;
    train_fraud_rate: number;
    val_early_rows: number;
    val_early_fraud_rate: number;
    val_thresh_rows: number;
    val_thresh_fraud_rate: number;
    test_rows: number;
    test_fraud_rate: number;
  };
  validation: Record<string, ModelMetricRow>;
  test: Record<string, ModelMetricRow>;
  test_pr_curves: Record<string, { recall: number; precision: number }[]>;
  global_shap_importance: Record<string, number>;
  leakage_audit: {
    forbidden_columns_present: string[];
    monotonic_split_boundaries: boolean;
    val_pr_auc: number;
    suspicious_near_perfect: boolean;
    notes: string;
  };
  thresholds: {
    champion_model: string;
    default_review_fee: number;
    champion_threshold: number;
    models: Record<
      string,
      {
        best_threshold: number;
        best_total_cost: number;
        cost_curve: CostCurvePoint[];
        optimal_by_review_fee: Record<
          string,
          { threshold: number; total_cost: number }
        >;
      }
    >;
  };
}

export interface HealthResponse {
  status: string;
  champion_model: string;
  default_threshold: number;
  llm_mode: string;
  llm_model: string;
  public_demo?: boolean;
  saved_reports_count: number;
  simulated_data_notice: string;
}

export async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!resp.ok) {
    const errText = await resp.text().catch(() => "");
    throw new Error(`API ${resp.status}: ${errText || resp.statusText}`);
  }
  return resp.json() as Promise<T>;
}

export function formatMoney(n: number): string {
  return `$${Number(n || 0).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function formatPct(n: number, digits = 1): string {
  return `${(Number(n || 0) * 100).toFixed(digits)}%`;
}

export function formatModelName(name: string): string {
  if (name === "logistic_regression") return "Logistic Regression";
  if (name === "xgboost") return "XGBoost";
  if (name === "xgboost_smotenc") return "XGBoost + SMOTENC";
  return name;
}
