const API_BASE = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000';

export type RiskBand = 'low' | 'medium' | 'high' | 'critical';
export type AlertStatus = 'new' | 'reviewed' | 'confirmed_fraud' | 'false_positive';

export interface RiskDistribution {
  low: number;
  medium: number;
  high: number;
  critical: number;
}

export interface MetricsSummary {
  total_transactions: number;
  high_risk_transactions: number;
  high_risk_rate: number;
  suspicious_transaction_value: number;
  risk_distribution: RiskDistribution;
}

export interface Transaction {
  event_id: string;
  event_time: string;
  amount: number;
  currency: string;
  category: string;
  fraud_probability: number;
  anomaly_score: number;
  behavior_deviation_score: number | null;
  behavior_components: Record<string, number | boolean | null>;
  risk_score: number;
  risk_band: RiskBand;
  explanation: {
    explained_output: string;
    expected_value: number;
    top_features: Array<{
      feature: string;
      contribution: number;
      direction: string;
    }>;
  } | null;
  source: string;
  model_version: string;
  profile_summary: {
    history_count: number;
    mean_amount: number;
    typical_hour: number;
    common_category: string;
  } | null;
}

export interface Alert {
  id: number;
  status: AlertStatus;
  severity: RiskBand;
  review_note: string | null;
  created_at: string;
  transaction: Transaction;
}

export interface ModelMetrics {
  model_version: string;
  model: string;
  calibration: {
    method: string;
    test_metrics: {
      roc_auc: number;
      pr_auc_average_precision: number;
      brier_score: number;
      risk_band_metrics: Record<
        string,
        { precision: number; recall: number; alert_count: number }
      >;
    };
  };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...init?.headers,
    },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  summary: () => request<MetricsSummary>('/api/v1/metrics/summary'),
  alerts: () => request<{ items: Alert[] }>('/api/v1/alerts?limit=20'),
  modelMetrics: () => request<ModelMetrics>('/api/v1/models/metrics'),
  reviewAlert: (id: number, status: AlertStatus) =>
    request(`/api/v1/alerts/${id}`, {
      method: 'PATCH',
      body: JSON.stringify({ status }),
    }),
  score: (payload: {
    event_id: string;
    event_time: string;
    amount: number;
    currency: string;
    category: string;
    profile_id: string;
    source: 'api';
  }) =>
    request<Transaction>('/api/v1/transactions/score', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
