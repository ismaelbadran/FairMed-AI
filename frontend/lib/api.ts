import type * as T from "./types";
import { he, heDeep } from "./he";

// Base URL comes from the environment (see .env.example); never hard-coded in components.
export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8765").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(public kind: "network" | "http", message: string, public status?: number, public details?: { field: string; problem: string }[] | null) {
    super(message);
  }
}

async function request<R>(path: string, init?: RequestInit & { signal?: AbortSignal }): Promise<R> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) }, cache: "no-store" });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("network", "לא ניתן להתחבר לשרת (Backend). ודאו שהשרת רץ ושכתובת ה־API נכונה.");
  }
  if (!res.ok) {
    let body: T.ApiErrorBody | null = null;
    try { body = await res.json(); } catch { /* not json */ }
    throw new ApiError("http", body?.error?.message ? he(body.error.message) : `שגיאת שרת (${res.status})`, res.status, body?.error?.details ? body.error.details.map((d) => ({ ...d, problem: he(d.problem) })) : null);
  }
  return heDeep((await res.json()) as R);
}

const q = (p: Record<string, string | undefined>) => {
  const s = new URLSearchParams(Object.entries(p).filter(([, v]) => v !== undefined) as [string, string][]).toString();
  return s ? `?${s}` : "";
};

export const api = {
  health: (signal?: AbortSignal) => request<T.Health>("/api/health", { signal }),
  datasetSummary: () => request<T.DatasetSummary>("/api/dataset/summary"),
  distributions: () => request<T.Distributions>("/api/dataset/distributions"),
  schema: () => request<T.Schema>("/api/dataset/schema"),
  correlation: () => request<T.Correlation>("/api/dataset/correlation"),
  groups: () => request<T.Groups>("/api/dataset/groups"),
  missing: () => request<T.Missing>("/api/dataset/missing"),
  models: () => request<T.ModelsList>("/api/models"),
  comparison: (split: T.SplitName) => request<T.Comparison>(`/api/models/comparison${q({ split })}`),
  metrics: (id: string, split: T.SplitName) => request<T.ModelMetrics>(`/api/models/${id}/metrics${q({ split })}`),
  fairness: (id: string, split: T.SplitName) => request<T.ModelFairness>(`/api/models/${id}/fairness${q({ split })}`),
  fairnessCi: (id: string, split: T.SplitName) => request<T.FairnessCI>(`/api/models/${id}/fairness-ci${q({ split })}`),
  confusion: (id: string, split: T.SplitName) => request<T.Confusion>(`/api/models/${id}/confusion-matrix${q({ split })}`),
  curves: (id: string, split: T.SplitName) => request<T.Curves>(`/api/models/${id}/curves${q({ split })}`),
  trainDist: (id: string) => request<T.TrainDist>(`/api/models/${id}/training-distribution`),
  research: () => request<T.ResearchSummary>("/api/research/summary"),
  presets: () => request<{ presets: Record<string, Record<string, { default: number; thresholds: Record<string, number>; status: string }>>; note: string }>("/api/experiments/presets"),
  sweep: (id: string) => request<{ points: T.SweepPoint[] }>(`/api/experiments/sweep${q({ model_id: id })}`),
  predict: (model_id: string, patient: T.PatientInput) => request<T.PredictResult>("/api/predict", { method: "POST", body: JSON.stringify({ model_id, patient }) }),
  explain: (model_id: string, patient: T.PatientInput, signal?: AbortSignal) => request<T.ExplainResult>("/api/predict/explain", { method: "POST", body: JSON.stringify({ model_id, patient }), signal }),
  finalSummary: () => request<T.FinalSummary>("/api/final/summary"),
  chosenSummary: () => request<T.ChosenSummary>("/api/chosen/summary"),
  predictCompare: (patient: T.PatientInput) => request<T.CompareResult>("/api/predict/compare", { method: "POST", body: JSON.stringify({ patient }) }),
  experiment: (body: T.ExperimentRequest, signal?: AbortSignal) => request<T.ExperimentResult>("/api/experiments/threshold", { method: "POST", body: JSON.stringify(body), signal }),
};

