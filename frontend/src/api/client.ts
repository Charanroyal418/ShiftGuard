import type {
  AmiPanicFeatureInventoryResponse,
  AmiPanicOverviewResponse,
  EvidenceSearchResponse,
  EvidenceSourcesResponse,
  ExplainResponse,
  GlobalExplanationResponse,
  HealthResponse,
  ModelDetailResponse,
  ModelPerformanceResponse,
  ModelSchemaResponse,
  ModelSummary,
  PredictionRequest,
  PredictionResponse,
  RagEvaluationReport,
  RagQueryResponse,
  ReliabilityEvaluateResponse,
  SystemStatusResponse,
  TaskSummary,
} from "../types/api";

const DEFAULT_BASE_URL = "";
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? DEFAULT_BASE_URL).replace(/\/$/, "");
const API_TIMEOUT_MS = Number(import.meta.env.VITE_API_TIMEOUT_MS ?? 20000);

export class ApiClientError extends Error {
  readonly status: number | null;
  readonly code: string;
  readonly requestId: string | null;
  readonly isTimeout: boolean;

  constructor(
    message: string,
    options: { status?: number | null; code?: string; requestId?: string | null; isTimeout?: boolean } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = options.status ?? null;
    this.code = options.code ?? "network_error";
    this.requestId = options.requestId ?? null;
    this.isTimeout = options.isTimeout ?? false;
  }
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs: number = API_TIMEOUT_MS,
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  const url = `${API_BASE_URL}${path}`;
  try {
    const res = await fetch(url, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init.headers ?? {}),
      },
      signal: controller.signal,
    });

    const contentType = res.headers.get("content-type") ?? "";
    const parsed = contentType.includes("application/json") ? await res.json() : null;

    if (!res.ok) {
      const errObj = parsed?.error ?? {};
      const detailText =
        typeof errObj.message === "string"
          ? errObj.message
          : `Request failed with HTTP ${res.status}`;
      throw new ApiClientError(detailText, {
        status: res.status,
        code: typeof errObj.code === "string" ? errObj.code : `http_${res.status}`,
        requestId: parsed?.request_id ?? res.headers.get("X-Request-ID"),
      });
    }

    return parsed as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError(
        `Backend request timed out after ${Math.round(timeoutMs / 1000)}s.`,
        { code: "request_timeout", isTimeout: true },
      );
    }
    throw new ApiClientError(
      err instanceof Error ? `Unable to reach ShiftGuard API: ${err.message}` : "Unable to reach ShiftGuard API.",
      { code: "backend_unavailable" },
    );
  } finally {
    window.clearTimeout(timer);
  }
}

export const shiftGuardApi = {
  getHealth: () => requestJson<HealthResponse>("/api/v1/health"),
  getSystemStatus: () => requestJson<SystemStatusResponse>("/api/v1/system/status"),
  getTasks: () => requestJson<TaskSummary[]>("/api/v1/tasks"),
  getModels: () => requestJson<ModelSummary[]>("/api/v1/models"),
  getModelDetail: (modelId: string) =>
    requestJson<ModelDetailResponse>(`/api/v1/models/${encodeURIComponent(modelId)}`),
  getModelSchema: (modelId: string) =>
    requestJson<ModelSchemaResponse>(`/api/v1/models/${encodeURIComponent(modelId)}/schema`),
  getModelPerformance: (modelId: string) =>
    requestJson<ModelPerformanceResponse>(`/api/v1/models/${encodeURIComponent(modelId)}/performance`),
  getGlobalExplanation: (modelId: string) =>
    requestJson<GlobalExplanationResponse>(`/api/v1/models/${encodeURIComponent(modelId)}/global-explanation`),
  getEvidenceSources: () => requestJson<EvidenceSourcesResponse>("/api/v1/evidence/sources"),
  getRagEvaluation: () => requestJson<RagEvaluationReport>("/api/v1/evaluation/rag"),
  getAmiPanicOverview: () => requestJson<AmiPanicOverviewResponse>("/api/v1/ami-panic/overview"),
  getAmiPanicFeatures: () => requestJson<AmiPanicFeatureInventoryResponse>("/api/v1/ami-panic/features"),

  // Mutations are NEVER retried automatically to guarantee idempotent single submissions
  submitPrediction: (payload: PredictionRequest) =>
    requestJson<PredictionResponse>("/api/v1/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  evaluateReliability: (payload: { task_id: string; model_version?: string | null; features: Record<string, unknown> }) =>
    requestJson<ReliabilityEvaluateResponse>("/api/v1/reliability/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  explainPrediction: (payload: { task_id: string; model_version?: string | null; features: Record<string, unknown>; top_k_features?: number }) =>
    requestJson<ExplainResponse>("/api/v1/explain", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  searchEvidence: (payload: { query: string; top_k?: number; method?: "hybrid" | "bm25" | "dense" }) =>
    requestJson<EvidenceSearchResponse>("/api/v1/evidence/search", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  queryRag: (payload: { query: string; top_k?: number; method?: "hybrid" | "bm25" | "dense"; retrieval_only?: boolean }) =>
    requestJson<RagQueryResponse>("/api/v1/rag/query", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  downloadAssessmentReportPdf: async (payload: {
    assessment_id: string;
    timestamp_iso: string;
    task_id: string;
    task_name?: string | null;
    model_name?: string | null;
    model_version?: string | null;
    submitted_features: Record<string, unknown>;
    feature_labels?: Record<string, string>;
    feature_units?: Record<string, string>;
    prediction: PredictionResponse;
    reliability: ReliabilityEvaluateResponse | null;
  }): Promise<Blob> => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), API_TIMEOUT_MS);
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/reports/assessment/pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (!res.ok) {
        throw new ApiClientError(`PDF report export failed with HTTP ${res.status}`, {
          status: res.status,
          code: `http_${res.status}`,
        });
      }
      return await res.blob();
    } finally {
      window.clearTimeout(timer);
    }
  },
};
