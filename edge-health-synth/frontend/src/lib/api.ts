import type {
  DatasetPreview,
  DatasetSummary,
  DeploymentRecommendationRequest,
  DeploymentRecommendationResponse,
  ExperimentCreate,
  ExperimentResults,
  ExperimentSummary,
  JobStatus,
  SyntheticSample
} from "./types";

export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
const REQUEST_TIMEOUT_MS = 15_000;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      headers: init?.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
      ...init,
      signal: init?.signal ?? controller.signal
    });
    if (!response.ok) {
      const text = await response.text();
      throw new Error(text || `Request failed: ${response.status}`);
    }
    return response.json() as Promise<T>;
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("Request timed out. Please check that the FastAPI backend is running and responsive.");
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

export const api = {
  datasets: (search?: string) =>
    request<DatasetSummary[]>(`/api/datasets${search ? `?search=${encodeURIComponent(search)}` : ""}`),
  datasetPreview: (id: string, split = "train", index = 0) =>
    request<DatasetPreview>(`/api/datasets/${id}/preview?split=${split}&index=${index}`),
  uploadDataset: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DatasetSummary>("/api/datasets", { method: "POST", body: form });
  },
  deleteDataset: (id: string) => request<{ status: string }>(`/api/datasets/${id}`, { method: "DELETE" }),
  experiments: () => request<ExperimentSummary[]>("/api/experiments"),
  createExperiment: (payload: ExperimentCreate) =>
    request<JobStatus>("/api/experiments", { method: "POST", body: JSON.stringify(payload) }),
  results: (id: string) => request<ExperimentResults>(`/api/results/${id}`),
  synthetic: (id: string, index = 0) => request<SyntheticSample>(`/api/synthetic/${id}?index=${index}`),
  history: () => request<ExperimentSummary[]>("/api/history"),
  jobs: () => request<JobStatus[]>("/api/jobs"),
  job: (id: string) => request<JobStatus>(`/api/jobs/${id}`),
  deploymentRecommendation: (payload: DeploymentRecommendationRequest) =>
    request<DeploymentRecommendationResponse>("/api/deployment-recommendation", {
      method: "POST",
      body: JSON.stringify(payload)
    })
};
