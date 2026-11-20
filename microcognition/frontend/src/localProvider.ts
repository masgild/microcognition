import type {
  AnalysisKind,
  DatasetFormat,
  DatasetStep,
  Length,
  Mode,
  Tone,
} from "./workspace";

export type FormOptions =
  | { mode: "email"; length: Length; tone: Tone }
  | { mode: "analyze"; length: Length; kind: AnalysisKind }
  | { mode: "dataset"; step: DatasetStep; format: DatasetFormat };

export type DocumentManifest = {
  id: string;
  hash: string;
  filename: string;
  pages: number;
  index_status: "pending" | "complete" | "failed";
  ocr_needed: boolean;
  sections: { heading: string; page_start: number; page_end: number }[];
  concepts: string[];
  knowledge: Record<string, unknown>;
  metadata: Record<string, unknown>;
};

export type PdfExtraction = {
  filename: string;
  page_count: number;
  manifest: DocumentManifest;
  chunk_count: number;
  cached: boolean;
  ocr_needed: boolean;
  preview_text: string;
};

export type DatasetRecommendation = {
  name: string;
  learning_objective: string;
  input_format: string;
  target_output_format: string;
  concepts: string[];
  difficulty: string;
  verification_method: string;
  limitations: string;
  example: Record<string, unknown>;
  rank_score?: number;
};

export type DatasetJob = {
  job_id: string;
  conversation_id: string;
  objective: string;
  document: DocumentManifest;
  workflow: {
    phase: string;
    completed_steps: string[];
    pending_steps: string[];
    current_step: string | null;
    selected_dataset_type: string | null;
  };
  progress: {
    target_examples: number;
    batch_size: number;
    preview_size: number;
    max_retries: number;
    generated: number;
    accepted: number;
    rejected: number;
    last_completed_batch: number;
    next_chunk_index: number;
  };
  budget: {
    total_tokens: number;
    consumed_tokens: number;
    reserved_tokens: number;
    remaining_tokens: number;
    calls: number;
  };
  prompt: string;
  format: DatasetFormat;
  plan: Record<string, unknown>;
  recommendations: DatasetRecommendation[];
  preview_examples: Record<string, unknown>[];
  accepted_examples: Record<string, unknown>[];
  rejected_examples: Record<string, unknown>[];
  errors: { error: string; chunk?: number; at: number }[];
  status: "pending" | "running" | "paused" | "completed" | "failed";
  updated_at: number;
};

export type DatasetExport = {
  train_jsonl: string;
  eval_jsonl: string;
  manifest: Record<string, unknown>;
};
export type HistoryItem = {
  skill?: string;
  revision?: number;
  role: "assistant" | "user";
  content: string;
  source?: string;
  mode: Mode;
};
export type Dialogue = {
  active_mode: Mode;
  history: HistoryItem[];
  current_objective: string | null;
  status: string;
  iterations: number;
};
export type Event = {
  component: string;
  event: string;
  elapsed_ms: number;
  timestamp: number;
  data: unknown;
};
export type Run = {
  state: Dialogue;
  status: string;
  response: string | null;
  elapsed_ms: number;
  trace: Event[];
  decisions: string[];
  counts: Record<string, number>;
};
export type Settings = Record<string, number | null>;
export type Metadata = {
  ready: boolean;
  models: Record<string, { checkpoint: string }>;
  load_ms: number;
  defaults: Settings;
  policies: Record<Mode, { temperature: number; max_tokens: number }>;
};

export interface InferenceProvider {
  status(signal?: AbortSignal): Promise<Metadata>;
  history(id: string): Promise<Dialogue>;
  clear(id: string): Promise<unknown>;
  extractPdf(
    file: File,
    signal?: AbortSignal,
  ): Promise<PdfExtraction>;
  recommendDatasets(
    docHash: string,
    totalTokens?: number,
    reservedTokens?: number,
    signal?: AbortSignal,
  ): Promise<{
    recommendations: DatasetRecommendation[];
    budget: DatasetJob["budget"];
    cached: boolean;
  }>;
  createDatasetJob(
    payload: {
      conversation_id: string;
      doc_hash: string;
      selected_dataset_type: string;
      prompt: string;
      format: DatasetFormat;
      target_examples: number;
      batch_size: number;
      total_tokens: number;
      reserved_tokens: number;
    },
    signal?: AbortSignal,
  ): Promise<DatasetJob>;
  getDatasetJob(id: string): Promise<{ job: DatasetJob | null }>;
  stepDatasetJob(
    jobId: string,
    action: "preview" | "generate_batch" | "pause" | "resume",
    settings: Settings,
    signal?: AbortSignal,
  ): Promise<{ job: DatasetJob }>;
  exportDatasetJob(jobId: string): Promise<DatasetExport>;
  deleteDatasetJob(jobId: string): Promise<unknown>;
  turn(
    id: string,
    mode: Mode,
    text: string,
    settings: Settings,
    signal: AbortSignal,
    form?: FormOptions,
    options?: { regenerate?: boolean; variation?: number; soulRevision?: number },
  ): Promise<Run>;
}

export class BackendUnavailable extends Error {}

export function localProvider(base: string): InferenceProvider {
  const url = new URL(base || location.origin);
  if (!["https:", "http:"].includes(url.protocol))
    throw new Error("Use an HTTP or HTTPS backend address.");
  if (!url.pathname.endsWith("/")) url.pathname += "/";
  const request = async <T>(path: string, init?: RequestInit): Promise<T> => {
    let response: Response;
    try {
      const transport = base ? fetch : (await import("./browser/transport")).browserFetch;
      response = await transport(new URL(path, url), init);
    } catch (error) {
      if (!base || init?.signal?.aborted) throw error;
      throw new BackendUnavailable(`Cannot reach the inference service at ${url.href}. Check that it is running, then reconnect.`);
    }
    if ([502, 503, 504].includes(response.status))
      throw new BackendUnavailable(`The inference service at ${url.href} is unavailable (HTTP ${response.status}). Reconnect when it is ready.`);
    if (!response.headers.get("content-type")?.includes("application/json"))
      throw new Error(
        "Connect the MicroCognition inference service in Settings.",
      );
    if (!response.ok)
      throw new Error(
        `Backend returned ${response.status}: ${(await response.text()).slice(0, 250)}`,
      );
    return response.json();
  };
  return {
    status: signal => request("api/status", {signal}),
    history: (id) => request("api/conversations/" + id),
    clear: (id) => request("api/conversations/" + id, { method: "DELETE" }),
    extractPdf: (file, signal) =>
      request("api/extract-pdf", {
        method: "POST",
        signal,
        headers: {
          "Content-Type": "application/pdf",
          "X-Filename": encodeURIComponent(file.name),
        },
        body: file,
      }),
    recommendDatasets: (doc_hash, total_tokens = 40000, reserved_tokens = 4000, signal) =>
      request("api/dataset-recommend", {
        method: "POST",
        signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_hash, total_tokens, reserved_tokens }),
      }),
    createDatasetJob: (payload, signal) =>
      request("api/dataset-jobs", {
        method: "POST",
        signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    getDatasetJob: (id) => request("api/dataset-jobs/" + id),
    stepDatasetJob: (jobId, action, settings, signal) =>
      request(`api/dataset-jobs/${jobId}/step`, {
        method: "POST",
        signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, settings }),
      }),
    exportDatasetJob: (jobId) => request(`api/dataset-jobs/${jobId}/export`),
    deleteDatasetJob: (jobId) =>
      request(`api/dataset-jobs/${jobId}`, { method: "DELETE" }),
    turn: (conversation_id, mode, text, settings, signal, form, options) =>
      request("api/turn", {
        method: "POST",
        signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_id,
          mode,
          text,
          settings,
          form,
          ...(options?.soulRevision !== undefined ? { soul_revision: options.soulRevision } : {}),
          ...(options?.regenerate ? { regenerate: true } : {}),
          ...(options?.variation ? { variation: options.variation } : {}),
        }),
      }),
  };
}
