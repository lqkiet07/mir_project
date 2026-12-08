import type {
  ApiErrorEnvelope,
  CompareResponse,
  HealthResponse,
  ModelInfo,
  PredictionResponse,
  SampleInfo,
} from "../types/api";

async function parseJsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let msg = `Lỗi máy chủ (${resp.status})`;
    try {
      const errBody = (await resp.json()) as ApiErrorEnvelope;
      if (errBody.error?.message) {
        msg = errBody.error.message;
      }
    } catch {
      // Fallback to HTTP status text when error body is not JSON.
    }
    throw new Error(msg);
  }
  return (await resp.json()) as T;
}

export async function fetchBootstrapData(signal?: AbortSignal): Promise<{
  health: HealthResponse;
  models: ModelInfo[];
  samples: SampleInfo[];
}> {
  const [hResp, mResp, sResp] = await Promise.all([
    fetch("/api/health", { signal }),
    fetch("/api/models", { signal }),
    fetch("/api/samples", { signal }),
  ]);
  const [health, models, samples] = await Promise.all([
    parseJsonOrThrow<HealthResponse>(hResp),
    parseJsonOrThrow<ModelInfo[]>(mResp),
    parseJsonOrThrow<SampleInfo[]>(sResp),
  ]);
  return { health, models, samples };
}

export async function runPredict(
  params: {
    file: File | null;
    sampleId: string | null;
    modelId: string;
    thresholdOffset: number;
    useTta: boolean;
    geminiKey: string;
    disableGemini?: boolean;
  },
  signal?: AbortSignal
): Promise<PredictionResponse> {
  const form = new FormData();
  if (params.sampleId) {
    form.append("sample_id", params.sampleId);
  } else if (params.file) {
    form.append("file", params.file);
  }
  form.append("model_id", params.modelId);
  form.append("threshold_offset", params.thresholdOffset.toFixed(2));
  form.append("use_tta", params.useTta ? "true" : "false");

  const headers: Record<string, string> = {};
  if (params.disableGemini) {
    headers["X-Disable-Gemini"] = "true";
  } else if (params.geminiKey.trim()) {
    headers["X-Gemini-Key"] = params.geminiKey.trim();
  }

  const resp = await fetch("/api/predict", { method: "POST", body: form, headers, signal });
  return parseJsonOrThrow<PredictionResponse>(resp);
}

export async function runCompare(
  params: {
    file: File | null;
    sampleId: string | null;
    modelAId: string;
    modelBId: string;
    thresholdOffset: number;
    useTta: boolean;
    geminiKey: string;
    disableGemini?: boolean;
  },
  signal?: AbortSignal
): Promise<CompareResponse> {
  const form = new FormData();
  if (params.sampleId) {
    form.append("sample_id", params.sampleId);
  } else if (params.file) {
    form.append("file", params.file);
  }
  form.append("model_a_id", params.modelAId);
  form.append("model_b_id", params.modelBId);
  form.append("threshold_offset", params.thresholdOffset.toFixed(2));
  form.append("use_tta", params.useTta ? "true" : "false");

  const headers: Record<string, string> = {};
  if (params.disableGemini) {
    headers["X-Disable-Gemini"] = "true";
  } else if (params.geminiKey.trim()) {
    headers["X-Gemini-Key"] = params.geminiKey.trim();
  }

  const resp = await fetch("/api/compare", { method: "POST", body: form, headers, signal });
  return parseJsonOrThrow<CompareResponse>(resp);
}
