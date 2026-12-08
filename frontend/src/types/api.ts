export interface ModelInfo {
  id: string;
  name: string;
  short_label: string;
  architecture: string;
  description: string;
  metrics_badge: string;
  supports_timeline: boolean;
  is_default: boolean;
}

export interface SampleInfo {
  id: string;
  filename: string;
  k: number;
  expected_instruments: string[];
  display_label: string;
}

export interface InstrumentScore {
  instrument: string;
  display_name: string;
  color: string;
  detected: boolean;
  active_ratio: number;
  mean_prob: number;
  max_prob: number;
  threshold: number;
  active_segments_s: number[];
}

export interface TimelinePoint {
  time_s: number;
  probs: Record<string, number>;
}

export interface InstrumentKnowledge {
  instrument: string;
  display_name: string;
  color: string;
  geo_origin: string;
  hs_family: string;
  hs_detail: string;
  source_corpus: string;
  genre: string;
  famous_works: string;
  llm_description: string;
  is_proxy: boolean;
  proxy_note: string;
}

export interface ExplanationResult {
  mode: "gemini" | "offline" | "offline_fallback";
  model_used: string;
  summary_text: string;
  note: string;
}

export interface HealthResponse {
  status: string;
  models_count: number;
  ffmpeg_available: boolean;
  gemini_configured: boolean;
}

export interface PredictionResponse {
  model: ModelInfo;
  source_name: string;
  sample_id: string | null;
  duration_s: number;
  n_windows: number;
  latency_ms: number;
  waveform_peaks: number[];
  detected_instruments: InstrumentScore[];
  all_scores: InstrumentScore[];
  frame_timeline: TimelinePoint[];
  knowledge_cards: InstrumentKnowledge[];
  explanation: ExplanationResult;
}

export interface CompareResponse {
  source_name: string;
  sample_id: string | null;
  duration_s: number;
  waveform_peaks: number[];
  result_a: PredictionResponse;
  result_b: PredictionResponse;
  explanation: ExplanationResult;
}

export interface ApiErrorEnvelope {
  error?: {
    code?: string;
    message?: string;
  };
}
