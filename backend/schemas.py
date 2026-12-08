"""Typed Pydantic API contracts shared between backend handlers and frontend client."""

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


class ModelInfo(BaseModel):
    id: str
    name: str
    short_label: str
    architecture: str
    description: str
    metrics_badge: str
    supports_timeline: bool = True
    is_default: bool = False


class SampleInfo(BaseModel):
    id: str
    filename: str
    k: int
    expected_instruments: list[str]
    display_label: str


class InstrumentScore(BaseModel):
    instrument: str
    display_name: str
    color: str
    detected: bool
    active_ratio: float
    mean_prob: float
    max_prob: float
    threshold: float
    active_segments_s: list[float] = Field(default_factory=list)


class TimelinePoint(BaseModel):
    time_s: float
    probs: dict[str, float]


class InstrumentKnowledge(BaseModel):
    instrument: str
    display_name: str
    color: str
    geo_origin: str
    hs_family: str
    hs_detail: str
    source_corpus: str
    genre: str
    famous_works: str
    llm_description: str
    is_proxy: bool = False
    proxy_note: str = ""


class ExplanationResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    mode: str  # "gemini" | "offline" | "offline_fallback"
    model_used: str = ""
    summary_text: str
    note: str = ""


class HealthResponse(BaseModel):
    status: str
    models_count: int
    ffmpeg_available: bool
    gemini_configured: bool


class PredictionResponse(BaseModel):
    model: ModelInfo
    source_name: str
    sample_id: str | None = None
    duration_s: float
    n_windows: int
    latency_ms: int
    waveform_peaks: list[float]
    detected_instruments: list[InstrumentScore]
    all_scores: list[InstrumentScore]
    frame_timeline: list[TimelinePoint]
    knowledge_cards: list[InstrumentKnowledge]
    explanation: ExplanationResult


class CompareResponse(BaseModel):
    source_name: str
    sample_id: str | None = None
    duration_s: float
    waveform_peaks: list[float]
    result_a: PredictionResponse
    result_b: PredictionResponse
    explanation: ExplanationResult
