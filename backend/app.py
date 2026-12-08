"""FastAPI application factory, REST endpoints, and static React frontend hosting."""

from collections import Counter
from pathlib import Path
import tempfile
import time
from typing import Any

import anyio
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from .audio_io import AudioInputError, extract_waveform_peaks, save_upload_to_temp_wav
from .config import MAX_UPLOAD_BYTES, AppSettings, get_settings
from .explainer import generate_explanation
from .knowledge import DISPLAY_NAMES_VI, SHORT_NAMES_VI, TRACK_COLORS, load_knowledge_base
from .models.base import BaseInstrumentPredictor
from .models.fusion_adapters import predict_shared_pair
from .models.registry import ModelNotFoundError, ModelRegistry, load_default_registry
from .schemas import (
    CompareResponse,
    ErrorDetail,
    ErrorEnvelope,
    HealthResponse,
    InstrumentKnowledge,
    InstrumentScore,
    ModelInfo,
    PredictionResponse,
    SampleInfo,
    TimelinePoint,
)


def _discover_samples(samples_dir: Path) -> dict[str, tuple[SampleInfo, Path]]:
    """Build strict allowlist map of built-in preview WAVs so path traversal is impossible."""
    out: dict[str, tuple[SampleInfo, Path]] = {}
    if not samples_dir.is_dir():
        return out

    raw_items: list[tuple[str, Path, int, list[str], str]] = []
    for fp in sorted(samples_dir.glob("*.wav")):
        sid = fp.stem
        parts = sid.split("__", maxsplit=1)
        k_num = 1
        if parts[0].startswith("k") and len(parts[0]) >= 2 and parts[0][1].isdigit():
            k_num = int(parts[0][1])
        expected = [p for p in (parts[1].split("+") if len(parts) > 1 else []) if p]
        short_names = [SHORT_NAMES_VI.get(slug, DISPLAY_NAMES_VI.get(slug, slug)) for slug in expected]
        if len(short_names) == 1:
            base_label = f"Độc tấu {short_names[0]}"
        elif short_names:
            base_label = " · ".join(short_names)
        else:
            base_label = sid
        raw_items.append((sid, fp, k_num, expected, base_label))

    label_totals = Counter(item[4] for item in raw_items)
    seen_counts: dict[str, int] = {}
    for sid, fp, k_num, expected, base_label in raw_items:
        label = base_label
        if label_totals[base_label] > 1:
            idx = seen_counts.get(base_label, 0) + 1
            seen_counts[base_label] = idx
            label = f"{base_label} ({idx})"
        out[sid] = (
            SampleInfo(
                id=sid,
                filename=fp.name,
                k=k_num,
                expected_instruments=expected,
                display_label=label,
            ),
            fp.resolve(),
        )
    return out


def _format_prediction(
    adapter: BaseInstrumentPredictor,
    raw: dict[str, Any],
    kb_map: dict[str, InstrumentKnowledge],
    peaks: list[float],
    duration_s: float,
    source_name: str,
    sample_id: str | None,
    latency_ms: int,
    gemini_key: str | None,
    gemini_model: str,
    include_explanation: bool = True,
) -> PredictionResponse:
    classes = list(raw["classes"])
    win_probs = np.asarray(raw["probs"], dtype=np.float32)
    thrs = np.asarray(raw["thresholds"], dtype=np.float32)
    start_times = list(raw["start_times"])
    eff_thrs = np.maximum(thrs, 0.25)
    active_mask = win_probs >= eff_thrs[None, :]

    all_scores: list[InstrumentScore] = []
    detected: list[InstrumentScore] = []
    for idx, cls in enumerate(classes):
        col_p, col_a = win_probs[:, idx], active_mask[:, idx]
        ratio = float(col_a.mean())
        is_det = ratio >= 0.15
        item = InstrumentScore(
            instrument=cls,
            display_name=DISPLAY_NAMES_VI.get(cls, cls),
            color=TRACK_COLORS.get(cls, "#94A3B8"),
            detected=is_det,
            active_ratio=round(ratio, 3),
            mean_prob=round(float(col_p.mean()), 4),
            max_prob=round(float(col_p.max()), 4),
            threshold=round(float(eff_thrs[idx]), 3),
            active_segments_s=[round(float(start_times[i]), 2) for i, fl in enumerate(col_a) if fl],
        )
        all_scores.append(item)
        if is_det:
            detected.append(item)

    detected.sort(key=lambda s: (s.active_ratio, s.max_prob), reverse=True)
    all_scores.sort(key=lambda s: (s.detected, s.max_prob), reverse=True)
    cards = [kb_map[d.instrument] for d in detected if d.instrument in kb_map]
    timeline = [TimelinePoint(time_s=pt["time_s"], probs=pt["probs"]) for pt in raw["frame_timeline"]]

    explanation = (
        generate_explanation(detected, kb_map, api_key=gemini_key, model_name=gemini_model)
        if include_explanation
        else generate_explanation([], kb_map, api_key=None, model_name=gemini_model)
    )
    return PredictionResponse(
        model=adapter.info,
        source_name=source_name,
        sample_id=sample_id,
        duration_s=duration_s,
        n_windows=int(raw["n_windows"]),
        latency_ms=latency_ms,
        waveform_peaks=peaks,
        detected_instruments=detected,
        all_scores=all_scores,
        frame_timeline=timeline,
        knowledge_cards=cards,
        explanation=explanation,
    )


async def _read_upload_bounded(file: Any, max_bytes: int, chunk_size: int = 1024 * 1024) -> bytes:
    """Read uploaded audio in chunks so oversized files abort before filling RAM."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            mb = max(1, max_bytes // (1024 * 1024))
            raise HTTPException(status_code=413, detail=f"Tệp vượt quá giới hạn dung lượng {mb} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    registry: ModelRegistry | None = None,
    kb_map: dict[str, InstrumentKnowledge] | None = None,
    samples_dir: Path | None = None,
    frontend_dist: Path | None = None,
    settings: AppSettings | None = None,
) -> FastAPI:
    """Construct configured FastAPI app with strict error envelopes and static SPA serving."""
    cfg = settings or get_settings()
    reg = registry if registry is not None else load_default_registry(cfg.bundle_path)
    kb = kb_map if kb_map is not None else load_knowledge_base(cfg.kb_path)
    samples = _discover_samples(samples_dir or cfg.samples_dir)
    dist_dir = frontend_dist or cfg.frontend_dist

    app = FastAPI(title="MIR 12-Instrument Studio API", version="1.0.0")

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_req: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorEnvelope(error=ErrorDetail(code=f"HTTP_{exc.status_code}", message=str(exc.detail))).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exc_handler(_req: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorEnvelope(
                error=ErrorDetail(code="INVALID_REQUEST", message="Tham số gửi lên không hợp lệ.")
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exc_handler(_req: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=ErrorEnvelope(
                error=ErrorDetail(code="INTERNAL_ERROR", message="Lỗi xử lý nội bộ trên máy chủ.")
            ).model_dump(),
        )

    async def _resolve_audio_input(
        file: UploadFile | None, sample_id: str | None, tmp_dir: Path
    ) -> tuple[Path, str, str | None]:
        if sample_id:
            clean_id = sample_id.strip()
            if clean_id not in samples:
                raise HTTPException(status_code=404, detail="Không tìm thấy bài nhạc mẫu được chọn.")
            s_info, s_path = samples[clean_id]
            return s_path, s_info.display_label, clean_id
        if file is not None:
            raw_bytes = await _read_upload_bounded(file, MAX_UPLOAD_BYTES)
            try:
                wav_path = await anyio.to_thread.run_sync(
                    save_upload_to_temp_wav, raw_bytes, file.filename or "", tmp_dir
                )
            except AudioInputError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return wav_path, Path(file.filename or "upload.wav").name, None
        raise HTTPException(status_code=400, detail="Vui lòng chọn tệp âm thanh hoặc một bài mẫu.")

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            models_count=len(reg.list_models()),
            ffmpeg_available=cfg.ffmpeg_available,
            gemini_configured=bool(cfg.gemini_api_key),
        )

    @app.get("/api/models", response_model=list[ModelInfo])
    def list_models() -> list[ModelInfo]:
        return reg.list_models()

    @app.get("/api/samples", response_model=list[SampleInfo])
    def list_samples() -> list[SampleInfo]:
        return [info for info, _ in samples.values()]

    @app.get("/api/samples/{sample_id}/audio")
    def get_sample_audio(sample_id: str) -> FileResponse:
        if sample_id not in samples:
            raise HTTPException(status_code=404, detail="Không tìm thấy tệp mẫu.")
        s_info, s_path = samples[sample_id]
        return FileResponse(path=str(s_path), media_type="audio/wav", filename=s_info.filename)

    @app.get("/api/knowledge", response_model=list[InstrumentKnowledge])
    def get_knowledge() -> list[InstrumentKnowledge]:
        return list(kb.values())

    @app.post("/api/predict", response_model=PredictionResponse)
    async def predict(
        file: UploadFile | None = File(default=None),
        sample_id: str | None = Form(default=None),
        model_id: str | None = Form(default=None),
        threshold_offset: float = Form(default=0.0),
        use_tta: bool = Form(default=False),
        x_gemini_key: str | None = Header(default=None),
        x_disable_gemini: str | None = Header(default=None),
    ) -> PredictionResponse:
        offset = float(np.clip(threshold_offset, -0.25, 0.25))
        try:
            chosen_id = model_id.strip() if model_id else reg.default_model_id()
            adapter = reg.get(chosen_id)
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        disable_ai = (x_disable_gemini or "").strip().lower() == "true"
        eff_key = "" if disable_ai else ((x_gemini_key or "").strip() or cfg.gemini_api_key)
        with tempfile.TemporaryDirectory(prefix="mir_app_") as tmp:
            wav_path, src_name, resolved_id = await _resolve_audio_input(file, sample_id, Path(tmp))

            def _run_predict_sync() -> PredictionResponse:
                peaks, duration_s = extract_waveform_peaks(wav_path, num_bars=240)
                t0 = time.perf_counter()
                raw = adapter.predict_wav(wav_path, threshold_offset=offset, use_tta=use_tta)
                latency_ms = int(round((time.perf_counter() - t0) * 1000))
                return _format_prediction(
                    adapter, raw, kb, peaks, duration_s, src_name, resolved_id, latency_ms, eff_key, cfg.gemini_model
                )

            return await anyio.to_thread.run_sync(_run_predict_sync)

    @app.post("/api/compare", response_model=CompareResponse)
    async def compare_models(
        file: UploadFile | None = File(default=None),
        sample_id: str | None = Form(default=None),
        model_a_id: str = Form(default="fusion_crnn_cnn14"),
        model_b_id: str = Form(default="crnn_only"),
        threshold_offset: float = Form(default=0.0),
        use_tta: bool = Form(default=False),
        x_gemini_key: str | None = Header(default=None),
        x_disable_gemini: str | None = Header(default=None),
    ) -> CompareResponse:
        offset = float(np.clip(threshold_offset, -0.25, 0.25))
        try:
            adapter_a = reg.get(model_a_id.strip())
            adapter_b = reg.get(model_b_id.strip())
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        disable_ai = (x_disable_gemini or "").strip().lower() == "true"
        eff_key = "" if disable_ai else ((x_gemini_key or "").strip() or cfg.gemini_api_key)
        with tempfile.TemporaryDirectory(prefix="mir_cmp_") as tmp:
            wav_path, src_name, resolved_id = await _resolve_audio_input(file, sample_id, Path(tmp))

            def _run_compare_sync() -> CompareResponse:
                peaks, duration_s = extract_waveform_peaks(wav_path, num_bars=240)
                t0 = time.perf_counter()
                shared_pair = predict_shared_pair(
                    adapter_a, adapter_b, wav_path, threshold_offset=offset, use_tta=use_tta
                )
                if shared_pair is not None:
                    raw_a, raw_b = shared_pair
                    lat_a = int(round((time.perf_counter() - t0) * 1000))
                    lat_b = 0
                else:
                    raw_a = adapter_a.predict_wav(wav_path, threshold_offset=offset, use_tta=use_tta)
                    lat_a = int(round((time.perf_counter() - t0) * 1000))
                    t1 = time.perf_counter()
                    raw_b = adapter_b.predict_wav(wav_path, threshold_offset=offset, use_tta=use_tta)
                    lat_b = int(round((time.perf_counter() - t1) * 1000))

                res_a = _format_prediction(
                    adapter_a, raw_a, kb, peaks, duration_s, src_name, resolved_id, lat_a,
                    eff_key, cfg.gemini_model, include_explanation=True,
                )
                res_b = _format_prediction(
                    adapter_b, raw_b, kb, peaks, duration_s, src_name, resolved_id, lat_b,
                    None, cfg.gemini_model, include_explanation=False,
                )
                return CompareResponse(
                    source_name=src_name,
                    sample_id=resolved_id,
                    duration_s=duration_s,
                    waveform_peaks=peaks,
                    result_a=res_a,
                    result_b=res_b,
                    explanation=res_a.explanation,
                )

            return await anyio.to_thread.run_sync(_run_compare_sync)

    if (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(str(dist_dir / "index.html"), headers={"Cache-Control": "no-store"})

    return app


app = create_app()
