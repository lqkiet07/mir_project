"""Unit and security-boundary tests for audio_io, knowledge, explainer, and ModelRegistry."""

from pathlib import Path
import sys
import wave

import httpx
import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from backend.audio_io import (  # noqa: E402
    AudioInputError,
    extract_waveform_peaks,
    save_upload_to_temp_wav,
    validate_upload_extension,
)
from backend.config import AppSettings, MAX_UPLOAD_BYTES  # noqa: E402
from backend.explainer import generate_explanation  # noqa: E402
from backend.knowledge import load_knowledge_base  # noqa: E402
from backend.models.base import BaseInstrumentPredictor  # noqa: E402
from backend.models.registry import ModelNotFoundError, ModelRegistry  # noqa: E402
from backend.schemas import InstrumentScore, ModelInfo  # noqa: E402


def _make_wav_bytes(tmp_path: Path, sr: int = 22050, seconds: float = 1.0) -> bytes:
    fp = tmp_path / "tone.wav"
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    sig = (np.sin(2.0 * np.pi * 440.0 * t) * 10000.0).astype(np.int16)
    with wave.open(str(fp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())
    return fp.read_bytes()


def test_audio_validation_rejects_bad_extensions_and_oversized_payloads(tmp_path: Path) -> None:
    assert validate_upload_extension("../../track.MP3") == ".mp3"
    with pytest.raises(AudioInputError):
        validate_upload_extension("payload.exe")
    with pytest.raises(AudioInputError):
        validate_upload_extension("bad\x00name.wav")
    with pytest.raises(AudioInputError):
        save_upload_to_temp_wav(b"", "empty.wav", tmp_path)
    with pytest.raises(AudioInputError):
        save_upload_to_temp_wav(b"a" * (MAX_UPLOAD_BYTES + 1), "big.wav", tmp_path)

    wav_bytes = _make_wav_bytes(tmp_path, sr=22050, seconds=1.0)
    norm_wav = save_upload_to_temp_wav(wav_bytes, "../../nested/user_clip.wav", tmp_path)
    assert norm_wav.name == "normalized.wav"
    peaks, dur = extract_waveform_peaks(norm_wav, num_bars=240)
    assert len(peaks) == 240
    assert dur == pytest.approx(1.0, abs=0.05)
    assert max(peaks) == pytest.approx(1.0, abs=1e-3)
    assert min(peaks) >= 0.0


def test_knowledge_base_loads_all_12_instruments_and_4_proxies() -> None:
    cfg = AppSettings()
    kb = load_knowledge_base(cfg.kb_path)
    assert len(kb) == 12
    proxies = sorted(k for k, v in kb.items() if v.is_proxy)
    assert proxies == ["dan_nhi", "dan_tranh", "dan_ty_ba", "sao_truc"]
    assert kb["dan_bau"].is_proxy is False
    assert "311.121" in kb["dan_bau"].hs_family


def test_model_registry_supports_custom_teammate_adapter() -> None:
    class MockTeammateModel(BaseInstrumentPredictor):
        info = ModelInfo(
            id="ngoc_quy_rf",
            name="Random Forest (Ngọc Quý)",
            short_label="RF",
            architecture="RF 300 trees",
            description="Test custom model",
            metrics_badge="Acc 70.6%",
            supports_timeline=False,
        )

        def predict_wav(self, wav_path: Path, threshold_offset: float = 0.0, use_tta: bool = False) -> dict:
            return {"n_windows": 1, "start_times": [0.0], "classes": [], "probs": [[]], "thresholds": [], "frame_timeline": []}

    reg = ModelRegistry()
    reg.register(MockTeammateModel())
    assert [m.id for m in reg.list_models()] == ["ngoc_quy_rf"]
    assert reg.default_model_id() == "ngoc_quy_rf"
    with pytest.raises(ModelNotFoundError):
        reg.get("missing_model")


def test_explainer_offline_gemini_success_and_secret_safe_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    kb = load_knowledge_base(AppSettings().kb_path)
    detected = [
        InstrumentScore(
            instrument="dan_bau",
            display_name="Đàn bầu",
            color="#F59E0B",
            detected=True,
            active_ratio=1.0,
            mean_prob=0.91,
            max_prob=0.95,
            threshold=0.41,
            active_segments_s=[0.0],
        ),
        InstrumentScore(
            instrument="dan_tranh",
            display_name="Đàn tranh (Cổ tranh)",
            color="#FB923C",
            detected=True,
            active_ratio=0.8,
            mean_prob=0.88,
            max_prob=0.93,
            threshold=0.38,
            active_segments_s=[0.0],
        ),
    ]

    empty_res = generate_explanation([], kb, api_key=None)
    assert empty_res.mode == "offline"
    assert "Chưa phát hiện" in empty_res.summary_text

    off_res = generate_explanation(detected, kb, api_key=None)
    assert off_res.mode == "offline"
    assert "Đàn bầu" in off_res.summary_text
    assert "ChMusic" in off_res.summary_text

    secret = "AIzaSySecretTestKeyDoNotLeak1234567890"

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"candidates": [{"content": {"parts": [{"text": "Bản hòa tấu kết hợp Đàn bầu và Đàn tranh."}]}}]}

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp())
    gem_res = generate_explanation(detected, kb, api_key=secret, model_name="gemini-2.0-flash")
    assert gem_res.mode == "gemini"
    assert "Đàn bầu" in gem_res.summary_text
    assert secret not in gem_res.summary_text

    def _boom(*args, **kwargs):
        raise httpx.HTTPError(f"failed with header {secret}")

    monkeypatch.setattr(httpx, "post", _boom)
    fb_res = generate_explanation(detected, kb, api_key=secret, model_name="gemini-2.0-flash")
    assert fb_res.mode == "offline_fallback"
    assert secret not in fb_res.summary_text
    assert secret not in fb_res.note


def test_predict_offloads_to_thread_without_blocking_health(tmp_path: Path) -> None:
    import asyncio
    import time
    from backend.app import create_app

    class _SlowAdapter(BaseInstrumentPredictor):
        info = ModelInfo(
            id="slow_mock",
            name="Slow Mock",
            short_label="Slow",
            architecture="Mock",
            description="Slow",
            metrics_badge="0%",
            supports_timeline=False,
            is_default=True,
        )

        def predict_wav(self, wav_path: Path, threshold_offset: float = 0.0, use_tta: bool = False) -> dict:
            time.sleep(0.35)
            return {
                "n_windows": 1,
                "start_times": [0.0],
                "classes": [],
                "probs": np.zeros((1, 0), dtype=np.float32),
                "thresholds": np.zeros((0,), dtype=np.float32),
                "frame_timeline": [],
            }

    reg = ModelRegistry()
    reg.register(_SlowAdapter())
    app = create_app(registry=reg, samples_dir=tmp_path)
    wav_bytes = _make_wav_bytes(tmp_path)

    async def _probe() -> float:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            start = time.perf_counter()

            async def _slow_pred():
                return await client.post(
                    "/api/predict",
                    files={"file": ("tone.wav", wav_bytes, "audio/wav")},
                    data={"model_id": "slow_mock"},
                )

            async def _fast_health():
                await asyncio.sleep(0.05)
                r_h = await client.get("/api/health")
                return time.perf_counter() - start, r_h.status_code

            pred_res, (health_done_s, h_status) = await asyncio.gather(_slow_pred(), _fast_health())
            assert h_status == 200
            assert pred_res.status_code == 200
            return health_done_s

    assert asyncio.run(_probe()) < 0.25


def test_compare_shared_bundle_runs_predict_clips_once(tmp_path: Path) -> None:
    from backend.models.fusion_adapters import _BundleBranchAdapter, predict_shared_pair

    calls = 0

    class _FakeRunner:
        def get_predictor(self):
            return type(
                "P",
                (),
                {
                    "crnn_cfg": {"sr": 22050, "rms_target": 0.05, "max_peak": 0.99},
                    "classes": ["piano"],
                    "thresholds": np.array([0.4], dtype=np.float32),
                },
            )()

        def run_clips(self, win_arr, use_tta: bool, batch_size: int = 32) -> dict:
            nonlocal calls
            calls += 1
            return {
                "probs": np.array([[0.8]], dtype=np.float32),
                "cnn14_probs": np.array([[0.7]], dtype=np.float32),
                "frame_probs": np.array([[[0.7]]], dtype=np.float32),
            }

    runner = _FakeRunner()
    info_a = ModelInfo(id="a", name="A", short_label="A", architecture="x", description="x", metrics_badge="x", supports_timeline=True)
    info_b = ModelInfo(id="b", name="B", short_label="B", architecture="x", description="x", metrics_badge="x", supports_timeline=False)
    ad_a = _BundleBranchAdapter(runner, info_a, "probs", None, emit_timeline=True)
    ad_b = _BundleBranchAdapter(runner, info_b, "cnn14_probs", np.array([0.35], dtype=np.float32), emit_timeline=False)

    wav_fp = tmp_path / "tone.wav"
    wav_fp.write_bytes(_make_wav_bytes(tmp_path))
    pair = predict_shared_pair(ad_a, ad_b, wav_fp, threshold_offset=0.0, use_tta=False)
    assert pair is not None
    assert calls == 1
    assert len(pair[0]["frame_timeline"]) == 1
    assert len(pair[1]["frame_timeline"]) == 0
