"""FastAPI integration tests against the real fusion_mir_12_fp16.pt bundle and preview samples."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from backend.app import create_app  # noqa: E402
from backend.config import AppSettings  # noqa: E402

CLIENT = TestClient(create_app())


def test_health_models_samples_and_traversal_block() -> None:
    r_h = CLIENT.get("/api/health")
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["status"] == "ok"
    assert h["models_count"] == 3

    r_m = CLIENT.get("/api/models")
    assert r_m.status_code == 200
    model_ids = [m["id"] for m in r_m.json()]
    assert model_ids == ["fusion_crnn_cnn14", "cnn14_only", "crnn_only"]

    r_s = CLIENT.get("/api/samples")
    assert r_s.status_code == 200
    samples = r_s.json()
    assert len(samples) == 15

    r_a = CLIENT.get(f"/api/samples/{samples[0]['id']}/audio")
    assert r_a.status_code == 200
    assert r_a.headers["content-type"].startswith("audio/wav")

    r_bad = CLIENT.get("/api/samples/../../etc/passwd/audio")
    assert r_bad.status_code == 404


def test_predict_sample_upload_and_error_envelope() -> None:
    r = CLIENT.post(
        "/api/predict",
        data={
            "sample_id": "k3_01__dan_tranh+piano+sao_truc",
            "model_id": "fusion_crnn_cnn14",
            "threshold_offset": "0.0",
            "use_tta": "true",
        },
    )
    assert r.status_code == 200
    body = r.json()
    detected_slugs = {d["instrument"] for d in body["detected_instruments"]}
    assert {"sao_truc", "dan_tranh", "piano"}.issubset(detected_slugs)
    assert len(body["waveform_peaks"]) == 240
    assert body["n_windows"] == 1
    assert len(body["frame_timeline"]) == 9
    assert len(body["knowledge_cards"]) >= 3
    assert body["explanation"]["mode"] in ("offline", "gemini", "offline_fallback")

    # Upload test using a real sample WAV file via multipart form.
    wav_path = AppSettings().samples_dir / "k1_03__trumpet.wav"
    r_up = CLIENT.post(
        "/api/predict",
        files={"file": ("my_recording.wav", wav_path.read_bytes(), "audio/wav")},
        data={"model_id": "cnn14_only", "use_tta": "false"},
    )
    assert r_up.status_code == 200
    up_body = r_up.json()
    assert up_body["model"]["id"] == "cnn14_only"
    assert len(up_body["waveform_peaks"]) == 240

    # Invalid file extension returns clean 400 ErrorEnvelope without stack traces.
    r_err = CLIENT.post(
        "/api/predict",
        files={"file": ("not_audio.txt", b"hello world", "text/plain")},
    )
    assert r_err.status_code == 400
    assert "error" in r_err.json() and "code" in r_err.json()["error"]


def test_compare_two_models_on_same_sample() -> None:
    r = CLIENT.post(
        "/api/compare",
        data={
            "sample_id": "k3_04__dan_bau+sao_truc+trumpet",
            "model_a_id": "fusion_crnn_cnn14",
            "model_b_id": "crnn_only",
            "use_tta": "false",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["result_a"]["model"]["id"] == "fusion_crnn_cnn14"
    assert data["result_b"]["model"]["id"] == "crnn_only"
    assert len(data["result_a"]["frame_timeline"]) == 9
    assert len(data["result_b"]["frame_timeline"]) == 0
    assert len(data["waveform_peaks"]) == 240


def test_oversized_upload_stops_early_with_413_and_security_headers(monkeypatch) -> None:
    import asyncio
    from fastapi import HTTPException
    import backend.app as app_mod

    r_h = CLIENT.get("/api/health")
    assert r_h.headers.get("x-content-type-options") == "nosniff"
    assert r_h.headers.get("x-frame-options") == "DENY"
    assert r_h.headers.get("referrer-policy") == "no-referrer"

    monkeypatch.setattr(app_mod, "MAX_UPLOAD_BYTES", 2048)
    r_big = CLIENT.post(
        "/api/predict",
        files={"file": ("huge.wav", b"0" * 4096, "audio/wav")},
    )
    assert r_big.status_code == 413
    assert r_big.json()["error"]["code"] == "HTTP_413"

    reads = 0

    class _StreamReader:
        async def read(self, size: int = -1) -> bytes:
            nonlocal reads
            reads += 1
            if reads > 3:
                raise AssertionError("Stream read continued past MAX_UPLOAD_BYTES")
            return b"a" * 1024

    try:
        asyncio.run(app_mod._read_upload_bounded(_StreamReader(), max_bytes=2048, chunk_size=1024))
        raise AssertionError("Expected HTTPException(413)")
    except HTTPException as exc:
        assert exc.status_code == 413
        assert reads == 3
