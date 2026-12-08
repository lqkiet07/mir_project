"""Built-in model adapters backed by a single shared fusion_mir_12_fp16.pt bundle."""

import json
from pathlib import Path
import threading
from typing import Any

import numpy as np

from ..config import get_settings
from ..schemas import ModelInfo
from .base import BaseInstrumentPredictor
from .mir_predictor import MIRFusionPredictor, load_wav_mono, slice_sliding_windows


class _SharedBundleRunner:
    """Lazy thread-safe singleton sharing one fp16 bundle across Fusion, CNN14, and CRNN adapters."""

    def __init__(self, bundle_path: Path):
        self.bundle_path = bundle_path
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._predictor: MIRFusionPredictor | None = None

    def get_predictor(self) -> MIRFusionPredictor:
        with self._lock:
            if self._predictor is None:
                self._predictor = MIRFusionPredictor(self.bundle_path)
            return self._predictor

    def run_clips(self, win_arr: np.ndarray, use_tta: bool, batch_size: int = 32) -> dict[str, Any]:
        # Serialize CUDA fold transfers so concurrent requests cannot race device placement.
        predictor = self.get_predictor()
        with self._infer_lock:
            return predictor.predict_clips(win_arr, use_tta=use_tta, batch_size=batch_size)


def _load_branch_thresholds(
    json_path: Path, classes: list[str], fallback: float = 0.5
) -> np.ndarray:
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return np.array([float(data[c]) for c in classes], dtype=np.float32)
    return np.full(len(classes), fallback, dtype=np.float32)


def _build_timeline(
    frame_probs: np.ndarray, start_times: list[float], classes: list[str], window_s: float = 3.0
) -> list[dict[str, Any]]:
    n_frames = frame_probs.shape[1]
    step_s = float(window_s) / float(n_frames)
    return [
        {
            "time_s": round(st_s + (f_i + 0.5) * step_s, 2),
            "probs": {cls: round(float(frame_probs[w_i, f_i, c_i]), 4) for c_i, cls in enumerate(classes)},
        }
        for w_i, st_s in enumerate(start_times)
        for f_i in range(n_frames)
    ]


class _BundleBranchAdapter(BaseInstrumentPredictor):
    """Shared execution path for Fusion, CNN14-only, and CRNN-only branches from the bundle."""

    def __init__(
        self,
        runner: _SharedBundleRunner,
        info: ModelInfo,
        prob_key: str,
        branch_thrs: np.ndarray | None = None,
        emit_timeline: bool = True,
    ):
        self._runner = runner
        self.info = info
        self._prob_key = prob_key
        self._branch_thrs = branch_thrs
        self._emit_timeline = emit_timeline

    def _prepare_windows(self, wav_path: Path) -> tuple[np.ndarray, list[float], list[str], np.ndarray]:
        predictor = self._runner.get_predictor()
        sr = int(predictor.crnn_cfg["sr"])
        wav = load_wav_mono(wav_path, target_sr=sr)
        win_arr, start_times = slice_sliding_windows(
            wav,
            sr,
            window_s=3.0,
            hop_s=1.5,
            target_rms=float(predictor.crnn_cfg["rms_target"]),
            max_peak=float(predictor.crnn_cfg["max_peak"]),
        )
        return win_arr, start_times, predictor.classes, predictor.thresholds

    def format_from_shared_output(
        self,
        out: dict[str, Any],
        start_times: list[float],
        classes: list[str],
        default_thrs: np.ndarray,
        threshold_offset: float = 0.0,
    ) -> dict[str, Any]:
        """Slice this branch's scores and optional timeline from a shared bundle inference pass."""
        base_thrs = default_thrs if self._branch_thrs is None else self._branch_thrs
        adj_thrs = np.clip(base_thrs + float(threshold_offset), 0.10, 0.90).astype(np.float32)
        timeline = (
            _build_timeline(out["frame_probs"], start_times, classes, window_s=3.0)
            if self._emit_timeline
            else []
        )
        return {
            "n_windows": len(start_times),
            "start_times": start_times,
            "classes": classes,
            "probs": out[self._prob_key],
            "thresholds": adj_thrs,
            "frame_timeline": timeline,
        }

    def predict_wav(
        self,
        wav_path: Path,
        threshold_offset: float = 0.0,
        use_tta: bool = False,
    ) -> dict[str, Any]:
        win_arr, start_times, classes, default_thrs = self._prepare_windows(wav_path)
        out = self._runner.run_clips(win_arr, use_tta=use_tta, batch_size=32)
        return self.format_from_shared_output(out, start_times, classes, default_thrs, threshold_offset)


def predict_shared_pair(
    adapter_a: BaseInstrumentPredictor,
    adapter_b: BaseInstrumentPredictor,
    wav_path: Path,
    threshold_offset: float = 0.0,
    use_tta: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Run one shared inference pass when both branches use the same bundle runner."""
    if not (
        isinstance(adapter_a, _BundleBranchAdapter)
        and isinstance(adapter_b, _BundleBranchAdapter)
        and adapter_a._runner is adapter_b._runner
    ):
        return None
    win_arr, start_times, classes, default_thrs = adapter_a._prepare_windows(wav_path)
    out = adapter_a._runner.run_clips(win_arr, use_tta=use_tta, batch_size=32)
    raw_a = adapter_a.format_from_shared_output(out, start_times, classes, default_thrs, threshold_offset)
    raw_b = adapter_b.format_from_shared_output(out, start_times, classes, default_thrs, threshold_offset)
    return raw_a, raw_b


def build_kiet_bundle_adapters(bundle_path: Path) -> list[BaseInstrumentPredictor]:
    """Instantiate Fusion, CNN14, and CRNN adapters backed by one shared bundle in RAM."""
    if not bundle_path.is_file():
        return []

    cfg = get_settings()
    runner = _SharedBundleRunner(bundle_path)
    classes = json.loads(cfg.audio_config_path.read_text(encoding="utf-8"))["classes"]
    cnn14_thrs = _load_branch_thresholds(cfg.cnn14_thresholds_path, classes)
    crnn_thrs = _load_branch_thresholds(cfg.crnn_thresholds_path, classes)

    return [
        _BundleBranchAdapter(
            runner=runner,
            info=ModelInfo(
                id="fusion_crnn_cnn14",
                name="Mô hình Tổng hợp (Khuyên dùng)",
                short_label="Tổng hợp",
                architecture="Late Fusion (MultiLabelAudioCRNN + PANNs Cnn14_16k-BiGRU + Platt)",
                description=(
                    "Kết hợp ưu điểm của cả hai nhánh CNN14 và CRNN, nhận diện cân bằng nhất trên cả 12 nhạc cụ."
                ),
                metrics_badge="Độ chính xác 88.2%",
                supports_timeline=True,
                is_default=True,
            ),
            prob_key="probs",
            branch_thrs=None,
            emit_timeline=True,
        ),
        _BundleBranchAdapter(
            runner=runner,
            info=ModelInfo(
                id="cnn14_only",
                name="Mô hình CNN14 (Chi tiết âm sắc)",
                short_label="CNN14",
                architecture="AudioSet Pretrained Cnn14_16k + Bidirectional GRU + Per-Class Attention",
                description="Mạnh ở nhạc cụ hơi, vĩ cầm và đàn bầu; hỗ trợ hiển thị thời điểm nhạc cụ xuất hiện.",
                metrics_badge="Độ chính xác 86.6%",
                supports_timeline=True,
                is_default=False,
            ),
            prob_key="cnn14_probs",
            branch_thrs=cnn14_thrs,
            emit_timeline=True,
        ),
        _BundleBranchAdapter(
            runner=runner,
            info=ModelInfo(
                id="crnn_only",
                name="Mô hình CRNN (Phân tích nhanh)",
                short_label="CRNN",
                architecture="4-Block Conv2D + 2-Layer BiGRU + Attention (22.05 kHz)",
                description="Nhận diện nhanh tổng thể cả bản nhạc, nổi bật ở nhóm nhạc cụ truyền thống.",
                metrics_badge="Độ chính xác 84.5%",
                supports_timeline=False,
                is_default=False,
            ),
            prob_key="crnn_probs",
            branch_thrs=crnn_thrs,
            emit_timeline=False,
        ),
    ]
