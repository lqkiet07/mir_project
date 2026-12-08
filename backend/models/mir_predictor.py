"""Standalone predictor for the single-file CRNN + CNN14 multi-label fusion bundle."""

import argparse
import json
import math
from pathlib import Path
from typing import Any
import wave

import numpy as np
from scipy.signal import resample, resample_poly
from scipy.signal.windows import hann as scipy_hann
import torch
import torch.nn as nn
import torch.nn.functional as F


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> torch.Tensor:
    """Build area-normalized triangular Mel filterbank for the 22.05 kHz CRNN branch."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float64)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fft_freqs - f_l) / max(f_c - f_l, 1e-12)
        upper = (f_r - fft_freqs) / max(f_r - f_c, 1e-12)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        fb[m] = (tri * (2.0 / max(f_r - f_l, 1e-12))).astype(np.float32)
    return torch.from_numpy(fb)


class LogMelFrontend(nn.Module):
    """Exact float32 Log-Mel extractor matching 04b MultiLabelAudioCRNN."""

    def __init__(self, audio_cfg: dict[str, Any]):
        super().__init__()
        self.n_fft = int(audio_cfg["n_fft"])
        self.hop_length = int(audio_cfg["hop_length"])
        self.register_buffer("window", torch.hann_window(self.n_fft, dtype=torch.float32))
        fb = build_mel_filterbank(
            sr=int(audio_cfg["sr"]),
            n_fft=self.n_fft,
            n_mels=int(audio_cfg["n_mels"]),
            fmin=float(audio_cfg["fmin"]),
            fmax=float(audio_cfg["fmax"]),
        )
        self.register_buffer("mel_fb", fb)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        stft = torch.stft(
            wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        mel = torch.matmul(self.mel_fb, stft.abs().pow(2))
        log_mel = 10.0 * torch.log10(mel.clamp_min(1e-10))
        mean = log_mel.mean(dim=(-2, -1), keepdim=True)
        std = log_mel.std(dim=(-2, -1), keepdim=True)
        return ((log_mel - mean) / (std + 1e-6)).unsqueeze(1)


class ConvBlock(nn.Module):
    """Conv2d block matching 04b MultiLabelAudioCRNN state_dict keys."""

    def __init__(self, in_c: int, out_c: int, pool_size: tuple[int, int], drop: float):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.pool = nn.MaxPool2d(pool_size)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.pool(self.act(self.bn(self.conv(x)))))


class MultiLabelAudioCRNN(nn.Module):
    """Exact 04b MultiLabelAudioCRNN architecture for loading saved fold weights."""

    def __init__(self, num_classes: int = 12):
        super().__init__()
        self.b1 = ConvBlock(1, 32, (2, 1), 0.10)
        self.b2 = ConvBlock(32, 64, (2, 1), 0.15)
        self.b3 = ConvBlock(64, 128, (2, 2), 0.20)
        self.b4 = ConvBlock(128, 128, (2, 2), 0.20)
        self.rnn = nn.GRU(
            1024, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25
        )
        self.frame_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.30),
        )
        self.attn_logits = nn.Linear(128, num_classes)
        self.frame_logits = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.b4(self.b3(self.b2(self.b1(x))))
        b, c, f, t = feat.size()
        seq = feat.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        rnn_out, _ = self.rnn(seq)
        h = self.frame_proj(rnn_out)
        weights = F.softmax(self.attn_logits(h), dim=1)
        f_logits = self.frame_logits(h)
        return (f_logits * weights).sum(dim=1)


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freq_arr = np.asarray(freq, dtype=np.float64)
    linear = (freq_arr - f_min) / f_sp
    log_val = min_log_mel + np.log(np.maximum(freq_arr, min_log_hz) / min_log_hz) / logstep
    return np.where(freq_arr >= min_log_hz, log_val, linear)


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    mels_arr = np.asarray(mels, dtype=np.float64)
    linear = f_min + f_sp * mels_arr
    exp_val = min_log_hz * np.exp(logstep * np.maximum(mels_arr - min_log_mel, 0.0))
    return np.where(mels_arr >= min_log_mel, exp_val, linear)


def build_slaney_mel_filterbank(
    sr: int = 16000, n_fft: int = 512, n_mels: int = 64, fmin: float = 50.0, fmax: float = 8000.0
) -> np.ndarray:
    """Build Slaney-normalized Mel filterbank matching PANNs Cnn14_16k."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sr) / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel_slaney(fmin), _hz_to_mel_slaney(fmax), n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fft_freqs - f_l) / max(f_c - f_l, 1e-12)
        upper = (f_r - fft_freqs) / max(f_r - f_c, 1e-12)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        fb[m] = (tri * (2.0 / max(f_r - f_l, 1e-12))).astype(np.float32)
    return fb


class PureSTFT(nn.Module):
    """Conv1d STFT matching 04d MultiLabelCnn14SED state_dict keys."""

    def __init__(self, n_fft: int = 512, hop_length: int = 160):
        super().__init__()
        self.n_fft = int(n_fft)
        win = scipy_hann(self.n_fft, sym=False).astype(np.float64)
        k, n = np.meshgrid(np.arange(self.n_fft), np.arange(self.n_fft))
        dft = np.exp(-2j * np.pi * k * n / float(self.n_fft))
        out_ch = self.n_fft // 2 + 1

        self.conv_real = nn.Conv1d(1, out_ch, kernel_size=self.n_fft, stride=hop_length, bias=False)
        self.conv_imag = nn.Conv1d(1, out_ch, kernel_size=self.n_fft, stride=hop_length, bias=False)
        self.conv_real.weight.data = torch.from_numpy(
            np.real(dft[:, :out_ch] * win[:, None]).T[:, None, :].copy()
        ).float()
        self.conv_imag.weight.data = torch.from_numpy(
            np.imag(dft[:, :out_ch] * win[:, None]).T[:, None, :].copy()
        ).float()

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.pad(wav[:, None, :], pad=(self.n_fft // 2, self.n_fft // 2), mode="reflect")
        real = self.conv_real(x)[:, None, :, :].transpose(2, 3)
        imag = self.conv_imag(x)[:, None, :, :].transpose(2, 3)
        return real, imag


class PureSpectrogram(nn.Module):
    """Power spectrogram wrapper matching 04d spectrogram_extractor state_dict keys."""

    def __init__(self, n_fft: int = 512, hop_length: int = 160):
        super().__init__()
        self.stft = PureSTFT(n_fft=n_fft, hop_length=hop_length)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        real, imag = self.stft(wav)
        return real.pow(2) + imag.pow(2)


class PureLogmelFilterBank(nn.Module):
    """Log-Mel filterbank matching 04d logmel_extractor.melW state_dict key."""

    def __init__(self, sr: int = 16000, n_fft: int = 512, n_mels: int = 64, fmin: float = 50.0, fmax: float = 8000.0):
        super().__init__()
        fb = build_slaney_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        self.melW = nn.Parameter(torch.from_numpy(fb.T.copy()), requires_grad=False)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        mel = torch.matmul(spec, self.melW)
        return 10.0 * torch.log10(mel.clamp_min(1e-10))


class PANNsConvBlock(nn.Module):
    """Exact PANNs ConvBlock structure matching 04d MultiLabelCnn14SED."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor, pool_size: tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        if pool_size != (1, 1):
            x = F.avg_pool2d(x, kernel_size=pool_size)
        return x


class MultiLabelCnn14SED(nn.Module):
    """Exact 04d MultiLabelCnn14SED architecture for loading saved fold weights."""

    def __init__(self, num_classes: int = 12):
        super().__init__()
        self.spectrogram_extractor = PureSpectrogram(n_fft=512, hop_length=160)
        self.logmel_extractor = PureLogmelFilterBank(sr=16000, n_fft=512, n_mels=64, fmin=50.0, fmax=8000.0)
        self.bn0 = nn.BatchNorm2d(64)

        self.conv_block1 = PANNsConvBlock(1, 64)
        self.conv_block2 = PANNsConvBlock(64, 128)
        self.conv_block3 = PANNsConvBlock(128, 256)
        self.conv_block4 = PANNsConvBlock(256, 512)
        self.conv_block5 = PANNsConvBlock(512, 1024)
        self.conv_block6 = PANNsConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)

        self.head_proj = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU())
        self.temporal_rnn = nn.GRU(256, 128, num_layers=1, batch_first=True, bidirectional=True)
        self.head_drop = nn.Dropout(0.30)
        self.head_norm = nn.LayerNorm(256)
        self.attn_logits = nn.Linear(256, num_classes)
        self.frame_logits = nn.Linear(256, num_classes)

    def forward(self, wav: torch.Tensor, return_frame_probs: bool = False):
        spec = self.spectrogram_extractor(wav.float())
        logmel = self.logmel_extractor(spec)
        x = self.bn0(logmel.transpose(1, 3)).transpose(1, 3)

        for blk, pool in (
            (self.conv_block1, (2, 2)),
            (self.conv_block2, (2, 2)),
            (self.conv_block3, (2, 2)),
            (self.conv_block4, (2, 2)),
            (self.conv_block5, (2, 2)),
            (self.conv_block6, (1, 1)),
        ):
            x = blk(x, pool_size=pool)

        x = torch.mean(x, dim=3)
        x = F.max_pool1d(x, kernel_size=3, stride=1, padding=1) + F.avg_pool1d(x, kernel_size=3, stride=1, padding=1)
        seq = F.relu(self.fc1(x.transpose(1, 2)))

        proj = self.head_proj(seq)
        rnn_out, _ = self.temporal_rnn(proj)
        h = self.head_norm(proj + self.head_drop(rnn_out))
        attn_w = F.softmax(torch.clamp(self.attn_logits(h), -10.0, 10.0), dim=1)
        f_logits = self.frame_logits(h)
        clip_logits = (f_logits * attn_w).sum(dim=1)
        if return_frame_probs:
            return clip_logits, torch.sigmoid(f_logits)
        return clip_logits


def _resample_f32(wav: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
    if src_sr == target_sr or len(wav) <= 1:
        return wav.astype(np.float32)
    g = math.gcd(int(target_sr), int(src_sr))
    up, down = int(target_sr) // g, int(src_sr) // g
    if down <= 1000:
        return resample_poly(wav, up, down).astype(np.float32)
    new_len = max(1, int(round(len(wav) * target_sr / src_sr)))
    return resample(wav, new_len).astype(np.float32)


def load_wav_mono(wav_path: str | Path, target_sr: int = 22050) -> np.ndarray:
    """Read mono/stereo 16-bit PCM WAV via stdlib wave and resample to target_sr."""
    if not str(wav_path).lower().endswith(".wav"):
        raise ValueError("Chỉ hỗ trợ trực tiếp tệp .wav 16-bit PCM.")
    with wave.open(str(wav_path), "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        if sw != 2:
            raise ValueError(f"Chỉ hỗ trợ WAV 16-bit PCM, nhận sampwidth={sw}")
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        raw = raw.reshape(-1, ch).mean(axis=1)
    return _resample_f32(raw, sr, target_sr)


def slice_sliding_windows(
    wav: np.ndarray,
    sr: int,
    window_s: float = 3.0,
    hop_s: float = 1.5,
    target_rms: float = 0.05,
    max_peak: float = 0.99,
) -> tuple[np.ndarray, list[float]]:
    """Slice audio into overlapping normalized 3s windows covering the tail cleanly."""
    win_n, hop_n = int(round(window_s * sr)), int(round(hop_s * sr))
    if len(wav) < win_n:
        wav = np.pad(wav, (0, win_n - len(wav)))
    starts = list(range(0, max(1, len(wav) - win_n + 1), hop_n))
    if starts[-1] + win_n < len(wav):
        starts.append(len(wav) - win_n)

    windows = []
    for st in starts:
        seg = wav[st:st + win_n].copy()
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms > 1e-4:
            seg *= min(target_rms / rms, 50.0)
        peak = float(np.max(np.abs(seg)))
        if peak > max_peak:
            seg *= max_peak / peak
        windows.append(seg.astype(np.float32))
    return np.stack(windows, axis=0), [round(st / sr, 2) for st in starts]


def _prob_to_logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _restore_state_f32(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # Restore fp16 storage tensors back to fp32 so Conv/BatchNorm/GRU match original precision.
    return {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}


class MIRFusionPredictor:
    """Single-bundle inference wrapper combining 4-fold CRNN + 4-fold CNN14 + Platt + 12x2 SLSQP."""

    def __init__(self, bundle_path: str | Path, device: str | torch.device | None = None):
        bundle = torch.load(Path(bundle_path), map_location="cpu", weights_only=True)
        if bundle.get("format_version") != "mir_fusion_v1":
            raise ValueError(f"Unsupported bundle version: {bundle.get('format_version')}")

        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.classes: list[str] = list(bundle["classes"])
        self.num_classes = len(self.classes)
        self.crnn_cfg: dict[str, Any] = dict(bundle["crnn_audio_config"])
        self.cnn14_cfg: dict[str, Any] = dict(bundle["cnn14_audio_config"])

        self.cnn14_temps = np.array(
            [float(bundle["cnn14_temperatures"][c]) for c in self.classes], dtype=np.float64
        )
        self.cal_crnn = bundle["platt_calibration"]["branch_a"]
        self.cal_cnn14 = bundle["platt_calibration"]["branch_b"]
        self.w_cnn14 = np.array(
            [float(bundle["fusion_weights_12x2"][c]["w_sed"]) for c in self.classes], dtype=np.float32
        )
        self.thresholds = np.array(
            [float(bundle["thresholds_fusion"][c]) for c in self.classes], dtype=np.float32
        )

        self.crnn_frontend = LogMelFrontend(self.crnn_cfg).eval()
        self.crnn_models = [self._build_crnn(st) for st in bundle["crnn_folds"]]
        self.cnn14_models = [self._build_cnn14(st) for st in bundle["cnn14_folds"]]

    def _build_crnn(self, state: dict[str, torch.Tensor]) -> MultiLabelAudioCRNN:
        m = MultiLabelAudioCRNN(self.num_classes).eval()
        m.load_state_dict(_restore_state_f32(state), strict=True)
        return m

    def _build_cnn14(self, state: dict[str, torch.Tensor]) -> MultiLabelCnn14SED:
        m = MultiLabelCnn14SED(self.num_classes).eval()
        m.load_state_dict(_restore_state_f32(state), strict=True)
        return m

    def _apply_platt(self, probs: np.ndarray, cal: dict[str, dict[str, float]]) -> np.ndarray:
        logits = _prob_to_logit(probs)
        out = np.zeros_like(probs, dtype=np.float32)
        for c, cls in enumerate(self.classes):
            par = cal[cls]
            z = np.clip(float(par["coef"]) * logits[:, c] + float(par["intercept"]), -30.0, 30.0)
            out[:, c] = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        return out

    def _infer_crnn(self, wavs_22k: np.ndarray, batch_size: int) -> np.ndarray:
        self.crnn_frontend.to(self.device)
        fold_probs = []
        # Swap one fold model onto GPU at a time so 4 GB laptops never run out of VRAM.
        for model in self.crnn_models:
            model.to(self.device)
            chunks = []
            with torch.no_grad():
                for st in range(0, len(wavs_22k), batch_size):
                    bx = torch.from_numpy(wavs_22k[st:st + batch_size]).to(self.device)
                    mel = self.crnn_frontend(bx)
                    chunks.append(torch.sigmoid(model(mel)).cpu().numpy())
            model.to("cpu")
            fold_probs.append(np.concatenate(chunks, axis=0))
        self.crnn_frontend.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return np.mean(fold_probs, axis=0).astype(np.float32)

    def _resample_clips_to_16k(self, wavs_22k: np.ndarray) -> np.ndarray:
        raw_sr = int(self.cnn14_cfg.get("raw_sr", self.crnn_cfg["sr"]))
        target_sr = int(self.cnn14_cfg["sr"])
        target_n = int(self.cnn14_cfg["n_samples"])
        rms_t = float(self.cnn14_cfg["rms_target"])
        max_pk = float(self.cnn14_cfg["max_peak"])
        out = np.zeros((len(wavs_22k), target_n), dtype=np.float32)
        for i, row in enumerate(wavs_22k):
            r = _resample_f32(row, raw_sr, target_sr)
            if len(r) < target_n:
                r = np.pad(r, (0, target_n - len(r)))
            elif len(r) > target_n:
                r = r[:target_n]
            rms = float(np.sqrt(np.mean(r ** 2)))
            if rms > 1e-8:
                r *= rms_t / rms
            pk = float(np.max(np.abs(r)))
            if pk > max_pk:
                r *= max_pk / pk
            out[i] = r
        return out

    def _infer_cnn14(
        self, wavs_22k: np.ndarray, use_tta: bool, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        wavs_16k = self._resample_clips_to_16k(wavs_22k)
        shifts = (0, 2400, -2400) if use_tta else (0,)
        fold_logits, fold_frames = [], []

        for model in self.cnn14_models:
            model.to(self.device)
            p_chunks, f_chunks = [], []
            with torch.no_grad():
                for st in range(0, len(wavs_16k), batch_size):
                    bx = torch.from_numpy(wavs_16k[st:st + batch_size]).to(self.device)
                    p_sum = None
                    for sh in shifts:
                        x_v = bx if sh == 0 else torch.roll(bx, shifts=sh, dims=-1)
                        c_log, f_prob = model(x_v, return_frame_probs=True)
                        if sh == 0:
                            f_chunks.append(f_prob.cpu().numpy())
                        p_v = torch.sigmoid(c_log)
                        p_sum = p_v if p_sum is None else (p_sum + p_v)
                    p_chunks.append((p_sum / float(len(shifts))).cpu().numpy())
            model.to("cpu")
            fold_logits.append(_prob_to_logit(np.concatenate(p_chunks, axis=0)))
            fold_frames.append(np.concatenate(f_chunks, axis=0))

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        mean_logits = np.mean(fold_logits, axis=0)
        z = np.clip(mean_logits / self.cnn14_temps[None, :], -30.0, 30.0)
        p_cnn14 = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        return p_cnn14, np.mean(fold_frames, axis=0).astype(np.float32)

    def predict_clips(
        self, wavs_22k: np.ndarray, use_tta: bool = True, batch_size: int = 32
    ) -> dict[str, np.ndarray]:
        """Predict calibrated Fusion, CRNN, CNN14, and frame-level scores for 3s 22.05 kHz clips."""
        p_crnn = self._infer_crnn(wavs_22k, batch_size=batch_size)
        p_cnn14, frame_probs = self._infer_cnn14(wavs_22k, use_tta=use_tta, batch_size=batch_size)

        p_a_cal = self._apply_platt(p_crnn, self.cal_crnn)
        p_b_cal = self._apply_platt(p_cnn14, self.cal_cnn14)
        w = self.w_cnn14[None, :]
        p_fusion = ((1.0 - w) * p_a_cal + w * p_b_cal).astype(np.float32)
        return {
            "probs": p_fusion,
            "crnn_probs": p_crnn,
            "cnn14_probs": p_cnn14,
            "frame_probs": frame_probs,
        }

    def predict(
        self,
        wav_path: str | Path,
        window_s: float = 3.0,
        hop_s: float = 1.5,
        min_window_ratio: float = 0.15,
        global_floor: float = 0.25,
        use_tta: bool = True,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Run full fusion prediction + timeline generation on an arbitrary-length WAV file."""
        sr = int(self.crnn_cfg["sr"])
        wav = load_wav_mono(wav_path, target_sr=sr)
        win_arr, start_times = slice_sliding_windows(
            wav, sr, window_s=window_s, hop_s=hop_s,
            target_rms=float(self.crnn_cfg["rms_target"]),
            max_peak=float(self.crnn_cfg["max_peak"]),
        )
        out = self.predict_clips(win_arr, use_tta=use_tta, batch_size=batch_size)
        win_probs = out["probs"]
        frame_probs = out["frame_probs"]

        eff_thr = np.maximum(self.thresholds, float(global_floor))
        active_mask = win_probs >= eff_thr[None, :]

        detected, all_scores = [], {}
        for idx, cls in enumerate(self.classes):
            col_p, col_a = win_probs[:, idx], active_mask[:, idx]
            ratio = float(col_a.mean())
            info = {
                "instrument": cls,
                "active_ratio": round(ratio, 3),
                "mean_prob": round(float(col_p.mean()), 4),
                "max_prob": round(float(col_p.max()), 4),
                "threshold": round(float(eff_thr[idx]), 3),
                "active_segments_s": [start_times[i] for i, flag in enumerate(col_a) if flag],
            }
            all_scores[cls] = info
            if ratio >= min_window_ratio:
                detected.append(info)

        n_frames = frame_probs.shape[1]
        frame_step_s = float(window_s) / float(n_frames)
        frame_timeline = [
            {
                "time_s": round(st_s + (f_idx + 0.5) * frame_step_s, 2),
                "probs": {cls: round(float(frame_probs[w_i, f_idx, c_i]), 4) for c_i, cls in enumerate(self.classes)},
            }
            for w_i, st_s in enumerate(start_times)
            for f_idx in range(n_frames)
        ]

        detected.sort(key=lambda r: (r["active_ratio"], r["max_prob"]), reverse=True)
        return {
            "file": str(wav_path),
            "n_windows": len(start_times),
            "detected_instruments": detected,
            "all_scores": all_scores,
            "frame_timeline": frame_timeline,
        }


def main() -> None:
    default_bundle = Path(__file__).resolve().parent / "output_fusion" / "fusion_mir_12_fp16.pt"
    parser = argparse.ArgumentParser(description="Predict 12 instruments from a WAV file using unified fusion bundle.")
    parser.add_argument("--bundle", type=Path, default=default_bundle)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()

    predictor = MIRFusionPredictor(args.bundle)
    res = predictor.predict(args.wav, use_tta=not args.no_tta)
    print(f"File: {res['file']} | Windows: {res['n_windows']}")
    if not res["detected_instruments"]:
        print("Không phát hiện nhạc cụ nào vượt ngưỡng.")
    for item in res["detected_instruments"]:
        print(
            f"  - {item['instrument']:16s} | active={item['active_ratio']*100:5.1f}% "
            f"| max_p={item['max_prob']*100:5.1f}% | mean_p={item['mean_prob']*100:5.1f}% | thr={item['threshold']:.3f}"
        )


if __name__ == "__main__":
    main()
