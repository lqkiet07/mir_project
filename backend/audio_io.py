"""Safe audio upload validation, ffmpeg transcoding, and waveform envelope extraction."""

from pathlib import Path
import shutil
import subprocess
import wave

import numpy as np

from .config import ALLOWED_AUDIO_EXTS, FFMPEG_TIMEOUT_S, MAX_UPLOAD_BYTES


class AudioInputError(ValueError):
    """Raised when an uploaded audio file fails format, size, or decode validation."""


def validate_upload_extension(filename: str) -> str:
    """Validate and return a safe lowercase extension without trusting directory components."""
    clean = str(filename or "").strip()
    if not clean or "\x00" in clean:
        raise AudioInputError("Tên tệp âm thanh không hợp lệ.")
    ext = Path(clean).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTS))
        raise AudioInputError(f"Định dạng '{ext or '(không có đuôi)'}' chưa hỗ trợ. Chỉ nhận: {allowed}.")
    return ext


def _is_standard_mono_22k_wav(wav_path: Path) -> bool:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getframerate() == 22050
                and wf.getsampwidth() == 2
                and wf.getnframes() > 0
            )
    except Exception:
        return False


def convert_to_wav_22k(src_path: Path, dst_wav: Path) -> None:
    """Normalize arbitrary audio to 22,050 Hz mono 16-bit PCM WAV via ffmpeg (shell=False)."""
    if src_path.suffix.lower() == ".wav" and _is_standard_mono_22k_wav(src_path):
        shutil.copyfile(src_path, dst_wav)
        return

    if shutil.which("ffmpeg") is None:
        raise AudioInputError("Không tìm thấy ffmpeg để giải mã tệp âm thanh nén (.mp3/.m4a/.ogg/.flac).")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-ac",
        "1",
        "-ar",
        "22050",
        "-sample_fmt",
        "s16",
        str(dst_wav),
    ]
    try:
        subprocess.run(cmd, shell=False, timeout=FFMPEG_TIMEOUT_S, check=True, capture_output=True)
    except subprocess.TimeoutExpired as exc:
        raise AudioInputError("Giải mã âm thanh vượt quá giới hạn thời gian cho phép.") from exc
    except subprocess.CalledProcessError as exc:
        raise AudioInputError("Không thể đọc dữ liệu âm thanh từ tệp tải lên.") from exc

    if not _is_standard_mono_22k_wav(dst_wav):
        raise AudioInputError("Tệp âm thanh rỗng hoặc bị hỏng sau khi giải mã.")


def save_upload_to_temp_wav(file_bytes: bytes, filename: str, tmp_dir: Path) -> Path:
    """Persist validated bytes under an isolated temp name and normalize to 22.05 kHz WAV."""
    ext = validate_upload_extension(filename)
    if not file_bytes:
        raise AudioInputError("Tệp tải lên rỗng (0 bytes).")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise AudioInputError(f"Tệp vượt quá giới hạn dung lượng {mb} MB.")

    raw_path = tmp_dir / f"upload{ext}"
    wav_path = tmp_dir / "normalized.wav"
    raw_path.write_bytes(file_bytes)
    convert_to_wav_22k(raw_path, wav_path)
    return wav_path


def extract_waveform_peaks(wav_path: Path, num_bars: int = 240) -> tuple[list[float], float]:
    """Compute a normalized peak envelope (0..1) and duration in seconds from mono PCM WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        raw = raw.reshape(-1, ch).mean(axis=1)
    duration_s = round(float(len(raw)) / float(max(sr, 1)), 2)

    if len(raw) == 0:
        return [0.0] * num_bars, 0.0
    abs_wav = np.abs(raw)
    if len(abs_wav) < num_bars:
        idx = np.linspace(0, len(abs_wav) - 1, num=num_bars).astype(np.int32)
        peaks = abs_wav[idx]
    else:
        trimmed = len(abs_wav) - (len(abs_wav) % num_bars)
        peaks = abs_wav[:trimmed].reshape(num_bars, -1).max(axis=1)

    max_p = float(peaks.max()) if len(peaks) > 0 else 1.0
    if max_p > 1e-6:
        peaks = peaks / max_p
    return [round(float(v), 4) for v in peaks], duration_s
