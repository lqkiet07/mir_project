"""Abstract contract that every instrument recognition model adapter must satisfy."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..schemas import ModelInfo


class BaseInstrumentPredictor(ABC):
    """Unified adapter contract isolating ML frameworks (PyTorch/sklearn) from API & UI."""

    info: ModelInfo

    @abstractmethod
    def predict_wav(
        self,
        wav_path: Path,
        threshold_offset: float = 0.0,
        use_tta: bool = False,
    ) -> dict[str, Any]:
        """Run inference on normalized 22.05 kHz mono PCM WAV and return standardized raw dicts.

        Expected return shape:
            {
                "n_windows": int,
                "start_times": list[float],
                "classes": list[str],
                "probs": np.ndarray (n_windows, n_classes) or list[list[float]],
                "thresholds": np.ndarray (n_classes,),
                "frame_timeline": list[{"time_s": float, "probs": dict[str, float]}],
            }
        """
