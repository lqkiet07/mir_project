"""Template adapter for teammates (Phúc, Quý, Trân) to plug a custom .joblib/.pt model into MIR Studio."""

from pathlib import Path
from typing import Any

import numpy as np

from ..schemas import ModelInfo
from .base import BaseInstrumentPredictor


class TeammateCustomAdapter(BaseInstrumentPredictor):
    """Example 30-line adapter: wrap a trained sklearn/PyTorch model without modifying React UI.

    Steps to enable your model:
      1. Copy this file (e.g. `ngoc_quy_rf_adapter.py`) and load your `.joblib` / `.pt` inside `__init__`.
      2. Compute per-window probabilities `(n_windows, 12)` in `predict_wav()`.
      3. Register `reg.register(YourAdapter(...))` inside `models/registry.py`.
    """

    def __init__(self, classes: list[str]):
        self.classes = classes
        self.info = ModelInfo(
            id="teammate_custom_example",
            name="Teammate Custom Model (Example)",
            short_label="Custom",
            architecture="Your Model Family",
            description="Describe how your model extracts features and predicts the 12 instruments.",
            metrics_badge="Test Acc ...",
            supports_timeline=False,
            is_default=False,
        )

    def predict_wav(
        self,
        wav_path: Path,
        threshold_offset: float = 0.0,
        use_tta: bool = False,
    ) -> dict[str, Any]:
        probs = np.full((1, len(self.classes)), 0.1, dtype=np.float32)
        thrs = np.clip(np.full(len(self.classes), 0.5, dtype=np.float32) + threshold_offset, 0.1, 0.9)
        return {
            "n_windows": 1,
            "start_times": [0.0],
            "classes": self.classes,
            "probs": probs,
            "thresholds": thrs,
            "frame_timeline": [],
        }
