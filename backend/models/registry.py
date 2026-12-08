"""Model registry enabling plug-and-play teammate adapters without touching UI code."""

from pathlib import Path

from ..config import get_settings
from ..schemas import ModelInfo
from .base import BaseInstrumentPredictor
from .fusion_adapters import build_kiet_bundle_adapters


class ModelNotFoundError(KeyError):
    """Raised when an API call references an unregistered model_id."""


class ModelRegistry:
    """In-memory catalog of registered instrument recognition model adapters."""

    def __init__(self) -> None:
        self._adapters: dict[str, BaseInstrumentPredictor] = {}

    def register(self, adapter: BaseInstrumentPredictor) -> None:
        self._adapters[adapter.info.id] = adapter

    def list_models(self) -> list[ModelInfo]:
        return [adapter.info for adapter in self._adapters.values()]

    def get(self, model_id: str) -> BaseInstrumentPredictor:
        if model_id not in self._adapters:
            raise ModelNotFoundError(f"Không tìm thấy mô hình '{model_id}'.")
        return self._adapters[model_id]

    def default_model_id(self) -> str:
        for adapter in self._adapters.values():
            if adapter.info.is_default:
                return adapter.info.id
        if not self._adapters:
            raise ModelNotFoundError("Chưa có mô hình nào được đăng ký trong hệ thống.")
        return next(iter(self._adapters))


def load_default_registry(bundle_path: Path | None = None) -> ModelRegistry:
    """Populate the default registry with Kiệt's bundled models (and future team adapters)."""
    reg = ModelRegistry()
    resolved_bundle = bundle_path or get_settings().bundle_path
    for adapter in build_kiet_bundle_adapters(resolved_bundle):
        reg.register(adapter)
    return reg
