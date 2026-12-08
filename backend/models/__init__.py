"""Pluggable model registry and adapters package."""

from .base import BaseInstrumentPredictor
from .registry import ModelRegistry, load_default_registry

__all__ = ["BaseInstrumentPredictor", "ModelRegistry", "load_default_registry"]
