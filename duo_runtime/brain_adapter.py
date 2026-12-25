"""Adapter boundary for the real Duo v0 inference engine.

No fallback model, scripted response, or fake brain is provided.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from brain.inference import DuoInferenceEngine, InferenceError


class BrainUnavailableError(RuntimeError):
    """Raised when real Duo weights are not available."""


class BrainAdapter(Protocol):
    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> str: ...


class RealDuoAdapter:
    def __init__(self, engine: DuoInferenceEngine) -> None:
        self._engine = engine

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path) -> "RealDuoAdapter":
        try:
            engine = DuoInferenceEngine.from_checkpoint(checkpoint_path)
        except (InferenceError, ValueError) as exc:
            raise BrainUnavailableError(str(exc)) from exc
        return cls(engine)

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> str:
        try:
            response = self._engine.generate(prompt, max_new_tokens=max_new_tokens)
        except Exception as exc:
            raise BrainUnavailableError(f"Real Duo inference failed: {exc}") from exc
        if not response.strip():
            raise BrainUnavailableError("Duo returned an empty continuation.")
        return response
