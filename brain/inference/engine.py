"""Strict local inference using a saved Duo checkpoint.

There is deliberately no random-weight fallback, mock response, hosted model,
or automatic checkpoint creation. If a usable checkpoint is absent, loading
fails and the caller must surface that failure.
"""

from __future__ import annotations

from pathlib import Path

import torch

from brain.model.duo import DuoTransformer, generate_greedy, load_checkpoint
from brain.tokenizer import ByteTokenizer


class InferenceError(RuntimeError):
    """Raised when real Duo inference cannot be performed."""


class DuoInferenceEngine:
    """Loads one real saved checkpoint and generates a local continuation.

    This is a base language-model continuation interface, not yet a trained
    instruction-following chat model. The caller supplies the exact prompt
    format; this class does not invent a chat template.
    """

    def __init__(self, model: DuoTransformer, *, device: str = "cpu") -> None:
        if not isinstance(model, DuoTransformer):
            raise TypeError("model must be a loaded DuoTransformer checkpoint")
        if device != "cpu":
            raise ValueError("Duo v0 inference currently supports CPU only.")
        self._model = model.to(torch.device(device))
        self._model.eval()
        self._tokenizer = ByteTokenizer()
        self._device = torch.device(device)

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str | Path, *, device: str = "cpu"
    ) -> "DuoInferenceEngine":
        path = Path(checkpoint_path).expanduser()
        if not path.is_file():
            raise InferenceError(
                f"Duo checkpoint not found at {path}. "
                "No random model or mock response will be substituted."
            )
        if device != "cpu":
            raise ValueError("Duo v0 inference currently supports CPU only.")
        try:
            model = load_checkpoint(path, map_location=device)
        except (OSError, ValueError, RuntimeError) as exc:
            raise InferenceError(f"Could not load the Duo checkpoint: {exc}") from exc
        return cls(model, device=device)

    @property
    def parameter_count(self) -> int:
        return self._model.parameter_count

    @property
    def context_length(self) -> int:
        return self._model.model_config.context_length

    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 256:
            raise ValueError("max_new_tokens must be an integer from 1 to 256")

        token_ids = self._tokenizer.encode(prompt, add_special_tokens=True)
        if len(token_ids) > self.context_length:
            raise ValueError(
                f"Prompt uses {len(token_ids)} tokens; Duo v0 supports "
                f"at most {self.context_length} tokens including special tokens."
            )

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self._device)
        try:
            generated = generate_greedy(
                self._model,
                input_ids,
                max_new_tokens,
                eos_token_id=self._tokenizer.special_token_ids["<eos>"],
                pad_token_id=self._tokenizer.special_token_ids["<pad>"],
            )
            continuation_ids = generated[0, len(token_ids):].tolist()
            if self._tokenizer.special_token_ids["<eos>"] in continuation_ids:
                continuation_ids = continuation_ids[
                    : continuation_ids.index(self._tokenizer.special_token_ids["<eos>"])
                ]
            continuation_ids = [
                token_id for token_id in continuation_ids
                if token_id != self._tokenizer.special_token_ids["<pad>"]
            ]
            return self._tokenizer.decode(continuation_ids, skip_special_tokens=True)
        except (ValueError, RuntimeError, UnicodeError) as exc:
            raise InferenceError(f"Duo generation failed: {exc}") from exc
