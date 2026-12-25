"""Conversation orchestration using the real Duo brain adapter only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .brain_adapter import BrainAdapter, BrainUnavailableError
from .store import SQLiteStore


@dataclass(frozen=True, slots=True)
class ChatReply:
    conversation_id: str
    user_message: dict[str, Any]
    assistant_message: dict[str, Any]
    model: str = "duo-v0"


class ChatRuntime:
    """Persists a user turn, builds bounded context, and invokes real Duo.

    A missing brain is represented as unavailable, never replaced by a fake.
    Tool invocation is intentionally deferred until a validated structured
    action protocol exists.
    """

    def __init__(
        self, store: SQLiteStore, brain: BrainAdapter | None, *, max_history: int = 8
    ) -> None:
        if not 1 <= max_history <= 30:
            raise ValueError("max_history must be between 1 and 30.")
        self._store = store
        self._brain = brain
        self._max_history = max_history

    @property
    def brain_available(self) -> bool:
        return self._brain is not None

    def create_conversation(self, title: str = "") -> dict[str, Any]:
        return self._store.create_conversation(title)

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._store.list_conversations(limit)

    def history(self, conversation_id: str, limit: int = 30) -> list[dict[str, Any]]:
        if self._store.get_conversation(conversation_id) is None:
            raise KeyError("Conversation not found.")
        return self._store.recent_messages(conversation_id, limit)

    def send(self, conversation_id: str, content: str) -> ChatReply:
        if self._store.get_conversation(conversation_id) is None:
            raise KeyError("Conversation not found.")
        if self._brain is None:
            raise BrainUnavailableError(
                "Real Duo checkpoint is unavailable. No response was generated."
            )
        user_message = self._store.append_message(conversation_id, "user", content)
        history = self._store.recent_messages(conversation_id, self._max_history)
        prompt = self._build_prompt(history)
        response = self._brain.generate(prompt, max_new_tokens=64)
        if not response.strip():
            raise BrainUnavailableError("Duo did not produce a usable response.")
        assistant_message = self._store.append_message(
            conversation_id, "assistant", response.strip()
        )
        return ChatReply(conversation_id, user_message, assistant_message)

    @staticmethod
    def _build_prompt(history: list[dict[str, Any]]) -> str:
        # Provisional serialization only; this is not evidence of instruction tuning.
        return "".join(
            f"{'User' if item['role'] == 'user' else 'Duo'}: {item['content']}\n"
            for item in history
            if item["role"] in {"user", "assistant"}
        ) + "Duo:"
