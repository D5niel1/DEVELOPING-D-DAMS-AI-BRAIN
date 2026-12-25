"""Shared, framework-neutral contracts for the Duo application layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


Role = Literal["system", "user", "assistant", "tool"]
ToolStatus = Literal["success", "needs_confirmation", "error"]


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str
    conversation_id: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Unsupported message role")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Message content must be a non-empty string")
        if len(self.content) > 20_000:
            raise ValueError("Message content exceeds the 20,000 character limit")


@dataclass(frozen=True, slots=True)
class ToolResult:
    status: ToolStatus
    tool_name: str
    result: Any = None
    display_message: str = ""
    operation_id: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"success", "needs_confirmation", "error"}:
            raise ValueError("Unsupported tool result status")
        if not self.tool_name or len(self.tool_name) > 80:
            raise ValueError("Invalid tool name")
        if len(self.display_message) > 2_000:
            raise ValueError("Tool display message is too long")
