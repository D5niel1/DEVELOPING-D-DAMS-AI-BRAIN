"""Allowlisted deterministic tools for the first Duo chatbot milestone."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .calculator import CalculationError, calculate
from .contracts import ToolResult
from .store import SQLiteStore


ToolHandler = Callable[[dict[str, Any]], ToolResult]


class ToolRegistry:
    """Explicit registry; callers cannot dynamically import or execute tools."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store
        self._handlers: dict[str, ToolHandler] = {
            "calculator.calculate": self._calculate,
            "tasks.create": self._create_task,
            "tasks.list": self._list_tasks,
            "tasks.complete": self._complete_task,
            "notes.create": self._create_note,
            "notes.list": self._list_notes,
            "notes.get": self._get_note,
        }

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers))

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if not isinstance(name, str) or not name or len(name) > 80:
            return ToolResult("error", "unknown", display_message="Invalid tool name.")
        if not isinstance(arguments, dict):
            return ToolResult("error", name, display_message="Tool arguments must be an object.")
        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult("error", name, display_message="This tool is not available.")
        try:
            return handler(arguments)
        except (ValueError, KeyError, TypeError, CalculationError) as exc:
            return ToolResult("error", name, display_message=str(exc)[:500])
        except Exception:
            # Avoid leaking database paths, SQL details, or internal exceptions.
            return ToolResult("error", name, display_message="The operation could not be completed.")

    def _calculate(self, args: dict[str, Any]) -> ToolResult:
        value = calculate(args.get("expression"))
        return ToolResult("success", "calculator.calculate", {"value": value}, f"Result: {value}")

    def _create_task(self, args: dict[str, Any]) -> ToolResult:
        task = self._store.create_task(args.get("title"), args.get("details", ""))
        return ToolResult("success", "tasks.create", task, f"Created task: {task['title']}")

    def _list_tasks(self, args: dict[str, Any]) -> ToolResult:
        tasks = self._store.list_tasks(args.get("status"), args.get("limit", 100))
        return ToolResult("success", "tasks.list", tasks, f"Found {len(tasks)} task(s).")

    def _complete_task(self, args: dict[str, Any]) -> ToolResult:
        task = self._store.complete_task(args.get("task_id"))
        if task is None:
            raise KeyError("Task not found.")
        return ToolResult("success", "tasks.complete", task, f"Completed task: {task['title']}")

    def _create_note(self, args: dict[str, Any]) -> ToolResult:
        note = self._store.create_note(args.get("title"), args.get("content", ""))
        return ToolResult("success", "notes.create", note, f"Saved note: {note['title']}")

    def _list_notes(self, args: dict[str, Any]) -> ToolResult:
        notes = self._store.list_notes(args.get("limit", 100))
        return ToolResult("success", "notes.list", notes, f"Found {len(notes)} note(s).")

    def _get_note(self, args: dict[str, Any]) -> ToolResult:
        note = self._store.get_note(args.get("note_id"))
        if note is None:
            raise KeyError("Note not found.")
        return ToolResult("success", "notes.get", note, f"Retrieved note: {note['title']}")
