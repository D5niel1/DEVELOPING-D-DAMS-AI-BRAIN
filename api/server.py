"""Local-only WSGI API and static frontend server for Duo V1.

Run with: python -m api.server
Binds to loopback by default. No authentication or public deployment is included.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from wsgiref.simple_server import make_server

from duo_runtime import BrainUnavailableError, ChatRuntime, RealDuoAdapter, SQLiteStore

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
DATABASE = Path(os.environ.get("DUO_DATABASE", str(ROOT / "data" / "duo.sqlite3")))
CHECKPOINT = os.environ.get("DUO_CHECKPOINT", "")
HOST = os.environ.get("DUO_HOST", "127.0.0.1")
PORT = int(os.environ.get("DUO_PORT", "8765"))

_store: SQLiteStore | None = None
_runtime: ChatRuntime | None = None
_brain_error: str | None = None


def _runtime_instance() -> ChatRuntime:
    global _store, _runtime, _brain_error
    if _runtime is not None:
        return _runtime
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    _store = SQLiteStore(DATABASE)
    adapter = None
    if CHECKPOINT:
        try:
            adapter = RealDuoAdapter.from_checkpoint(CHECKPOINT)
            _brain_error = None
        except BrainUnavailableError as exc:
            _brain_error = str(exc)
    else:
        _brain_error = "DUO_CHECKPOINT is not configured. Real Duo weights are unavailable."
    _runtime = ChatRuntime(_store, adapter)
    return _runtime


def _json(start_response, status: str, value: dict[str, Any]):
    body = json.dumps(value, ensure_ascii=False).encode("utf-8")
    start_response(status, [("Content-Type", "application/json; charset=utf-8"),
                            ("Content-Length", str(len(body))),
                            ("Cache-Control", "no-store")])
    return [body]


def _read_json(environ) -> dict[str, Any]:
    try:
        length = int(environ.get("CONTENT_LENGTH") or "0")
    except ValueError as exc:
        raise ValueError("Invalid request length.") from exc
    if length < 1 or length > 24_000:
        raise ValueError("Request body must be between 1 and 24,000 bytes.")
    raw = environ["wsgi.input"].read(length)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Request body must be valid UTF-8 JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


def application(environ, start_response):
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = unquote(environ.get("PATH_INFO", "/"))
    try:
        runtime = _runtime_instance()
        if path == "/api/health" and method == "GET":
            return _json(start_response, "200 OK", {
                "status": "ok",
                "brain_available": runtime._brain is not None,
                "brain_error": _brain_error,
                "model": "duo-v0",
            })
        if path == "/api/conversations" and method == "GET":
            return _json(start_response, "200 OK", {
                "conversations": runtime.list_conversations()
            })
        if path == "/api/conversations" and method == "POST":
            data = _read_json(environ)
            conversation = runtime.create_conversation(data.get("title", ""))
            return _json(start_response, "201 Created", conversation)
        if path.startswith("/api/conversations/") and path.endswith("/messages") and method == "GET":
            conversation_id = path[len("/api/conversations/"):-len("/messages")].strip("/")
            return _json(start_response, "200 OK", {
                "messages": runtime.history(conversation_id)
            })
        if path == "/api/chat" and method == "POST":
            data = _read_json(environ)
            conversation_id = data.get("conversation_id")
            message = data.get("message")
            if not isinstance(conversation_id, str) or not isinstance(message, str):
                raise ValueError("conversation_id and message are required.")
            reply = runtime.send(conversation_id, message)
            return _json(start_response, "200 OK", {
                "conversation_id": reply.conversation_id,
                "user_message": reply.user_message,
                "assistant_message": reply.assistant_message,
                "model": reply.model,
            })
        if path.startswith("/api/"):
            return _json(start_response, "404 Not Found", {"error": "API route not found."})

        relative = "index.html" if path == "/" else path.lstrip("/")
        candidate = (FRONTEND / relative).resolve()
        if FRONTEND.resolve() not in candidate.parents and candidate != FRONTEND.resolve():
            return _json(start_response, "400 Bad Request", {"error": "Invalid asset path."})
        if not candidate.is_file():
            return _json(start_response, "404 Not Found", {"error": "Asset not found."})
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
        }.get(candidate.suffix, "application/octet-stream")
        body = candidate.read_bytes()
        start_response("200 OK", [("Content-Type", content_type),
                                  ("Content-Length", str(len(body))),
                                  ("X-Content-Type-Options", "nosniff")])
        return [body]
    except KeyError as exc:
        return _json(start_response, "404 Not Found", {"error": str(exc).strip("'")})
    except BrainUnavailableError as exc:
        return _json(start_response, "503 Service Unavailable", {"error": str(exc)})
    except ValueError as exc:
        return _json(start_response, "400 Bad Request", {"error": str(exc)})
    except Exception:
        return _json(start_response, "500 Internal Server Error", {
            "error": "The Duo backend encountered an internal error."
        })


def main() -> None:
    _runtime_instance()
    print(f"Duo local server: http://{HOST}:{PORT}")
    print("This server is loopback-only by default; do not expose it publicly.")
    if _brain_error:
        print(f"Brain unavailable: {_brain_error}")
    with make_server(HOST, PORT, application) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
