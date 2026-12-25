"""Independent application runtime primitives for Duo Chatbot V1.

This package does not start a server or load the Duo model. It is safe to test
without Manus-owned work, a trained checkpoint, or external services.
"""

from .contracts import Message, ToolResult

__all__ = ["Message", "ToolResult"]
