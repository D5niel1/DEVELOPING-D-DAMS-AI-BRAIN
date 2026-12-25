"""Runtime tests verify that no assistant reply is fabricated when weights are absent."""

import unittest

from duo_runtime.brain_adapter import BrainUnavailableError
from duo_runtime.chat import ChatRuntime
from duo_runtime.store import SQLiteStore


class UnavailableBrain:
    def generate(self, prompt: str, *, max_new_tokens: int = 64) -> str:
        raise BrainUnavailableError("Real Duo checkpoint is unavailable.")


class ChatRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.runtime = ChatRuntime(self.store, UnavailableBrain())

    def tearDown(self):
        self.store.close()

    def test_conversation_creation_and_history(self):
        conversation = self.runtime.create_conversation("Test")
        self.assertEqual(self.runtime.history(conversation["id"]), [])

    def test_missing_brain_does_not_fabricate_assistant_message(self):
        conversation = self.runtime.create_conversation()
        with self.assertRaises(BrainUnavailableError):
            self.runtime.send(conversation["id"], "Hello Duo")
        history = self.runtime.history(conversation["id"])
        self.assertEqual([m["role"] for m in history], ["user"])

    def test_missing_conversation_is_rejected(self):
        with self.assertRaises(KeyError):
            self.runtime.send("not-a-real-id", "Hello")


if __name__ == "__main__":
    unittest.main()
