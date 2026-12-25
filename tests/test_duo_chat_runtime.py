"""Chat runtime tests without substituting a fake language model."""

import unittest

from duo_runtime.brain_adapter import BrainUnavailableError
from duo_runtime.chat import ChatRuntime
from duo_runtime.store import SQLiteStore


class ChatRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.runtime = ChatRuntime(self.store, brain=None)

    def tearDown(self):
        self.store.close()

    def test_conversation_creation_and_history(self):
        conversation = self.runtime.create_conversation("Test")
        self.assertEqual(self.runtime.history(conversation["id"]), [])

    def test_missing_real_brain_does_not_fabricate_assistant_message(self):
        conversation = self.runtime.create_conversation()
        with self.assertRaisesRegex(BrainUnavailableError, "No response was generated"):
            self.runtime.send(conversation["id"], "Hello Duo")
        history = self.runtime.history(conversation["id"])
        self.assertEqual(history, [])

    def test_missing_conversation_is_rejected(self):
        with self.assertRaises(KeyError):
            self.runtime.send("not-a-real-id", "Hello")

    def test_prompt_serialization_uses_only_conversation_roles(self):
        prompt = ChatRuntime._build_prompt([
            {"role": "user", "content": "Hello"},
            {"role": "tool", "content": "internal"},
            {"role": "assistant", "content": "Hi"},
        ])
        self.assertEqual(prompt, "User: Hello\nDuo: Hi\nDuo:")


if __name__ == "__main__":
    unittest.main()
