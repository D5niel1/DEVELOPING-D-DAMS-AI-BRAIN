"""Acceptance tests for the independent Duo application backend foundation."""

import unittest

from duo_runtime.calculator import CalculationError, calculate
from duo_runtime.store import SQLiteStore
from duo_runtime.tools import ToolRegistry


class CalculatorTests(unittest.TestCase):
    def test_arithmetic_and_precedence(self):
        self.assertEqual(calculate("2 + 3 * 4"), 14)
        self.assertEqual(calculate("(10 - 4) / 2"), 3)
        self.assertEqual(calculate("-2 ** 2"), -4)

    def test_rejects_code_and_names(self):
        for expression in ("__import__('os')", "open('x')", "2 + unknown", "[1, 2]"):
            with self.subTest(expression=expression):
                with self.assertRaises(CalculationError):
                    calculate(expression)

    def test_rejects_division_by_zero_and_large_exponents(self):
        with self.assertRaises(CalculationError):
            calculate("4 / 0")
        with self.assertRaises(CalculationError):
            calculate("2 ** 99")


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()

    def tearDown(self):
        self.store.close()

    def test_conversation_history_is_ordered_and_bounded(self):
        conversation = self.store.create_conversation("Test")
        conversation_id = conversation["id"]
        for index in range(4):
            self.store.append_message(conversation_id, "user", f"message {index}")
        messages = self.store.recent_messages(conversation_id, limit=2)
        self.assertEqual([item["content"] for item in messages], ["message 2", "message 3"])

    def test_messages_are_isolated_between_conversations(self):
        first = self.store.create_conversation()
        second = self.store.create_conversation()
        self.store.append_message(first["id"], "user", "private to first")
        self.assertEqual(self.store.recent_messages(second["id"]), [])

    def test_delete_requires_confirmation(self):
        conversation = self.store.create_conversation()
        with self.assertRaises(PermissionError):
            self.store.delete_conversation(conversation["id"])
        self.assertTrue(self.store.delete_conversation(conversation["id"], confirmed=True))

    def test_task_and_note_persistence_operations(self):
        task = self.store.create_task("Study", "Read chapter one")
        self.assertEqual(self.store.complete_task(task["id"])["status"], "completed")
        note = self.store.create_note("Idea", "Build Duo incrementally")
        self.assertEqual(self.store.get_note(note["id"])["content"], "Build Duo incrementally")
        self.assertEqual(self.store.update_note(note["id"], title="Updated", content="Revised")["title"], "Updated")

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.create_task(" ")


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.store = SQLiteStore()
        self.tools = ToolRegistry(self.store)

    def tearDown(self):
        self.store.close()

    def test_only_allowlisted_tools_are_exposed(self):
        self.assertIn("calculator.calculate", self.tools.names)
        self.assertNotIn("python.execute", self.tools.names)
        result = self.tools.execute("python.execute", {})
        self.assertEqual(result.status, "error")

    def test_tool_result_reflects_real_persisted_task(self):
        result = self.tools.execute("tasks.create", {"title": "Test backend"})
        self.assertEqual(result.status, "success")
        task_id = result.result["id"]
        self.assertEqual(self.store.get_task(task_id)["title"], "Test backend")

    def test_calculator_tool(self):
        result = self.tools.execute("calculator.calculate", {"expression": "6 * 7"})
        self.assertEqual(result.status, "success")
        self.assertEqual(result.result["value"], 42)


if __name__ == "__main__":
    unittest.main()
