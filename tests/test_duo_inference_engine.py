"""Tests for strict real-checkpoint inference boundaries."""

import tempfile
import unittest
from pathlib import Path

from brain.inference import DuoInferenceEngine, InferenceError


class StrictCheckpointTests(unittest.TestCase):
    def test_missing_checkpoint_fails_without_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "no-such-checkpoint.pt"
            with self.assertRaisesRegex(InferenceError, "No random model or mock response"):
                DuoInferenceEngine.from_checkpoint(missing)

    def test_unsupported_device_is_rejected(self):
        with self.assertRaises(ValueError):
            DuoInferenceEngine.from_checkpoint("not-used.pt", device="cuda")


if __name__ == "__main__":
    unittest.main()
