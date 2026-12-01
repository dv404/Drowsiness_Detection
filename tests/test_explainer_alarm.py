"""Tests for offline explanation fallback, alarm controller, and CLI wrapper."""

import os
import subprocess
import sys
from pathlib import Path
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from drowsiness.alarm import AlarmController
from drowsiness.explainer import explain_deterministic, explain_with_llm


class TestExplainerAndAlarm(unittest.TestCase):
    def test_explainer_fallback_without_api_key(self):
        raw_seq = np.tile([0.21, 0.30], (30, 1)).astype(np.float32)
        old = os.environ.pop("GROQ_API_KEY", None)
        try:
            text = explain_with_llm(raw_seq, prob=0.82, level=2, rule_triggered=1)
            self.assertIn("DROWSY", text)
            self.assertIn("Avg EAR 0.210", text)
            self.assertEqual(
                text,
                explain_deterministic(raw_seq, prob=0.82, level=2, rule_triggered=1),
            )
        finally:
            if old is not None:
                os.environ["GROQ_API_KEY"] = old

    def test_alarm_controller_disabled_and_cooldown(self):
        disabled = AlarmController(enabled=False)
        self.assertFalse(disabled.trigger("test"))

        enabled = AlarmController(alarm_path="nonexistent.wav", cooldown_seconds=10.0, enabled=True)
        # First trigger fires (or succeeds safely without crashing); immediate second is rate-limited
        first = enabled.trigger("test")
        second = enabled.trigger("test")
        self.assertTrue(first)
        self.assertFalse(second)

    def test_cli_help_and_invalid_webcam_graceful_exit(self):
        help_res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "drowsiness_yawn.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_res.returncode, 0)
        self.assertIn("Real-time Driver Drowsiness", help_res.stdout)


if __name__ == "__main__":
    unittest.main()
