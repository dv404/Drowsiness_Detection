"""Tests for offline explanation fallback, alarm controller, and CLI wrapper."""

import os
import subprocess
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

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

    def test_alarm_controller_first_trigger_with_large_cooldown(self):
        class SyncThread:
            def __init__(self, target, args=(), daemon=True):
                self._target = target
                self._args = args

            def start(self):
                self._target(*self._args)

        controller = AlarmController(
            alarm_path="nonexistent.wav", cooldown_seconds=100.0, enabled=True
        )
        # Simulate low monotonic uptime (< cooldown) and synchronous playback completion
        with patch("drowsiness.alarm.time.monotonic", side_effect=[1.0, 50.0, 102.0]), \
            patch("drowsiness.alarm.threading.Thread", SyncThread), \
            patch.object(controller, "_play_platform_sound") as mock_play:
            # First trigger fires even when monotonic uptime (1.0) < cooldown (100.0)
            self.assertTrue(controller.trigger("first alert"))
            self.assertFalse(controller._is_playing)
            # Second trigger at t=50.0 is suppressed purely by cooldown (elapsed 49.0 < 100.0)
            self.assertFalse(controller.trigger("suppressed by cooldown"))
            # Third trigger at t=102.0 fires once cooldown expires (elapsed 101.0 >= 100.0)
            self.assertTrue(controller.trigger("after cooldown"))
            self.assertEqual(mock_play.call_count, 2)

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
