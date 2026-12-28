"""Tests for GRU architecture, physiological rules, hybrid prediction, and persistence."""

import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from drowsiness.dataset import fit_standard_scaler
from drowsiness.features import add_temporal_deltas
from drowsiness.model import (
    build_gru_model,
    hybrid_predict_3level,
    load_artifacts,
    rule_check_sequence,
    save_artifacts,
)


class TestModelHybrid(unittest.TestCase):
    def test_rule_check_on_raw_values(self):
        alert_seq = np.tile([0.32, 0.25], (30, 1))
        self.assertEqual(rule_check_sequence(alert_seq), 0)

        # Brief normal blink (5 frames) should NOT trigger sustained 30-frame rule
        brief_blink_seq = np.tile([0.32, 0.25], (30, 1))
        brief_blink_seq[:5, 0] = 0.18
        self.assertEqual(rule_check_sequence(brief_blink_seq), 0)

        # Sustained eye closure (>=12 frames < 0.21) triggers rule
        closed_eye_seq = np.tile([0.32, 0.25], (30, 1))
        closed_eye_seq[:12, 0] = 0.18
        self.assertEqual(rule_check_sequence(closed_eye_seq), 1)

        # Sustained yawn (>=8 frames > 0.75) triggers rule
        yawn_seq = np.tile([0.32, 0.25], (30, 1))
        yawn_seq[5:14, 1] = 0.80
        self.assertEqual(rule_check_sequence(yawn_seq), 1)

    def test_separate_blinks_and_mouth_movements_do_not_accumulate(self):
        seq = np.tile([0.32, 0.25], (30, 1))
        seq[::2] = [0.16, 0.85]
        self.assertEqual(rule_check_sequence(seq), 0)
        seq[:12, 0] = 0.15
        seq[6, 0] = np.nan
        self.assertEqual(rule_check_sequence(seq), 0)

    def test_hybrid_predict_with_2d_raw_sequence_and_roundtrip(self):
        model = build_gru_model(seq_length=30, num_features=4)
        self.assertEqual(model.input_shape, (None, 30, 4))
        self.assertEqual(model.output_shape, (None, 1))

        X_raw = np.tile([0.30, 0.25], (4, 30, 1)).astype(np.float32)
        X_4f = add_temporal_deltas(X_raw)
        mean, std = fit_standard_scaler(X_4f)

        # Must accept raw (30, 2) sequence without Matrix size-incompatible crash
        level, prob, rule = hybrid_predict_3level(model, X_raw[0], mean, std)
        self.assertIn(level, (0, 1, 2))
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertEqual(rule, 0)

        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "test_gru.keras"
            s_path = Path(tmp) / "test_scaler.npz"
            save_artifacts(model, mean, std, m_path, s_path)
            loaded_m, loaded_mean, loaded_std = load_artifacts(m_path, s_path)
            np.testing.assert_allclose(loaded_mean, mean)
            np.testing.assert_allclose(loaded_std, std)
            level2, prob2, rule2 = hybrid_predict_3level(
                loaded_m, X_raw[0], loaded_mean, loaded_std
            )
            self.assertEqual(level, level2)
            self.assertAlmostEqual(prob, prob2, places=5)
            self.assertEqual(rule, rule2)


if __name__ == "__main__":
    unittest.main()
