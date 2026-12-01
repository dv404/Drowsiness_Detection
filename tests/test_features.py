"""Unit and integration tests for facial landmark geometry and feature extraction."""

import sys
from pathlib import Path
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from drowsiness.config import DATA_DIR, LANDMARK_PREDICTOR_PATH
from drowsiness.features import (
    LandmarkFeatureExtractor,
    add_temporal_deltas,
    compute_ear,
    compute_head_pitch,
    compute_mar,
)


class TestFeatures(unittest.TestCase):
    def test_compute_ear_open_vs_closed(self):
        open_eye = np.array(
            [[0, 0], [1, 2], [3, 2], [4, 0], [3, -2], [1, -2]], dtype=float
        )
        closed_eye = np.array(
            [[0, 0], [1, 0.2], [3, 0.2], [4, 0], [3, -0.2], [1, -0.2]], dtype=float
        )
        self.assertGreater(compute_ear(open_eye), 0.3)
        self.assertLess(compute_ear(closed_eye), 0.15)

    def test_compute_ear_zero_horizontal_guard(self):
        degenerate = np.zeros((6, 2), dtype=float)
        self.assertEqual(compute_ear(degenerate), 0.0)

    def test_compute_mar_scale_invariance_and_yawn(self):
        mouth = np.zeros((20, 2), dtype=float)
        mouth[12] = [0.0, 0.0]
        mouth[16] = [10.0, 0.0]
        # Closed mouth
        mouth[13], mouth[19] = [3.0, 0.2], [3.0, -0.2]
        mouth[14], mouth[18] = [5.0, 0.2], [5.0, -0.2]
        mouth[15], mouth[17] = [7.0, 0.2], [7.0, -0.2]
        mar_closed = compute_mar(mouth)
        self.assertLess(mar_closed, 0.1)

        # Wide yawn
        mouth[13], mouth[19] = [3.0, 3.0], [3.0, -3.0]
        mouth[14], mouth[18] = [5.0, 3.5], [5.0, -3.5]
        mouth[15], mouth[17] = [7.0, 3.0], [7.0, -3.0]
        mar_yawn = compute_mar(mouth)
        self.assertGreater(mar_yawn, 0.8)

        # Scale invariance: 2.5x zoom yields identical MAR
        self.assertAlmostEqual(mar_yawn, compute_mar(mouth * 2.5), places=6)

    def test_add_temporal_deltas_2d_and_3d(self):
        seq_2d = np.array([[0.30, 0.20], [0.25, 0.30], [0.20, 0.50]], dtype=np.float32)
        out_2d = add_temporal_deltas(seq_2d)
        self.assertEqual(out_2d.shape, (3, 4))
        np.testing.assert_allclose(out_2d[0], [0.30, 0.20, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out_2d[1], [0.25, 0.30, -0.05, 0.10], atol=1e-6)
        np.testing.assert_allclose(out_2d[2], [0.20, 0.50, -0.05, 0.20], atol=1e-6)

        seq_3d = np.stack([seq_2d, seq_2d * 2.0], axis=0)
        out_3d = add_temporal_deltas(seq_3d)
        self.assertEqual(out_3d.shape, (2, 3, 4))
        # Idempotent if already 4 features
        np.testing.assert_allclose(add_temporal_deltas(out_3d), out_3d, atol=1e-6)

    def test_compute_head_pitch_finite(self):
        shape = np.zeros((68, 2), dtype=float)
        shape[30] = [320, 240]
        shape[8] = [320, 400]
        shape[36] = [240, 180]
        shape[45] = [400, 180]
        shape[48] = [270, 330]
        shape[54] = [370, 330]
        pitch = compute_head_pitch(shape, (480, 640, 3))
        self.assertTrue(np.isfinite(pitch))

    def test_real_sample_landmark_extraction(self):
        sample_dir = DATA_DIR / "notdrowsy"
        if not LANDMARK_PREDICTOR_PATH.exists() or not sample_dir.exists():
            self.skipTest("Dataset or dlib predictor missing")
        sample_imgs = sorted(sample_dir.glob("*.jpg"))[:5]
        extractor = LandmarkFeatureExtractor(
            predictor_path=LANDMARK_PREDICTOR_PATH, detector_backend="hog"
        )
        extracted = [extractor.extract_ear_mar_from_image(p) for p in sample_imgs]
        valid = [f for f in extracted if f is not None]
        self.assertTrue(len(valid) >= 1)
        ear, mar = valid[0]
        self.assertGreater(ear, 0.05)
        self.assertLess(ear, 0.8)
        self.assertGreaterEqual(mar, 0.0)


if __name__ == "__main__":
    unittest.main()
