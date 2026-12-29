import unittest

from backend.ml.replay import replay
from backend.ml.windows import calibrate, describe, normalize


class PipelineTests(unittest.TestCase):
    def test_calibration_uses_contiguous_open_eyes(self):
        frames = [(t, 0, (.3, .3, .08, .35)) for t in range(0, 5000, 200)]
        frames[6] = 1200, 0, None
        end, baseline = calibrate(frames)
        self.assertEqual(end, 4400)
        self.assertEqual(baseline, [.3, .3, .35])
        row = normalize((.15, .15, .08, .35), baseline)
        self.assertEqual(row, [1, .16, 0])

    def test_statistics_order(self):
        stats = describe([[0, 0, 0], [2, 2, 0]])
        self.assertEqual(len(stats), 23)
        self.assertEqual(stats[:6], [1, 1, 0, 1, 1, 0])
        self.assertEqual(stats[-2:], [.5, .5])

    def test_fast_droop_history_and_recording_reset(self):
        rows = [dict(name=name, t=t, x=[[.7, .16, 0]] * 16)
                for name, t in [("a", 0), ("a", 200), ("a", 400), ("a", 600), ("b", 800), ("b", 1600)]]
        scores, warnings = replay(rows, [.96] * 6, [.1] * 6)
        self.assertEqual(scores, [.96] * 6)
        self.assertEqual(warnings, [0, 0, 0, 1, 0, 0])
