"""Camera-free tests for real-time state reset on missing faces and invalid EAR."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from drowsiness import realtime
from drowsiness.config import SEQ_LENGTH


def _make_face(
    ear: float,
    mar: float = 0.2,
    pitch: float = 0.0,
    degenerate_eye: bool = False,
) -> list[dict]:
    if degenerate_eye:
        eye = np.zeros((6, 2), dtype=np.int32)
    else:
        eye = np.array([[0, 0], [1, 1], [2, 1], [3, 0], [2, -1], [1, -1]], dtype=np.int32)
    mouth = np.zeros((20, 2), dtype=np.int32)
    return [
        {
            "ear": ear,
            "mar": mar,
            "pitch": pitch,
            "left_eye": eye,
            "right_eye": eye,
            "mouth": mouth,
        }
    ]


def _run_mocked_realtime(frame_faces: list[list[dict]], ear_frames: int = 3) -> list[str]:
    cap = MagicMock()
    cap.isOpened.return_value = True
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cap.read.side_effect = [(True, dummy_frame.copy()) for _ in frame_faces] + [
        (False, None)
    ]

    extractor = MagicMock()
    extractor.extract_from_frame.side_effect = frame_faces

    statuses: list[str] = []

    def capture_put_text(_img, text, _org, *_args, **_kwargs):
        if text.startswith("Status: "):
            statuses.append(text)

    args = SimpleNamespace(
        webcam=0,
        alarm="",
        no_alarm=True,
        detector="haar",
        mode="rules",
        ear_thresh=0.25,
        ear_frames=ear_frames,
        mar_thresh=0.60,
        pitch_thresh=15.0,
        gru_model="",
        scaler="",
    )
    with patch.object(realtime, "LandmarkFeatureExtractor", return_value=extractor), \
        patch.object(realtime.cv2, "VideoCapture", return_value=cap), \
        patch.object(realtime.cv2, "imshow"), \
        patch.object(realtime.cv2, "waitKey", return_value=ord("a")), \
        patch.object(realtime.cv2, "destroyAllWindows"), \
        patch.object(realtime.cv2, "putText", side_effect=capture_put_text):
        exit_code = realtime.run_realtime(args)

    assert exit_code == 0
    return statuses


class TestRealtimeStateReset(unittest.TestCase):
    def test_contiguous_closed_eyes_trigger_alert(self):
        statuses = _run_mocked_realtime(
            [_make_face(0.15), _make_face(0.15), _make_face(0.15)], ear_frames=3
        )
        self.assertEqual(
            statuses, ["Status: ALERT", "Status: ALERT", "Status: DROWSINESS ALERT!"]
        )

    def test_missing_face_gap_resets_eye_counter(self):
        statuses = _run_mocked_realtime(
            [_make_face(0.15), _make_face(0.15), [], _make_face(0.15)], ear_frames=3
        )
        self.assertEqual(statuses, ["Status: ALERT", "Status: ALERT", "Status: ALERT"])

    def test_invalid_ear_resets_eye_counter(self):
        statuses = _run_mocked_realtime(
            [
                _make_face(0.15),
                _make_face(0.15),
                _make_face(0.0, degenerate_eye=True),
                _make_face(0.15),
            ],
            ear_frames=3,
        )
        self.assertEqual(
            statuses,
            ["Status: ALERT", "Status: ALERT", "Status: ALERT", "Status: ALERT"],
        )

    def test_valid_zero_ear_counts_as_closed_for_fallback(self):
        statuses = _run_mocked_realtime(
            [_make_face(0.15), _make_face(0.15), _make_face(0.0)],
            ear_frames=3,
        )
        self.assertEqual(
            statuses,
            ["Status: ALERT", "Status: ALERT", "Status: DROWSINESS ALERT!"],
        )

    def _run_hybrid_gap_case(self, gap_frame: list[dict]) -> list[list[list[float]]]:
        pre_gap = [_make_face(0.20, mar=0.1) for _ in range(SEQ_LENGTH - 5)]
        post_gap_short = [_make_face(0.30, mar=0.2) for _ in range(SEQ_LENGTH - 1)]
        post_gap_full = [_make_face(0.30, mar=0.2) for _ in range(SEQ_LENGTH)]

        # Sequence: 25 valid -> gap -> 29 valid (must NOT predict) -> 1 more valid (30 total -> MUST predict)
        frame_faces = pre_gap + [gap_frame] + post_gap_short + [post_gap_full[-1]]

        cap = MagicMock()
        cap.isOpened.return_value = True
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cap.read.side_effect = [(True, dummy_frame.copy()) for _ in frame_faces] + [
            (False, None)
        ]

        extractor = MagicMock()
        extractor.extract_from_frame.side_effect = frame_faces

        seen_sequences: list[list[list[float]]] = []

        def fake_predict(_model, seq, _mean, _std, **_kwargs):
            seen_sequences.append(list(seq))
            return 0, 0.1, 0

        fake_path = MagicMock(spec=Path)
        fake_path.exists.return_value = True

        args = SimpleNamespace(
            webcam=0,
            alarm="",
            no_alarm=True,
            detector="haar",
            mode="hybrid",
            ear_thresh=0.25,
            ear_frames=3,
            mar_thresh=0.60,
            pitch_thresh=15.0,
            gru_model="dummy_model.keras",
            scaler="dummy_scaler.npz",
        )
        with patch.object(realtime, "LandmarkFeatureExtractor", return_value=extractor), \
            patch.object(realtime, "Path", return_value=fake_path), \
            patch.object(realtime, "load_artifacts", return_value=(MagicMock(), np.zeros(4), np.ones(4))), \
            patch.object(realtime, "hybrid_predict_3level", side_effect=fake_predict), \
            patch.object(realtime.cv2, "VideoCapture", return_value=cap), \
            patch.object(realtime.cv2, "imshow"), \
            patch.object(realtime.cv2, "waitKey", return_value=ord("a")), \
            patch.object(realtime.cv2, "destroyAllWindows"), \
            patch.object(realtime.cv2, "putText"):
            exit_code = realtime.run_realtime(args)

        self.assertEqual(exit_code, 0)
        return seen_sequences

    def test_hybrid_sequence_cleared_on_missing_face_gap(self):
        seen = self._run_hybrid_gap_case([])
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen[0]), SEQ_LENGTH)
        # All frames in the predicted sequence must come from after the gap (EAR=0.30)
        self.assertTrue(all(ear == 0.30 for ear, _ in seen[0]))

    def test_hybrid_sequence_cleared_on_invalid_ear_gap(self):
        seen = self._run_hybrid_gap_case(_make_face(0.0, mar=0.9))
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen[0]), SEQ_LENGTH)
        self.assertTrue(all(ear == 0.30 for ear, _ in seen[0]))


if __name__ == "__main__":
    unittest.main()
