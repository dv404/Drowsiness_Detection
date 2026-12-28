"""Real-time webcam drowsiness and yawn detection runner."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import imutils
from scipy.spatial import distance as dist

from .alarm import AlarmController
from .config import (
    EAR_CONSEC_FRAMES,
    EAR_THRESH,
    GRU_MODEL_PATH,
    HAAR_CASCADE_PATH,
    HEAD_PITCH_THRESH,
    LANDMARK_PREDICTOR_PATH,
    MAR_THRESH,
    MIN_RULE_FRAMES,
    MIN_YAWN_FRAMES,
    RULE_EAR_THRESH,
    RULE_MAR_THRESH,
    SCALER_STATS_PATH,
    SEQ_LENGTH,
)
from .features import LandmarkFeatureExtractor
from .model import LEVEL_LABELS, hybrid_predict_3level, load_artifacts


def _has_valid_eye_geometry(left_eye, right_eye) -> bool:
    """Return True if both eyes have non-degenerate horizontal corner spans."""
    if len(left_eye) < 6 or len(right_eye) < 6:
        return False
    left_span = dist.euclidean(left_eye[0], left_eye[3])
    right_span = dist.euclidean(right_eye[0], right_eye[3])
    return left_span > 1e-6 and right_span > 1e-6


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time Driver Drowsiness & Yawn Detection"
    )
    parser.add_argument(
        "-w", "--webcam", type=int, default=0, help="Webcam device index (default: 0)"
    )
    parser.add_argument(
        "-a",
        "--alarm",
        type=str,
        default="",
        help="Optional path to .wav/.aiff alarm sound file (uses system chime if omitted)",
    )
    parser.add_argument(
        "--no-alarm", action="store_true", help="Disable audio alarm output"
    )
    parser.add_argument(
        "--detector",
        choices=["haar", "hog"],
        default="haar",
        help="Face detector backend (default: haar for speed)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "rules", "hybrid"],
        default="auto",
        help="Detection mode: 'hybrid' uses GRU+rules, 'rules' uses EAR/MAR/pitch only",
    )
    parser.add_argument(
        "--ear-thresh", type=float, default=EAR_THRESH, help="EAR threshold for closed eyes"
    )
    parser.add_argument(
        "--ear-frames",
        type=int,
        default=EAR_CONSEC_FRAMES,
        help="Consecutive closed-eye frames to trigger drowsiness alert",
    )
    parser.add_argument(
        "--mar-thresh", type=float, default=MAR_THRESH, help="Normalized MAR threshold for yawn"
    )
    parser.add_argument(
        "--pitch-thresh",
        type=float,
        default=HEAD_PITCH_THRESH,
        help="Head pitch threshold (degrees) for nodding alert",
    )
    parser.add_argument(
        "--gru-model",
        type=str,
        default=str(GRU_MODEL_PATH),
        help="Path to trained Keras GRU model",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        default=str(SCALER_STATS_PATH),
        help="Path to saved scaler .npz (mean/std)",
    )
    return parser


def run_realtime(args: argparse.Namespace) -> int:
    """Run real-time webcam detection loop. Returns process exit code."""
    extractor = LandmarkFeatureExtractor(
        predictor_path=LANDMARK_PREDICTOR_PATH,
        detector_backend=args.detector,
        cascade_path=HAAR_CASCADE_PATH,
    )

    gru_model = None
    mean = None
    std = None
    if args.mode in ("auto", "hybrid"):
        model_path = Path(args.gru_model)
        scaler_path = Path(args.scaler)
        if model_path.exists() and scaler_path.exists():
            gru_model, mean, std = load_artifacts(model_path, scaler_path)
            print(f"-> Loaded hybrid GRU model from {model_path}")
        elif args.mode == "hybrid":
            print(
                f"Error: --mode hybrid requested, but model/scaler missing ({model_path}, {scaler_path}). "
                "Train first with scripts/train_gru.py or run with --mode rules."
            )
            return 1
        else:
            print("-> No saved GRU model found; running in physiological rules mode (EAR + MAR + Head Pitch).")

    alarm_path = args.alarm.strip() or None
    if alarm_path and not Path(alarm_path).is_file():
        print(f"Warning: alarm file '{alarm_path}' not found; falling back to system chime.")
        alarm_path = None
    alarm = AlarmController(alarm_path=alarm_path, enabled=not args.no_alarm)

    print(f"-> Opening webcam {args.webcam}...")
    cap = cv2.VideoCapture(args.webcam)
    if not cap.isOpened():
        print(f"Error: could not open webcam index {args.webcam}.")
        return 1

    eye_closed_counter = 0
    sequence = deque(maxlen=SEQ_LENGTH)
    print("-> Running Drowsiness Detection. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: failed to grab frame from webcam; stopping.")
                break

            frame = imutils.resize(frame, width=600)
            faces = extractor.extract_from_frame(frame)

            if faces:
                primary = faces[0]
                ear = primary["ear"]
                mar = primary["mar"]
                pitch = primary["pitch"]

                left_hull = cv2.convexHull(primary["left_eye"])
                right_hull = cv2.convexHull(primary["right_eye"])
                cv2.drawContours(frame, [left_hull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [right_hull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [primary["mouth"][:12]], -1, (0, 255, 0), 1)

                valid_geometry = _has_valid_eye_geometry(
                    primary["left_eye"], primary["right_eye"]
                )
                drowsy_rule = False
                if valid_geometry and 0.0 <= ear < 1.0:
                    if ear > 0.0:
                        sequence.append([ear, mar])
                    else:
                        # Valid zero EAR (closed eye with pixel-quantized vertical span):
                        # model excludes 0.0, so clear its sequence and use fallback rules.
                        sequence.clear()

                    if ear < args.ear_thresh:
                        eye_closed_counter += 1
                        if eye_closed_counter >= args.ear_frames:
                            drowsy_rule = True
                    else:
                        eye_closed_counter = 0
                else:
                    eye_closed_counter = 0
                    sequence.clear()

                yawn_rule = mar > args.mar_thresh
                nod_rule = abs(pitch) > args.pitch_thresh

                status_text = "ALERT"
                status_color = (0, 255, 0)

                if gru_model is not None and len(sequence) == SEQ_LENGTH:
                    level, prob, _ = hybrid_predict_3level(
                        gru_model,
                        list(sequence),
                        mean,
                        std,
                        ear_thresh=RULE_EAR_THRESH,
                        min_frames=MIN_RULE_FRAMES,
                        mar_thresh=RULE_MAR_THRESH,
                        min_yawn_frames=MIN_YAWN_FRAMES,
                    )
                    label_name, _, _ = LEVEL_LABELS[level]
                    status_text = f"{label_name} ({prob:.2f})"
                    if level == 2:
                        status_color = (0, 0, 255)
                        alarm.trigger("Drowsiness detected")
                    elif level == 1:
                        status_color = (0, 200, 255)
                else:
                    if drowsy_rule:
                        status_text = "DROWSINESS ALERT!"
                        status_color = (0, 0, 255)
                        alarm.trigger("Drowsiness detected")
                    elif yawn_rule:
                        status_text = "YAWN WARNING"
                        status_color = (0, 200, 255)
                        alarm.trigger("Yawn detected")
                    elif nod_rule:
                        status_text = "HEAD NOD WARNING"
                        status_color = (0, 165, 255)

                # Non-overlapping HUD layout
                cv2.putText(
                    frame,
                    f"Status: {status_text}",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2,
                )
                if drowsy_rule and yawn_rule:
                    cv2.putText(
                        frame,
                        "YAWN DETECTED",
                        (15, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 200, 255),
                        2,
                    )

                cv2.putText(
                    frame,
                    f"EAR: {ear:.2f}  MAR: {mar:.2f}  Pitch: {pitch:.1f}",
                    (15, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
            else:
                eye_closed_counter = 0
                sequence.clear()

            cv2.imshow("Drowsiness Detection System", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_realtime(args)
