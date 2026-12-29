"""Extract sparse face landmarks from local NTHU-style daytime recordings."""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/landmarks.jsonl"
POINTS = (33, 133, 362, 263, 78, 308, 13, 14, 160, 144, 158, 153, 385, 380, 387, 373, 1, 152, 10)
STEP = 6  # Assume 30 fps source, sample at 5 Hz.


def extract():
    cv2.setNumThreads(1)
    recordings = defaultdict(dict)
    for path in (ROOT / "data/Multi class/train").rglob("*.jpg"):
        name, frame, label = path.stem.rsplit("_", 2)
        if label not in {"drowsy", "notdrowsy"} or int(frame) in recordings[name]:
            raise ValueError(f"Invalid label or duplicate frame: {path.name}")
        recordings[name][int(frame)] = (path, int(label == "drowsy"))
    if not recordings:
        raise ValueError("No training images found")
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(ROOT / "frontend/vendor/face_landmarker.task"),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO, num_faces=2,
        min_face_detection_confidence=0.65, min_face_presence_confidence=0.65,
        min_tracking_confidence=0.6,
    )
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    temp = CACHE.with_suffix(".partial")
    with temp.open("w") as out:
        for n, (name, frames) in enumerate(sorted(recordings.items()), 1):
            count = 0
            with vision.FaceLandmarker.create_from_options(options) as detector:
                for i in sorted(frames):
                    if i % STEP:
                        continue
                    path, label = frames[i]
                    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                    h, w = rgb.shape[:2]
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    time = i // STEP * 200
                    faces = detector.detect_for_video(image, time).face_landmarks
                    points = None
                    if len(faces) == 1:
                        points = {k: dict(x=faces[0][k].x, y=faces[0][k].y) for k in POINTS}
                        count += 1
                    print(json.dumps([name, time, label, w, h, points]), file=out)
            print(f"[{n:2}/{len(recordings)}]  {name:40}  {count} single-face samples", flush=True)
    temp.replace(CACHE)
    print("Landmarks ready. Raw images stayed on this Mac.")


if __name__ == "__main__":
    extract()
