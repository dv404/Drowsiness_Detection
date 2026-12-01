"""Facial landmark geometry, EAR/MAR calculation, head pose, and temporal deltas."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import dlib
import numpy as np
from imutils import face_utils
from scipy.spatial import distance as dist

from .config import HAAR_CASCADE_PATH, LANDMARK_PREDICTOR_PATH


def compute_ear(eye: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 (x, y) eye landmarks."""
    vertical_a = dist.euclidean(eye[1], eye[5])
    vertical_b = dist.euclidean(eye[2], eye[4])
    horizontal = dist.euclidean(eye[0], eye[3])
    if horizontal <= 1e-6:
        return 0.0
    return float((vertical_a + vertical_b) / (2.0 * horizontal))


def compute_final_ear(shape: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute average EAR across both eyes along with eye landmark arrays."""
    l_start, l_end = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
    r_start, r_end = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

    left_eye = shape[l_start:l_end]
    right_eye = shape[r_start:r_end]

    left_ear = compute_ear(left_eye)
    right_ear = compute_ear(right_eye)
    ear = (left_ear + right_ear) / 2.0
    return float(ear), left_eye, right_eye


def compute_mar(mouth: np.ndarray) -> float:
    """Compute scale-invariant Mouth Aspect Ratio (MAR) from 20 mouth landmarks (48:68)."""
    if len(mouth) < 20:
        raise ValueError(f"Expected 20 mouth landmarks, got {len(mouth)}")
    vertical_a = dist.euclidean(mouth[13], mouth[19])
    vertical_b = dist.euclidean(mouth[14], mouth[18])
    vertical_c = dist.euclidean(mouth[15], mouth[17])
    horizontal = dist.euclidean(mouth[12], mouth[16])
    if horizontal <= 1e-6:
        return 0.0
    return float((vertical_a + vertical_b + vertical_c) / (2.0 * horizontal))


def compute_lip_distance(shape: np.ndarray) -> float:
    """Compute raw vertical pixel distance between upper and lower lip centers."""
    top_lip = np.concatenate((shape[50:53], shape[61:64]))
    low_lip = np.concatenate((shape[56:59], shape[65:68]))
    top_mean = np.mean(top_lip, axis=0)
    low_mean = np.mean(low_lip, axis=0)
    return float(abs(top_mean[1] - low_mean[1]))


def compute_head_pitch(shape: np.ndarray, frame_shape: Tuple[int, ...]) -> float:
    """Estimate head pitch angle in degrees using 6 facial landmarks and solvePnP."""
    image_points = np.array(
        [
            shape[30],  # Nose tip
            shape[8],   # Chin
            shape[36],  # Left eye left corner
            shape[45],  # Right eye right corner
            shape[48],  # Left mouth corner
            shape[54],  # Right mouth corner
        ],
        dtype="double",
    )

    model_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ],
        dtype="double",
    )

    height, width = frame_shape[0], frame_shape[1]
    focal_length = float(width)
    center = (width / 2.0, height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype="double",
    )
    dist_coeffs = np.zeros((4, 1), dtype="double")

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0

    rmat, _ = cv2.Rodrigues(rotation_vector)
    proj_matrix = np.hstack((rmat, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
    return float(euler_angles[0][0])


def add_temporal_deltas(sequences: np.ndarray) -> np.ndarray:
    """Expand `[ear, mar]` sequences into `[ear, mar, d_ear, d_mar]` features.

    Supports both a single sequence of shape `(T, 2)` and a batch `(N, T, 2)`.
    If sequences already have 4 features, returns a float32 copy unchanged.
    """
    arr = np.asarray(sequences, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == 4:
            return arr.copy()
        if arr.shape[1] != 2:
            raise ValueError(f"Expected 2 or 4 features, got {arr.shape[1]}")
        deltas = np.zeros_like(arr)
        deltas[1:] = arr[1:] - arr[:-1]
        return np.concatenate([arr, deltas], axis=1)

    if arr.ndim == 3:
        if arr.shape[2] == 4:
            return arr.copy()
        if arr.shape[2] != 2:
            raise ValueError(f"Expected 2 or 4 features, got {arr.shape[2]}")
        deltas = np.zeros_like(arr)
        deltas[:, 1:, :] = arr[:, 1:, :] - arr[:, :-1, :]
        return np.concatenate([arr, deltas], axis=2)

    raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")


class LandmarkFeatureExtractor:
    """Detect faces and extract 68-landmark EAR, MAR, and optional head pitch."""

    def __init__(
        self,
        predictor_path: Path | str = LANDMARK_PREDICTOR_PATH,
        detector_backend: str = "hog",
        cascade_path: Path | str = HAAR_CASCADE_PATH,
    ) -> None:
        predictor_path = Path(predictor_path)
        if not predictor_path.exists():
            raise FileNotFoundError(
                f"Landmark predictor not found at {predictor_path}. "
                "Place 'shape_predictor_68_face_landmarks.dat' in models/."
            )

        self.predictor = dlib.shape_predictor(str(predictor_path))
        self.detector_backend = detector_backend.lower()

        if self.detector_backend == "haar":
            cascade_path = Path(cascade_path)
            if not cascade_path.exists():
                raise FileNotFoundError(f"Haar cascade not found at {cascade_path}")
            self.haar_detector = cv2.CascadeClassifier(str(cascade_path))
            self.hog_detector = None
        elif self.detector_backend == "hog":
            self.hog_detector = dlib.get_frontal_face_detector()
            self.haar_detector = None
        else:
            raise ValueError("detector_backend must be 'hog' or 'haar'")

    def detect_faces(self, gray: np.ndarray) -> list[dlib.rectangle]:
        """Return detected face bounding boxes as `dlib.rectangle` instances."""
        if self.detector_backend == "haar":
            boxes = self.haar_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            return [
                dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
                for (x, y, w, h) in boxes
            ]
        return list(self.hog_detector(gray, 0))

    def extract_from_frame(
        self, frame: np.ndarray, include_pitch: bool = True
    ) -> list[dict]:
        """Extract landmarks, EAR, MAR, and optional head pitch for all faces in a frame."""
        gray = (
            frame
            if frame.ndim == 2
            else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        )
        rects = self.detect_faces(gray)
        results = []
        for rect in rects:
            shape = face_utils.shape_to_np(self.predictor(gray, rect))
            ear, left_eye, right_eye = compute_final_ear(shape)
            mouth = shape[48:68]
            mar = compute_mar(mouth)
            pitch = compute_head_pitch(shape, frame.shape) if include_pitch else 0.0
            results.append(
                {
                    "rect": rect,
                    "shape": shape,
                    "ear": ear,
                    "mar": mar,
                    "pitch": pitch,
                    "left_eye": left_eye,
                    "right_eye": right_eye,
                    "mouth": mouth,
                }
            )
        return results

    def extract_ear_mar_from_image(self, image_path: Path | str) -> list[float] | None:
        """Load an image from disk and return `[ear, mar]` for the primary face."""
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        faces = self.extract_from_frame(gray, include_pitch=False)
        if not faces:
            return None
        ear = faces[0]["ear"]
        mar = faces[0]["mar"]
        if ear <= 0.0 or ear > 1.0 or mar < 0.0:
            return None
        return [ear, mar]
