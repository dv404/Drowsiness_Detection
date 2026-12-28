"""GRU sequence classifier, physiological rule validator, and hybrid 3-level inference."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.models import Sequential, load_model

from .config import (
    GRU_MODEL_PATH,
    MIN_RULE_FRAMES,
    MIN_YAWN_FRAMES,
    RULE_EAR_THRESH,
    RULE_MAR_THRESH,
    SCALER_STATS_PATH,
    SEQ_LENGTH,
)
from .dataset import apply_standard_scaler
from .features import add_temporal_deltas

LEVEL_LABELS = {
    0: ("ALERT", "Low", "No action needed."),
    1: ("WARNING", "Medium", "Stay alert. Consider taking a break."),
    2: ("DROWSY", "High", "Take an immediate break! High fatigue risk detected."),
}


def build_gru_model(seq_length: int = SEQ_LENGTH, num_features: int = 4) -> Sequential:
    """Build a 2-layer stacked GRU binary classifier for `[ear, mar, d_ear, d_mar]`."""
    model = Sequential(
        [
            Input(shape=(seq_length, num_features)),
            GRU(64, return_sequences=True),
            Dropout(0.3),
            GRU(32),
            Dropout(0.3),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def rule_check_sequence(
    raw_sequence: np.ndarray,
    ear_thresh: float = RULE_EAR_THRESH,
    min_frames: int = MIN_RULE_FRAMES,
    mar_thresh: float = RULE_MAR_THRESH,
    min_yawn_frames: int = MIN_YAWN_FRAMES,
) -> int:
    """Validate physiological drowsiness indicators on **raw** (unnormalized) features.

    Returns 1 if either prolonged low EAR (eye closure) or sustained high MAR
    (yawning) is observed consecutively for at least `min_frames`/`min_yawn_frames` frames.
    """
    seq = np.asarray(raw_sequence, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] < 2:
        raise ValueError(f"Expected 2D sequence with >=2 features, got {seq.shape}")

    if min_frames < 1 or min_yawn_frames < 1:
        raise ValueError("Minimum run lengths must be positive")
    eye_run = mouth_run = 0
    for ear, mar in seq[:, :2]:
        eye_run = eye_run + 1 if 0 < ear < ear_thresh else 0
        mouth_run = mouth_run + 1 if np.isfinite(mar) and mar > mar_thresh else 0
        if eye_run >= min_frames or mouth_run >= min_yawn_frames:
            return 1
    return 0


def hybrid_predict_3level(
    model: tf.keras.Model,
    raw_sequence: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    ear_thresh: float = RULE_EAR_THRESH,
    min_frames: int = MIN_RULE_FRAMES,
    mar_thresh: float = RULE_MAR_THRESH,
    min_yawn_frames: int = MIN_YAWN_FRAMES,
) -> Tuple[int, float, int]:
    """Run hybrid GRU + physiological rule prediction on a raw sequence.

    Accepts a raw sequence of shape `(T, 2)` (`[ear, mar]`) or `(T, 4)`, computes
    temporal deltas, standardizes with `(mean, std)` for the GRU, and runs the
    rule check on the **raw** features so thresholds remain physically meaningful.

    Returns `(level, prob, rule_triggered)` where `level` is 0 (Alert), 1 (Warning),
    or 2 (Drowsy).
    """
    seq_4f = add_temporal_deltas(raw_sequence)
    seq_norm = apply_standard_scaler(seq_4f, mean, std)
    batch = np.expand_dims(seq_norm, axis=0)

    prob = float(model.predict(batch, verbose=0)[0][0])
    rule = rule_check_sequence(
        seq_4f,
        ear_thresh=ear_thresh,
        min_frames=min_frames,
        mar_thresh=mar_thresh,
        min_yawn_frames=min_yawn_frames,
    )

    if prob < 0.4:
        level = 0
    elif prob <= 0.6:
        level = 1
    else:
        level = 2

    if rule == 1 and level < 2:
        level += 1

    return level, prob, rule


def save_artifacts(
    model: tf.keras.Model,
    mean: np.ndarray,
    std: np.ndarray,
    model_path: Path | str = GRU_MODEL_PATH,
    scaler_path: Path | str = SCALER_STATS_PATH,
) -> None:
    """Persist trained Keras model and feature normalization statistics."""
    model_path = Path(model_path)
    scaler_path = Path(scaler_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    model.save(str(model_path))
    np.savez(str(scaler_path), mean=mean, std=std)


def load_artifacts(
    model_path: Path | str = GRU_MODEL_PATH,
    scaler_path: Path | str = SCALER_STATS_PATH,
) -> Tuple[tf.keras.Model, np.ndarray, np.ndarray]:
    """Load saved Keras GRU model and feature scaler statistics."""
    model_path = Path(model_path)
    scaler_path = Path(scaler_path)
    if not model_path.exists():
        raise FileNotFoundError(f"GRU model not found at {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler stats not found at {scaler_path}")

    model = load_model(str(model_path), compile=False)
    stats = np.load(str(scaler_path))
    return model, stats["mean"], stats["std"]
