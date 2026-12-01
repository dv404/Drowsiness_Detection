"""Centralized paths and detection thresholds for Drowsiness Detection System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "Multi class" / "train"
MODELS_DIR = PROJECT_ROOT / "models"

HAAR_CASCADE_PATH = MODELS_DIR / "haarcascade_frontalface_default.xml"
LANDMARK_PREDICTOR_PATH = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"
GRU_MODEL_PATH = MODELS_DIR / "drowsiness_gru_model.keras"
SCALER_STATS_PATH = MODELS_DIR / "gru_scaler_stats.npz"

SEQ_LENGTH = 30
EAR_THRESH = 0.25
EAR_CONSEC_FRAMES = 30
MAR_THRESH = 0.60
HEAD_PITCH_THRESH = 15.0

# Calibrated sustained thresholds for 30-frame hybrid sequence rule validation
RULE_EAR_THRESH = 0.21
RULE_MAR_THRESH = 0.75
MIN_RULE_FRAMES = 12
MIN_YAWN_FRAMES = 8
