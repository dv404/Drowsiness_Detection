# Drowsiness Detection System (DDS)

DDS is a stationary research prototype. The browser app measures eyelid and mouth movement locally and sounds a warning for prolonged eye closure. The original Python model remains available for research. Neither system can determine whether it is safe to drive.

## Start DDS

From the repository root with Node.js 20 or newer, run

```sh
npm ci --ignore-scripts
npm run setup
npm start
```

Open [DDS](http://127.0.0.1:4173). Choose **Try demo** for 20 seconds of simulated readings, including a long closure, mouth opening and tracking gap. No camera or API key is needed for the demo. On subsequent runs, use `npm start`.

Setup copies the pinned MediaPipe runtime and verifies the downloaded 3.6 MiB model against its SHA-256 digest. Generated files stay out of Git. Monitoring works offline after setup. The local server binds to loopback. To host the camera app separately, serve the prepared `web/` directory over HTTPS. Static hosting omits the optional summary API.

### Camera and measurements

1. In a recent Chrome browser, choose **Start camera**. Center one face and look ahead with eyes open naturally for three seconds. Each eye gets a reference from the 75th percentile of calibration samples. Recalibrate if the person, camera or glasses change.
2. Both eyes below 48% of their reference for 1.2 continuous seconds trigger one warning per closure. Invalid measurements or gaps longer than 400 ms interrupt the timer. A mouth opening ratio above 0.52 for 1.8 seconds is logged separately. Talking can trigger it.
3. **Eyes closed** shows the share of tracked time below the threshold over the past minute, requiring three seconds of data and 80% coverage. This is an experimental proxy. It has no established clinical PERCLOS equivalence.
4. **End session** stops capture and opens a report. Hiding the tab also stops capture. **Sessions** keeps up to 20 reports in browser storage, each with the last 200 events. Export JSON or clear history from there.

The browser uses [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js) in a worker with one frame in flight. No images or audio are recorded or uploaded. Poor lighting, occlusion and low frame rates can prevent detection. The thresholds are experimental. The Python GRU expects different landmarks and is kept separate from the browser model.

### Optional AI summary

Start the local server with `GROQ_API_KEY` in its environment to enable **AI summary** for calibrated sessions. You can override the default `llama-3.1-8b-instant` via `GROQ_MODEL`. With confirmation, the server sends only duration, coverage, two event counts and the demo flag to Groq. Check generated text against recorded counts. Local reports and warnings work independently of the API. Keep credentials out of Git and client code.

### Checks

- `npm test` runs camera-free timing and signal tests. GitHub Actions checks setup and server startup.
- `python scripts/calibration_check.py` compares generic and personalized Extra Trees models with held-out people on the private `data/processed/nthuddd_features.npz` cache. It assumes a reference recording per person and eyewear condition. A second evaluation excludes entire reference sessions. It prints JSON without saving a model. Results from this experiment do not describe the browser app.
- The demo mesh uses rounded coordinates and indexed triangles from the [MediaPipe canonical face model](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj). See the [Apache 2.0 license](web/LICENSE.mediapipe).

## Python research pipeline

A real-time, hybrid driver fatigue and drowsiness detection system combining **68-point facial landmark geometry** (Eye Aspect Ratio, Mouth Aspect Ratio, and 3D head pitch), **temporal sequence modeling (stacked GRU)**, **physiological rule validation**, **3-level risk classification** (`ALERT`, `WARNING`, `DROWSY`), and an optional standalone **LLM explanation helper** via Groq. The webcam CLI does not currently invoke that helper.

---

## What This Project Does

Single-frame drowsiness detectors often misfire on normal blinks or brief mouth movements while talking. This project addresses that by combining **frame-level facial geometry** with **30-frame temporal sequence modeling** and **physiological safeguards**:

1. **Detects the driver's face and 68 facial landmarks** per frame (Haar Cascade or dlib HOG + `shape_predictor_68_face_landmarks.dat`).
2. **Extracts physiological signals** at every frame:
   - **EAR (Eye Aspect Ratio)**: measures vertical eye opening relative to eye width across both eyes.
   - **MAR (Mouth Aspect Ratio)**: scale-invariant ratio measuring mouth opening for yawning detection.
   - **Head Pitch**: estimates head nodding angle via `cv2.solvePnP` (used in real-time rules mode).
3. **Captures temporal dynamics** across a rolling 30-frame window (`~1 second` at 30 FPS) by computing frame-to-frame deltas (`[ear, mar, d_ear, d_mar]`).
4. **Classifies driver state into 3 risk levels**:
   - **GRU Sequence Model** predicts continuous drowsiness probability `p ∈ [0, 1]` from standardized 30-frame sequences.
   - **Physiological Rule Validator** checks the **raw** (unnormalized) sequence for sustained eye closure (`EAR < 0.21` for `>= 12` frames) or sustained yawning (`MAR > 0.75` for `>= 8` frames).
   - **Hybrid Fusion** maps probability + physiological confirmation to:
     - `0 = ALERT` (`p < 0.40`, no sustained rule triggered)
     - `1 = WARNING` (`0.40 <= p <= 0.60`, or `ALERT` escalated by sustained rule trigger)
     - `2 = DROWSY` (`p > 0.60`, or `WARNING` escalated by sustained rule trigger)
5. **Triggers alerts and offers a standalone explanation helper**:
   - Non-blocking cross-platform audio alarm with cooldown (`src/drowsiness/alarm.py`).
   - Separate optional Groq LLM (`llama-3.1-8b-instant`) fatigue summary helper using `GROQ_API_KEY`, with automatic deterministic offline fallback (`src/drowsiness/explainer.py`). It is not called by the webcam CLI.

---

## How It Works (Pipeline Overview)

```text
Webcam / Video Frames
        │
        ▼
Face Detection (Haar / dlib HOG) + 68 Facial Landmarks
        │
        ▼
Raw Feature Extraction: EAR, Scale-Invariant MAR, Head Pitch
        │
        ├──► 30-Frame Rolling Buffer ──► + Temporal Deltas [ear, mar, d_ear, d_mar]
        │                                       │
        │                                       ▼
        │                         Train-Fitted StandardScaler ──► Stacked GRU (64 → 32)
        │                                                               │
        └──► Raw Physiological Rule Check (EAR < 0.21 @ 12f | MAR > 0.75 @ 8f)
                                                                        │
                                                                        ▼
                                              Hybrid 3-Level Decision (ALERT / WARNING / DROWSY)
                                                                        │
                                                                        ▼
                                                               Audio & HUD Alert
```

---

## Project Structure

```text
Drowsiness_Detection/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── drowsiness_yawn.py                  # Backward-compatible CLI entrypoint
├── src/
│   └── drowsiness/
│       ├── __init__.py
│       ├── config.py                   # Centralized paths and thresholds
│       ├── features.py                 # EAR, MAR, head pitch, temporal deltas, landmark extractor
│       ├── dataset.py                  # Numerically sorted, gap-aware NTHU-DDD loader & scaler
│       ├── model.py                    # Stacked GRU builder, raw rule check, 3-level hybrid logic
│       ├── explainer.py                # Groq LLM explanation (env-based key) + offline fallback
│       ├── alarm.py                    # Cross-platform non-blocking audio alarm controller
│       └── realtime.py                 # Real-time webcam detection runner
├── scripts/
│   ├── detect_realtime.py              # CLI runner for webcam detection
│   └── train_gru.py                    # Reproducible GRU training, CV/evaluation, and saving
├── notebooks/
│   ├── mark_x.ipynb                    # GRU + hybrid 3-level + LLM experiment notebook
│   └── face_eye_mouth.ipynb            # CNN + head-pose prototyping notebook
├── models/
│   └── haarcascade_frontalface_default.xml  # (Place .dat / trained .keras files here; ignored by git)
├── assets/
│   └── figures/                        # Saved evaluation charts
└── tests/                              # Unit and integration tests
```

---

## Historical Python experiment results

These figures predate the consecutive-frame rule fix and separate early-stopping partition. In the historical session split, the same people appeared on both sides and early stopping used the evaluation partition. The original comparison below is included for context. The current CLI defaults to subject grouping with separate train, validation and test groups. The four-person cache is too small for deployment claims.

All metrics below were measured on the **NTHU-DDD** dataset (`data/Multi class/train/`) after fixing temporal frame sorting (numerical order instead of lexicographical), removing frame-gap jumps (`max_gap=1`), eliminating train/test session leakage (`GroupShuffleSplit` / `StratifiedGroupKFold`), and fitting standardization strictly on training splits.

Out of **2,176** contiguous 30-frame sequences, **1,960** valid sequences were extracted (`216` skipped due to missed face detections).

### 1. Holdout Session-Grouped Split (`n_train = 1,456`, `n_test = 504`)

- **Accuracy:** `71.23%` (`0.7123`)
- **ROC-AUC:** `0.8023`

| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **Alert (`0`)** | 0.72 | 0.59 | 0.65 | 227 |
| **Drowsy (`1`)** | 0.71 | 0.82 | 0.76 | 277 |
| **Macro Avg** | 0.71 | 0.70 | 0.70 | 504 |
| **Weighted Avg** | 0.71 | 0.71 | 0.71 | 504 |

**Confusion Matrix (`n_test = 504`):**

| Actual \ Predicted | Alert (`0`) | Drowsy (`1`) |
| --- | :---: | :---: |
| **Alert (`0`)** | 133 | 94 |
| **Drowsy (`1`)** | 51 | 226 |

**Hybrid 3-Level Test Distribution (`0 = ALERT`, `1 = WARNING`, `2 = DROWSY`):**
- Distribution: `ALERT = 104`, `WARNING = 121`, `DROWSY = 279`
- Treating `WARNING + DROWSY` (`level >= 1`) as flagged fatigue achieves **0.88 recall** on drowsy sequences (`0.68` Alert precision, `62.50%` binary accuracy due to the intentional safety warning band).

### 2. Cross-Validation & Baseline Comparison

| Protocol | Accuracy | ROC-AUC | Notes |
| --- | --- | --- | --- |
| **4-Fold Session-Grouped CV (GRU)** | `68.10%` (±7.16%) | `0.7317` | Zero session overlap between train and test |
| **4-Fold Leave-One-Subject-Out CV (GRU)** | `71.59%` (±6.62%) | `0.7715` | Evaluates generalization to completely unseen drivers |
| **4-Fold LOSO Baseline (GBDT on 19 EAR/MAR stats)** | `63.63%` (±7.56%) | `0.6944` | Historical baseline on four subjects |

> **Why earlier notebook experiments showed ~78%:** Prior to cleanup, `mark_x.ipynb` split overlapping/adjacent windows randomly across `train` and `test`, sorted frames alphabetically (`0, 1, 10, 1000...`), and normalized across the full dataset before splitting. The session-grouped score only estimates performance on other recordings from familiar subjects.

---

## Setup & Installation

### 1. Clone and Create Environment

```bash
git clone https://github.com/dv404/Drowsiness_Detection.git
cd Drowsiness_Detection
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download Required External Assets (Excluded from Git)

Large binaries and datasets are excluded via `.gitignore`. The repository includes the Haar cascade, but the webcam runner requires the external 68-landmark predictor in all modes, including rules mode:
1. **Dlib 68-Landmark Predictor (~95 MB):** Download `shape_predictor_68_face_landmarks.dat` and place it at:
   `models/shape_predictor_68_face_landmarks.dat`
2. **Training Dataset (only required for retraining):** Place the NTHU-DDD `Multi class/train/{drowsy,notdrowsy}` folders under:
   `data/Multi class/train/`
3. **Hybrid inference (auto or hybrid mode):** Train the GRU with the command below, or place both compatible artifacts at `models/drowsiness_gru_model.keras` and `models/gru_scaler_stats.npz`. Rules mode does not need these artifacts or training data.

### 3. Optional: Groq API Key for the Explanation Helper

For callers of `src/drowsiness/explainer.py` that explicitly use `explain_with_llm()`, set the key in the process environment:

```bash
export GROQ_API_KEY="your_groq_api_key"
```

If `GROQ_API_KEY` is not set or the request fails, the helper automatically falls back to deterministic offline explanations. Neither webcam entry point invokes this helper; no key is needed for webcam detection. Do not commit your key.

---

## Usage

### Real-Time Webcam Detection

```bash
# Auto mode: uses trained GRU + rules only when both the model and scaler exist;
# otherwise falls back to physiological rules (EAR + MAR + Head Pitch).
python drowsiness_yawn.py --webcam 0

# Or via scripts/detect_realtime.py with explicit options
python scripts/detect_realtime.py --webcam 0 --detector haar --mode auto

# Force rules-only mode (no trained GRU or scaler required)
python scripts/detect_realtime.py --mode rules

# Disable audio alarm
python scripts/detect_realtime.py --no-alarm
```

Explicit `--mode hybrid` requires both saved artifacts and will report an error if either is missing. Press `q` in the display window to quit.

### Train & Evaluate the GRU Model

```bash
python scripts/train_gru.py --split-by subject --epochs 30
```

Use a fresh --cache path after changing the source data, detector or window settings. Training overwrites the model and scaler. This command caches extracted landmark features to `data/processed/nthuddd_features.npz` and saves `models/drowsiness_gru_model.keras` and `models/gru_scaler_stats.npz`.

### Run Automated Tests

```bash
python -m unittest discover -s tests -v
```
