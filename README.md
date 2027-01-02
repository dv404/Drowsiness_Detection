<div align="center">

<img src="frontend/dds.svg" width="56" alt="">

# Drowsiness Detection System (DDS)

**Webcam drowsiness detection with two lightweight classifiers running in your browser.**

[![DDS browser checks](https://github.com/dv404/Drowsiness_Detection/actions/workflows/dds.yml/badge.svg?branch=main)](https://github.com/dv404/Drowsiness_Detection/actions/workflows/dds.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-317447)](backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](backend/server.py)
[![MediaPipe Face Landmarker](https://img.shields.io/badge/MediaPipe-Face%20Landmarker-2455df)](frontend/worker.js)

[Quick start](#quick-start) · [Model results](#model-results) · [Architecture](#architecture) · [Privacy](#privacy) · [Training](backend/ml/README.md)

</div>

DDS learns your open-eye baseline and uses **Extra Trees** to track up to 36 seconds of eyelid, mouth and head movement. A **625-parameter GRU** watches the last three seconds for rapid eyelid droop. It can flag a pattern of drooping eyelids before your eyes fully close. A separate timer watches for prolonged closure. **Video stays on your device.** After setup, both detectors work offline on a laptop CPU.

![DDS demo at eight seconds showing a model warning with zero prolonged closures, live charts, and a timestamped event log](assets/dds-demo.jpg)

*The built-in demo uses simulated measurements. Try it without a webcam, training data, or API key.*

## Quick start

Use Python 3.12 and a recent browser. Run these commands in a terminal on macOS or Linux.

```sh
git clone https://github.com/dv404/Drowsiness_Detection.git
cd Drowsiness_Detection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m backend.prepare
python -m backend.server
```

Open **[http://127.0.0.1:4173](http://127.0.0.1:4173)** in Chrome. The first setup downloads the face model and browser runtime and verifies all six SHA-256 checksums. On subsequent runs, activate the environment and use `python -m backend.server`.

### Try the 20-second demo

Select **Try demo** or [open the silent demo](http://127.0.0.1:4173/#demo) with the server running. A blink passes quietly. Partially lowered eyelids trigger **Possible drowsiness** around eight seconds, while the long-closure count is still zero. A full closure reaches the separate timer at 10.2 seconds. A mouth opening and a brief loss of tracking follow.

The final report shows **one model warning, one long closure, one mouth event and 95% tracking coverage**. Select **Export JSON** to inspect the timestamps, or open **Sessions** to revisit the report.

### Use your webcam

1. Select **Start camera**, allow camera access, and center one face in the frame.
2. Look ahead with your eyes naturally open during calibration. Use **Recalibrate** when the person, glasses, or camera position changes.
3. Allow about three seconds for calibration and three more for the first model score. Watch the live charts. Select **Sound on** to mute the alarm while keeping visual warnings and event logging active.
4. Select **End session** to stop the camera and review the report. Hiding the tab also stops capture.

**Tracking delayed** means fresh tracking results are not arriving in time. Close other resource-intensive apps and retry. DDS discards late measurements rather than treating an old frame as a current observation. **Tracking lost** can indicate a missing or unusable face.

> [!IMPORTANT]
> DDS is a stationary research prototype. It measures visible behavior and cannot establish whether someone is alert or safe to drive. Glare, occlusion, poor lighting, and low frame rates can cause missed events or false warnings.

## Architecture

The [frontend](frontend/) runs MediaPipe for landmarks and the GRU and Extra Trees models for motion. The [backend](backend/) serves the app, handles optional summaries and contains the offline training pipeline. Python handles asset setup, FastAPI, Groq requests, training, evaluation and model export. JavaScript runs camera capture, inference, rendering and local storage inside the browser. DDS runs without npm or a Node.js server.

```mermaid
flowchart TD
    subgraph Browser["Browser · on device"]
        A[Webcam] --> B["MediaPipe Face Landmarker<br/>Web Worker · CPU"]
        B --> C{"One usable face?"}
        C -->|Yes| D["Eye, mouth and pose measurements"]
        C -->|No| E["Log tracking loss<br/>Clear model window and timers"]
        D --> F["Personal calibration<br/>and event timing"]
        G[Simulated readings] --> F
        F --> M["16 observations at 5 Hz"]
        M --> R["GRU · rapid droop"]
        M --> T["Extra Trees · up to 36 seconds"]
        R --> N["Combined score and warning policy"]
        T --> N
        F --> O["Independent closure timer"]
        N --> H[Live charts and audio alerts]
        O --> H
        H --> I[Session report]
        E --> I
        I --> J[Local history and JSON export]
    end
    I -.->|User confirms| K["Python · FastAPI"]
    K -.->|Seven summary fields| L[Groq]
    L -.->|Optional text summary| K
```

- **One frame at a time.** The [browser app](frontend/app.mjs) waits for the [worker](frontend/worker.js) to return landmarks before sending another frame. Slow inference cannot build a queue of stale frames.
- **A reference for each eye.** The [monitor](frontend/monitor.mjs) collects at least 12 valid samples over three seconds or more. It uses the 75th percentile for each eye as its open-eye reference.
- **Both classifiers run every 200 ms.** The [browser feature code](frontend/features.mjs) resamples observations. The [tree classifier](frontend/context.mjs) scores 23 motion statistics. A strong [GRU response](frontend/gru.mjs) can raise the score during rapid bilateral eye narrowing. The two sets of weights total about 164 KiB.
- **No extra warmup.** Both models start with 16 samples covering three seconds. The longer history grows as measurements arrive. Losing the face or recalibrating clears both windows.
- **Elapsed time drives the closure alarm.** Reopening either eye to its threshold breaks the closure. Invalid measurements and gaps longer than 400 ms reset both timers, so separate blinks cannot accumulate into a warning.

### Reading the dashboard

| Signal | What DDS measures | What happens |
| --- | --- | --- |
| Model score | A 0–100 model score for similarity to labeled drowsy examples. It is uncalibrated. | The [warning policy](frontend/warning.mjs) requires at least 55 for 0.6 seconds and at least three samples with narrowed eyes or a downward pose shift in the current window. Speaking can raise the score. |
| Eye openness | Average of both eyes relative to their individual baselines | If **both** fall below 48% for 1.2 continuous seconds, DDS logs one closure. Overlapping model and closure warnings share a tone. |
| Mouth opening | Lip separation divided by mouth width | A ratio above 0.52 for 1.8 seconds adds an event. Speaking can also trigger it. |
| Eyes closed | Percentage of tracked time below the bilateral closure threshold over the last minute | A value appears after three seconds of valid observations and at least 80% coverage of the elapsed window. |
| Tracking coverage | Share of the session with usable measurements | The report makes gaps visible, so a quiet timeline can be interpreted alongside camera quality. |

These thresholds are experimental. The rolling percentage uses eyelid geometry. Its equivalence to PERCLOS, a research measure of eyelid closure, has yet to be established.

## Model results

We sampled **66,521 local frames** from 27 recordings at an assumed 30 source frames per second, retaining every sixth frame. After calibration and tracking checks, we scored **9,185 overlapping windows**. Each fold held out all recordings of one of the four participants. Every person had an open-eye calibration for each eyewear condition. Calibration frames were excluded from scoring and fitting.

| Decision on a usable window | Balanced accuracy | Drowsy recall | False positive rate |
| --- | ---: | ---: | ---: |
| Logistic regression at 0.50 | 68.8% | 64.1% | 26.5% |
| GRU at 0.50 | 69.6% | 61.6% | 22.3% |
| Extra Trees at 0.50 | 76.8% | 70.3% | 16.6% |
| **Combined model at 0.50** | **77.7%** | **75.3%** | **19.9%** |
| Previous GRU warning | 67.6% | 42.9% | 7.8% |
| **Current ML warning with timing and motion checks** | **77.1%** | **63.0%** | **8.9%** |

Each participant gets equal weight. The last two rows measure whether the ML warning was active on each scored window. These exclude the independent closure timer. We changed the classifier and lowered the warning threshold from 75 to 55. The new policy catches more drowsy windows and flags an additional 1.1 percentage points of alert windows. A continuous warning spans many windows, so these rates cannot tell you how often the alarm sounds per hour.

**Limits** · The warning misses many labeled windows. Its recall ranged from 36.0% to 90.2% across four people. We selected the model, history length and warning threshold after reviewing these folds, so these are development results. The dataset is small, daytime only, and contains repeated, overlapping observations. Independent webcam validation is still needed. [Per-person metrics](backend/ml/evaluation.json) · [Retrain locally](backend/ml/README.md)

## Privacy

The browser requests video only. DDS processes frames in memory and keeps up to **20 reports**, each with the latest **200 events**, in local browser storage. Use **Sessions → Clear history** to remove them. Exported JSON files remain wherever you saved them.

## Optional AI summaries with Groq

A session report can include a short explanation of visible events and a separate note about tracking coverage. All detection, alerts and basic reports work offline after setup.

1. Create a [Groq API key](https://console.groq.com/keys).
2. From the project root, run `cp -n backend/.env.example backend/.env` if you do not already have a local file.
3. Open `backend/.env`, paste your key after `GROQ_API_KEY=` and save. Git ignores this file. Never put the key in the frontend or in the example file.
4. Run `python -m backend.server` if DDS is stopped. Open a calibrated report, select **AI summary**, and confirm the request. Try the [silent demo](http://127.0.0.1:4173/#demo) for a simulated session.

The [server](backend/server.py) reads the file on each request. Environment variables take precedence. The [Groq client](backend/summary.py) uses [GPT-OSS 20B](https://console.groq.com/docs/models) with [strict structured output](https://console.groq.com/docs/structured-outputs) by default. Set `GROQ_MODEL` to override the model. GPT-OSS 20B and 120B use the strict schema. Other models need JSON object support.

Only these seven fields are sent after confirmation. Here is an example from the demo.

```json
{
  "seconds": 20,
  "coverage": 95,
  "closures": 1,
  "mouthOpenings": 1,
  "mlAlerts": 1,
  "peakScore": 99,
  "demo": true
}
```

Video, landmarks, exact timestamps, event logs and session history stay on the device. If a score or warning count is unavailable, its field is null. The generated text appears only in the open report. Check it against the measured counts. API errors leave local monitoring and the original report available.

## Testing

Run `python -m unittest discover -s tests` to check FastAPI, mocked Groq responses, input validation, calibration and replay. Run `node --test tests/*.test.mjs` with Node.js 22 for the browser modules. These tests cover Keras parity, tree inference, motion history, blinks, prolonged closures and tracking gaps. [GitHub Actions](.github/workflows/dds.yml) runs both suites and checks asset setup and server startup.

| Want to change… | Start here |
| --- | --- |
| Dashboard and session history | [Layout](frontend/index.html) · [Styles](frontend/style.css) · [App](frontend/app.mjs) |
| Face tracking and event thresholds | [Worker](frontend/worker.js) · [Monitor](frontend/monitor.mjs) · [Tests](tests/monitor.test.mjs) |
| Local model setup and API | [Asset preparation](backend/prepare.py) · [Server](backend/server.py) |
| Browser model training | [Pipeline](backend/ml/README.md) · [Fit and export](backend/ml/train.py) · [Keras parity tests](tests/gru.test.mjs) |

## Credits

DDS uses [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js). The [demo mesh](frontend/mesh.mjs) adapts the [canonical MediaPipe face model](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj) with rounded coordinates and indexed triangles. See the [MediaPipe Apache 2.0 license](frontend/LICENSE.mediapipe).
