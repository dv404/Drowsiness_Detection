<div align="center">

<img src="web/dds.svg" width="56" alt="">

# Drowsiness Detection System (DDS)

**See the difference between a blink and a prolonged eye closure, right in your browser.**

[![DDS browser checks](https://github.com/dv404/Drowsiness_Detection/actions/workflows/dds.yml/badge.svg?branch=main)](https://github.com/dv404/Drowsiness_Detection/actions/workflows/dds.yml)
[![Node.js 20+](https://img.shields.io/badge/Node.js-20%2B-317447)](package.json)
[![MediaPipe Face Landmarker](https://img.shields.io/badge/MediaPipe-Face%20Landmarker-2455df)](web/worker.js)

[Quick start](#quick-start) · [Architecture](#architecture) · [Privacy](#privacy) · [Python research](docs/research.md)

</div>

DDS takes three seconds to calibrate to your eyes. It tracks how long both eyes stay closed, sounds one warning per prolonged closure, and logs any gaps in tracking. **Video stays on your device.** After setup, the monitor works offline on a laptop CPU.

![DDS demo at eight seconds showing an eye-closure warning, live charts, and a timestamped event log](assets/dds-demo.jpg)

*The built-in demo uses simulated measurements. Try it without a webcam, training data, or API key.*

## Quick start

Install Node.js 20 or newer. Run these commands in a terminal.

```sh
git clone https://github.com/dv404/Drowsiness_Detection.git
cd Drowsiness_Detection
npm ci --ignore-scripts
npm run setup
npm start
```

Open **[http://127.0.0.1:4173](http://127.0.0.1:4173)** in Chrome. The first setup downloads the face model and verifies its SHA-256 checksum. On subsequent runs, just use `npm start`.

### Try the 20-second demo

Select **Try demo**. A brief blink passes quietly. At **8.3 seconds**, a longer closure triggers a warning. A sustained mouth opening appears separately in the timeline. The demo then drops tracking for a moment and recovers.

The final report shows **one long closure, one mouth event, and 95% tracking coverage**. Select **Export JSON** to inspect the timestamps, or open **Sessions** to revisit the report.

### Use your webcam

1. Select **Start camera**, allow camera access, and center one face in the frame.
2. Look ahead with your eyes naturally open during calibration. Use **Recalibrate** when the person, glasses, or camera position changes.
3. Watch the live charts. Select **Sound on** to mute the alarm while keeping visual warnings and event logging active.
4. Select **End session** to stop the camera and review the report. Hiding the tab also stops capture.

> [!IMPORTANT]
> DDS is a stationary research prototype. It measures visible behavior and cannot establish whether someone is alert or safe to drive. Glare, occlusion, poor lighting, and low frame rates can cause missed events or false warnings.

## Architecture

MediaPipe estimates facial landmarks on the device. A separate timing engine turns those measurements into events. This keeps the alarm independent of the network and makes each decision traceable to a specific rule.

```mermaid
flowchart TD
    subgraph Browser["Browser · on device"]
        A[Webcam] --> B["MediaPipe Face Landmarker<br/>Web Worker · CPU"]
        B --> C{"One usable face?"}
        C -->|Yes| D["Eye and mouth measurements"]
        C -->|No| E["Log tracking loss<br/>Reset continuous timers"]
        D --> F["Personal calibration<br/>and event timing"]
        G[Simulated readings] --> F
        F --> H[Live charts and audio alerts]
        F --> I[Session report]
        E --> I
        I --> J[Local history and JSON export]
    end
    I -.->|User confirms| K["Local Node.js server"]
    K -.->|Five summary fields| L[Groq]
    L -.->|Optional text summary| K
```

- **One frame at a time.** The [browser app](web/app.mjs) waits for the [worker](web/worker.js) to return landmarks before sending another frame. Slow inference cannot build a queue of stale frames.
- **A reference for each eye.** The [monitor](web/monitor.mjs) collects at least 12 valid samples over three seconds or more. It uses the 75th percentile for each eye as its open-eye reference.
- **Elapsed time drives the alarm.** Reopening either eye to its threshold breaks the closure. Invalid measurements and gaps longer than 400 ms reset both timers, so separate blinks cannot accumulate into a warning.

### Reading the dashboard

| Signal | What DDS measures | What happens |
| --- | --- | --- |
| Eye openness | Average of both eyes relative to their individual baselines | If **both** fall below 48% for 1.2 continuous seconds, DDS issues one warning. |
| Mouth opening | Lip separation divided by mouth width | A ratio above 0.52 for 1.8 seconds adds an event. Speaking can also trigger it. |
| Eyes closed | Percentage of tracked time below the bilateral closure threshold over the last minute | A value appears after three seconds of valid observations and at least 80% coverage of the elapsed window. |
| Tracking coverage | Share of the session with usable measurements | The report makes gaps visible, so a quiet timeline can be interpreted alongside camera quality. |

These thresholds are experimental. The rolling percentage uses eyelid geometry. Its equivalence to PERCLOS, a research measure of eyelid closure, has yet to be established.

## Privacy

The browser requests video only. DDS processes frames in memory and keeps up to **20 reports**, each with the latest **200 events**, in local browser storage. Use **Sessions → Clear history** to remove them. Exported JSON files remain wherever you saved them.

<details>
<summary><strong>Optional Groq summaries</strong></summary>

The [Node.js server](scripts/serve.mjs) enables **AI summary** when `GROQ_API_KEY` is present in its environment at startup. Keep the key on the server and out of Git. Use `GROQ_MODEL` to override the default model, `llama-3.1-8b-instant`.

For a calibrated report, choose **AI summary** and confirm the request. The server forwards five fields to Groq. Here is the demo payload.

```json
{
  "seconds": 20,
  "coverage": 95,
  "closures": 1,
  "mouthOpenings": 1,
  "demo": true
}
```

Frames, facial landmarks, timestamps, and the full event log stay local. Check generated text against the recorded counts. The report and alarm continue to work if the provider is unavailable.

</details>

## Research and testing

**How much does personalization help?** The [Python research pipeline](docs/research.md) tests personal calibration on people excluded from model training and includes the original OpenCV, dlib, and TensorFlow GRU implementation. Its models use different measurements from the browser app. Browser detection accuracy has yet to be established on independent users.

Run `npm test` for camera-free checks covering short blinks, winks, prolonged closures, tracking gaps, and time-weighted reporting. [GitHub Actions](.github/workflows/dds.yml) also verifies model setup, JavaScript syntax, and server startup.

| Want to change… | Start here |
| --- | --- |
| Dashboard and session history | [Layout](web/index.html) · [Styles](web/style.css) · [App](web/app.mjs) |
| Face tracking and event thresholds | [Worker](web/worker.js) · [Monitor](web/monitor.mjs) · [Tests](tests/monitor.test.mjs) |
| Local model setup and API | [Asset preparation](scripts/prepare-web.mjs) · [Server](scripts/serve.mjs) |
| Training and evaluation | [Research guide](docs/research.md) · [GRU training](scripts/train_gru.py) · [Calibration benchmark](scripts/calibration_check.py) |

## Credits

DDS uses [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js). The [demo mesh](web/mesh.mjs) adapts the [canonical MediaPipe face model](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj) with rounded coordinates and indexed triangles. See the [MediaPipe Apache 2.0 license](web/LICENSE.mediapipe).
