# DDS · Python research guide

[Back to DDS](../README.md)

The Python tools explore two questions. Does a personal baseline help a classifier generalize to a new person? Can a recurrent network learn useful patterns from a sequence of facial measurements?

The [browser app](../web/monitor.mjs) uses MediaPipe and elapsed time. The Python experiments use dlib landmarks and fixed-length windows. Their scores apply only to the Python experiments.

## Personal calibration experiment

The [benchmark](../scripts/calibration_check.py) fits an Extra Trees classifier on three people and tests it on a fourth. It repeats this for each person, giving each equal weight in the final scores. Both models see the same evaluation windows. The personalized model also receives the difference between each feature and that person's reference median for the same eyewear condition.

| Windows excluded from fitting and scoring | Windows scored | Generic balanced accuracy | Personalized balanced accuracy |
| --- | ---: | ---: | ---: |
| Only the 140 calibration windows | 1,820 | 66.0% | 71.5% |
| All recordings used for calibration | 1,375 | 58.8% | 62.3% |

**The second comparison is the harder test.** It keeps every window from the reference recordings out of scoring, including windows adjacent to calibration samples. Balanced accuracy averages the detection rates for the two classes. In the stricter test, the personalized classifier caught 86.2% of drowsy windows but incorrectly flagged 61.6% of alert windows, averaged across people.

This is an exploratory result from four subject IDs and a single seed. The benchmark uses the first 20 cached windows per person and eyewear condition from recordings named `nonsleepyCombination`. Cache order may differ from recording order. Two of the 140 reference windows carry a drowsy label. The results depend on having reference data from each new person.

## Local setup

Run the commands from the repository root. The browser demo runs independently of this environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [requirements](../requirements.txt) include TensorFlow, scikit-learn, OpenCV and dlib. Data, the 68-point landmark predictor, trained weights and scaler are excluded from Git.

| Task | Required local files |
| --- | --- |
| Repeat the Extra Trees comparison | `data/processed/nthuddd_features.npz` with arrays `X`, `y` and `groups` |
| Run webcam rules | `models/shape_predictor_68_face_landmarks.dat` plus the bundled Haar cascade for the default detector |
| Run hybrid inference | Webcam prerequisites, `models/drowsiness_gru_model.keras` and the matching `models/gru_scaler_stats.npz` |
| Train a GRU | A compatible feature cache, or the predictor and labeled frames to create one |

With the existing cache, run the calibration benchmark without retraining the GRU or overwriting its weights.

```sh
python scripts/calibration_check.py
```

The command prints JSON with per-person confusion counts, metrics, package versions and a cache fingerprint. The run above used NumPy 2.4.4, scikit-learn 1.8.0, seed 42, and 1,960 windows of 30 frames each.

<details>
<summary>Feature cache fingerprint</summary>

```text
SHA-256  d2fda14e5128b4bcddd1781892fea838f91bd128708079473fbef0aea76f345f
```

</details>

## Webcam modes

```sh
python scripts/detect_realtime.py --mode rules --no-alarm
python scripts/detect_realtime.py --mode hybrid --webcam 0
```

Press **q** in the camera window to quit. The default `auto` mode selects hybrid inference when both training artifacts are present and falls back to rules when either is missing. Explicit `hybrid` mode requires both. The original `python drowsiness_yawn.py` entry point remains available.

### How a prediction is made

1. [OpenCV and dlib](../src/drowsiness/features.py) locate 68 facial landmarks. Geometry gives the eye aspect ratio (EAR), mouth aspect ratio (MAR), and head pitch. Rules mode can use all three.
2. The [webcam runner](../src/drowsiness/realtime.py) buffers 30 valid EAR and MAR pairs. It clears the buffer on face loss or invalid eye geometry and uses the fallback rules while the buffer fills.
3. The [hybrid model](../src/drowsiness/model.py) adds frame-to-frame changes in EAR and MAR. A scaler fitted on training samples normalizes the four channels. Two gated recurrent unit (GRU) layers with 64 and 32 units produce a binary score.
4. Scores below 0.40 map to `ALERT`, scores from 0.40 through 0.60 to `WARNING`, and higher scores to `DROWSY`. The middle band is a decision rule. The network was trained on two classes.
5. A continuous run of 12 valid frames with EAR below 0.21 or 8 frames with MAR above 0.75 raises the level by one, capped at `DROWSY`. With a full hybrid window, only the highest level requests an audible alarm.

The duration of 30 frames varies with capture rate. The [Python explanation helper](../src/drowsiness/explainer.py) is separate from the camera loop. The browser's optional report feature uses the Node.js server.

## Training and evaluation

The [dataset loader](../src/drowsiness/dataset.py) expects NTHU-style frame names such as `001_glasses_yawning_42_drowsy.jpg`. Place labeled images in the following layout.

```text
data/Multi class/train/
├── drowsy/
│   ├── sleepyCombination/
│   ├── slowBlinkWithNodding/
│   └── yawning/
└── notdrowsy/
```

Place non-drowsy frames directly in `notdrowsy/`. The loader sorts frames numerically and breaks sequences at gaps. Each window stays within a class and recording. Real transitions between labels require separate continuous-session evaluation.

> [!WARNING]
> Training replaces the saved model and scaler. Preserve a copy of any weights you want to keep. The script reuses an existing cache by filename, so choose a new `--cache` path after changing the inputs, detector or window settings.

```sh
python scripts/train_gru.py --split-by subject --epochs 30 --workers 1
```

The [training script](../scripts/train_gru.py) holds out test subjects first, then selects validation subjects from the remaining people. It fits normalization on training windows and uses validation loss for early stopping. The final test subjects stay outside both steps. With four people, the default split leaves just two for fitting.

### Earlier GRU results

The [previous experiment record](https://github.com/dv404/Drowsiness_Detection/blob/d360090b4a1fe3e1acc2f621799dbe0055c05a75/README.md#model-performance--verified-metrics) reported 71.23% accuracy and 0.8023 ROC AUC on 504 windows grouped by recording. All three evaluation subjects also appeared in training, and the evaluation partition influenced early stopping. The current split and consecutive-frame rule have changed. Treat those historical results as a baseline only.

A stronger evaluation would replay uninterrupted sessions from new participants and measure missed events, false audible alarms per hour, delay to the first warning, and time without tracking. A count of flagged windows alone cannot establish how often someone would hear an alarm.
