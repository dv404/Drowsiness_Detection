# DDS browser model

[Dashboard and results](../../README.md) · [Evaluation by subject](evaluation.json)

The browser ships with trained weights. The commands below are only for retraining. Use a dedicated Python 3.12 environment starting in the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt -r backend/ml/requirements.txt
python -m backend.prepare
nice -n 10 python -m backend.ml.extract
python -m backend.ml.windows
nice -n 10 python -m backend.ml.train
python -m unittest discover -s tests
```

## Data and features

1. Supply locally authorized daytime JPEG recordings under `data/Multi class/train/`. Each filename must follow `001_glasses_yawning_42_drowsy.jpg` with a numeric frame index and a final label of `drowsy` or `notdrowsy`. Each subject and eyewear condition needs a `nonsleepyCombination` reference clip. The local sample has four subjects, seven subject/eyewear pairs and 27 recordings. No dataset download runs automatically.
2. [Extraction](extract.py) restores frame order across label directories, uses the same Face Landmarker asset and confidence settings as the camera, and starts a new detector per recording. The source rate is an assumption based on daytime frame indices. Confirm timing before using other recordings. At 30 fps, one in six frames gives 5 Hz.
3. [Window generation](windows.py) mirrors the [frontend code](../../frontend/features.mjs) for geometry and personal calibration. The first valid calibration in each reference clip is reserved. The reference is reused across recordings for that person and eyewear condition. This assumes the person starts with open eyes and that the camera geometry is comparable. Windows never cross recordings, invalid detections or missing sampled frames.
4. Each short window contains 16 observations covering three seconds. The target is the current frame's filename label. The three inputs are twice the reduction in openness of the more open eye, twice the clipped inner lip gap divided by mouth width, and six times the displacement of the nose from its reference relative to the eye line, clipped to ±1. The last signal is a pose proxy. The classifier receives no subject identifiers, labels, timestamps or activity names as inputs.
5. The [motion history](../../frontend/context.mjs) grows from 16 to 181 observations, up to 36 seconds. The 23 statistics are the mean, standard deviation, minimum, maximum, mean absolute step change and 10th and 90th percentiles of each input, plus the shares of samples with an eye or mouth input above one. They use only the current and preceding observations. No timestamps or recording names enter the classifier.
6. [Training](train.py) compares class-balanced logistic regression, a 12-unit Keras GRU and a 64-tree Extra Trees classifier. Each fold holds out one person. The GRU trains for 14 epochs with batch size 128 on CPU. The forest uses a single worker, maximum depth eight and at least 20 samples per leaf. The evaluation uses scikit-learn predictions. The exported decision trees run in the browser.
7. [Replay](replay.py) mirrors the browser's score and warning logic to each held-out sequence. Extra Trees supplies the usual score. If the mean eye input over the latest five observations reaches 0.6 and the GRU score reaches 0.85, DDS takes the higher of the two scores. A warning requires a score of at least 0.55 for 600 ms and three or more observations with eye input at least 0.4 or pose input at least 0.3 in the short window. The closure timer is separate.
8. Of 10,963 sampled frames after calibration, 9,185 had complete short windows. We compared several history lengths, combinations and thresholds on the same four folds. Treat these figures as development estimates. Deployed weights use a final fit on all four subjects. Export replaces `frontend/weights.mjs`, `frontend/forest.mjs`, `tests/parity.json` and `backend/ml/evaluation.json`. Tests compare JavaScript GRU predictions with Keras on synthetic sequences to within 0.00001.

All source images, sparse landmarks and numeric windows stay in ignored `data/`. Treat these files as sensitive. Only aggregated metrics, synthetic fixtures and weights belong in the repository.
