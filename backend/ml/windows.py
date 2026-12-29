"""Offline equivalent of the browser features for the 5 Hz landmarks cache."""
import json
from collections import defaultdict, deque
from math import floor, hypot, isfinite, sqrt
from pathlib import Path

CACHE = Path(__file__).resolve().parents[2] / "data/processed"
STEP = 200
SHORT = 16
LONG = 181


def measure(points, width, height):
    if not points:
        return None
    p = {int(i): (v["x"], v["y"]) for i, v in points.items()}

    def delta(i, j):
        return ((p[i][0] - p[j][0]) * width, (p[i][1] - p[j][1]) * height)

    def dist(i, j):
        return hypot(*delta(i, j))

    left, right, mouth = dist(33, 133), dist(362, 263), dist(78, 308)
    if min(left, right, mouth) < 12 or min(left, right) / max(left, right) < .58:
        return None
    if any(min(v, 1 - v) < .02 for i in (33, 133, 362, 263, 78, 308, 13, 14, 1) for v in p[i]):
        return None
    dx, dy = delta(263, 33)
    nx, ny = delta(1, 33)
    if hypot(dx, dy) < 24:
        return None
    sample = ((dist(160, 144) + dist(158, 153)) / (2 * left),
              (dist(385, 380) + dist(387, 373)) / (2 * right),
              dist(13, 14) / mouth, (dx * ny - dy * nx) / (dx * dx + dy * dy))
    if all(0 <= v <= 1.5 for v in sample[:3]) and isfinite(sample[3]):
        return sample
    return None


def calibrate(frames):
    good = []
    for t, _, sample in frames:
        if sample is None or (good and t - good[-1][0] > 400):
            good.clear()
        if sample is None or min(sample[:2]) < .1:
            continue
        good.append((t, sample))
        if t - good[0][0] >= 3000 and len(good) >= 12:
            baseline = [sorted(s[i] for _, s in good)[floor((len(good) - 1) * q)]
                        for i, q in ((0, .75), (1, .75), (3, .5))]
            return t, baseline
    raise ValueError("Insufficient usable open-eye calibration")


def normalize(sample, baseline):
    left, right, mouth, pose = sample
    return [2 * (1 - min(1, max(left / baseline[0], right / baseline[1]))),
            2 * min(1, mouth), min(1, max(-1, 6 * (pose - baseline[2])))]


def describe(rows):
    """Keep the same 23 values and order as frontend/context.mjs."""
    n = len(rows)
    cols = list(zip(*rows))
    means = [sum(c) / n for c in cols]
    deviation = [sqrt(sum((v - mean) ** 2 for v in c) / n) for c, mean in zip(cols, means)]
    motion = [sum(abs(a - b) for a, b in zip(c, c[1:])) / (n - 1) for c in cols]
    ordered = [sorted(c) for c in cols]

    def quantile(q):
        k = (n - 1) * q
        i = floor(k)
        return [c[i] + (k - i) * (c[min(i + 1, n - 1)] - c[i]) for c in ordered]

    shares = [sum(v > 1 for v in c) / n for c in cols[:2]]
    return means + deviation + quantile(0) + quantile(1) + motion + quantile(.1) + quantile(.9) + shares


def build(source):
    sessions = defaultdict(list)
    for line in source:
        name, t, label, width, height, points = json.loads(line)
        sessions[name].append((t, label, measure(points, width, height)))
    references = {name.rsplit("_", 1)[0]: calibrate(frames)
                  for name, frames in sessions.items() if name.endswith("_nonsleepyCombination")}
    output, eligible = [], 0
    for name, frames in sessions.items():
        person, glasses, activity = name.split("_")
        end, baseline = references[f"{person}_{glasses}"]
        history = deque(maxlen=LONG)
        sequence = deque(maxlen=SHORT)
        previous = None
        for t, y, sample in frames:
            if activity == "nonsleepyCombination" and t <= end:
                continue
            eligible += 1
            if sample is None or previous is None or t - previous != STEP:
                history.clear()
                sequence.clear()
            previous = t
            if sample is None:
                continue
            row = normalize(sample, baseline)
            sequence.append(row)
            history.append(row)
            if len(sequence) == SHORT:
                output.append(dict(subject=person, name=name, t=t, y=y,
                                   x=list(sequence), stats=describe(history)))
    if not output:
        raise ValueError("No usable training windows")
    return dict(eligible=eligible, windows=output)


if __name__ == "__main__":
    with (CACHE / "landmarks.jsonl").open() as source:
        data = build(source)
    path = CACHE / "windows.json"
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    temp.replace(path)
    print(len(data["windows"]), "usable windows from", data["eligible"], "post-calibration samples")
