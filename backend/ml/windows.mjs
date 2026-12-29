// Fit a separate reference for each person and eyewear condition.
// No calibration frames appear in either training or evaluation.
import { createReadStream, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { measure, SignalWindow, STEP } from "../../frontend/features.mjs";

import { MotionHistory } from "../../frontend/context.mjs";

const cache = new URL("../../data/processed/", import.meta.url);
const sessions = new Map();
for await (const line of createInterface({input: createReadStream(new URL("landmarks.jsonl", cache))})) {
  const [name, t, y, w, h, points] = JSON.parse(line);
  if (!sessions.has(name)) sessions.set(name, []);
  sessions.get(name).push({ t, y, s: points && measure([points], w, h) });
}

const references = new Map(), output = [];
for (const [name, frames] of sessions) {
  if (!name.endsWith("_nonsleepyCombination")) continue;
  const reference = new SignalWindow();
  for (const {t, s} of frames) {
    reference.push(t, s);
    if (!reference.baseline) continue;
    references.set(name.split("_").slice(0, 2).join("_"), { baseline: reference.baseline, t });
    console.log(name, "calibrated at", t, "ms");
    break;
  }
}
let eligible = 0;
for (const [name, frames] of sessions) {
  const [subject, glasses, activity] = name.split("_");
  const ref = references.get(subject + "_" + glasses);
  if (!ref) throw Error("Missing calibration for " + name);
  const window = new SignalWindow(ref.baseline);
  const history = new MotionHistory();
  let previous = null;
  for (const {t, y, s} of frames) {
    if (activity === "nonsleepyCombination" && t <= ref.t) continue;
    if (previous !== null && t - previous !== STEP) window.clear();
    previous = t;
    eligible++;
    const x = window.push(t, s);
    // Current frame label, with only preceding data and the current sample as inputs.
    if (x) output.push({subject, name, t, y, x, stats: history.update(t, x)});
  }
}
writeFileSync(new URL("windows.json", cache), JSON.stringify({eligible, windows: output}));
console.log(output.length, "usable windows from", eligible, "post-calibration samples");
