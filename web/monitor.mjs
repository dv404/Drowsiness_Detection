// Durations are measured in milliseconds. These are prototype settings.
export const CALIBRATION = 3000,
  GAP = 400,
  CLOSURE = 1200,
  MOUTH = 1800;
const clamp = (x) => Math.min(1, Math.max(0, x));
const quantile = (a, q) => [...a].sort((x, y) => x - y)[Math.floor((a.length - 1) * q)];

export function measure(faces, width, height) {
  if (faces.length !== 1) return null;
  const f = faces[0];
  const distance = (i, j) => Math.hypot((f[i].x - f[j].x) * width, (f[i].y - f[j].y) * height);
  const eyes = [distance(33, 133), distance(362, 263)];
  const mouthWidth = distance(78, 308);
  if (Math.min(...eyes) < 12 || Math.min(...eyes) / Math.max(...eyes) < 0.58 || mouthWidth < 12)
    return null;
  if (
    [33, 133, 362, 263, 78, 308, 13, 14].some(
      (i) => Math.min(f[i].x, f[i].y, 1 - f[i].x, 1 - f[i].y) < 0.02,
    )
  )
    return null;
  return {
    left: (distance(160, 144) + distance(158, 153)) / (2 * eyes[0]),
    right: (distance(385, 380) + distance(387, 373)) / (2 * eyes[1]),
    mouth: distance(13, 14) / mouthWidth,
  };
}

export class Monitor {
  constructor() {
    this.events = [];
    this.samples = [];
    this.intervals = [];
    this.validMs = 0;
    this.closures = 0;
    this.openings = 0;
    this.time = 0;
    this.state = "Calibrating";
    this.resetRuns();
  }
  resetRuns() {
    this.closedSince = this.mouthSince = null;
    this.alarmed = this.opened = false;
  }
  log(type) {
    this.events.push({ timeMs: Math.round(this.time), type });
    if (this.events.length > 200) this.events.shift();
  }
  update(time, signal) {
    if (!Number.isFinite(time) || time < this.time) throw Error("Invalid timestamp");
    const dt = time - this.time;
    this.time = time;
    const good =
      signal &&
      ["left", "right", "mouth"].every(
        (k) => Number.isFinite(signal[k]) && signal[k] >= 0 && signal[k] <= 1.5,
      );
    const gap = dt > GAP || !good;
    if (gap) {
      this.resetRuns();
      this.samples.length = 0;
      this.lastValid = false;
      this.previous = null;
      this.progress = 0;
      this.eye = this.mouth = this.share = null;
      if (this.state !== "Tracking lost") this.log("Tracking lost");
      this.state = "Tracking lost";
      if (!good) return false;
    }
    if (this.state === "Tracking lost") this.log("Tracking resumed");
    if (this.lastValid) this.validMs += dt;
    this.lastValid = true;
    if (!this.baseline) {
      this.state = "Calibrating";
      if (Math.min(signal.left, signal.right) < 0.1) {
        if (this.samples.length && time - this.samples.at(-1).time > GAP) {
          this.progress = 0;
          this.samples.length = 0;
        }
        return false;
      }
      this.samples.push({ ...signal, time });
      this.progress = clamp((time - this.samples[0].time) / CALIBRATION);
      if (this.progress < 1 || this.samples.length < 12) return false;
      this.baseline = ["left", "right"].map((k) =>
        quantile(
          this.samples.map((s) => s[k]),
          0.75,
        ),
      );
      this.samples.length = 0;
      this.calibratedAt = time;
      this.log("Calibration complete");
    }
    const left = signal.left / this.baseline[0],
      right = signal.right / this.baseline[1];
    this.eye = clamp((left + right) / 2);
    this.mouth = signal.mouth;
    const closed = Math.max(left, right) < 0.48;
    if (this.previous && !gap && dt > 0) {
      this.intervals.push({ start: time - dt, end: time, closed: this.previous.closed });
    }
    this.previous = { time, closed };
    const start = Math.max(0, time - 60000);
    while (this.intervals.length && this.intervals[0].end <= start) this.intervals.shift();
    let visible = 0,
      shut = 0;
    for (const s of this.intervals) {
      const length = s.end - Math.max(s.start, start);
      visible += length;
      if (s.closed) shut += length;
    }
    this.share =
      visible >= 3000 && visible >= 0.8 * Math.min(60000, time - this.calibratedAt)
        ? shut / visible
        : null;
    if (closed) this.closedSince ??= time;
    else {
      this.closedSince = null;
      this.alarmed = false;
    }
    if (signal.mouth > 0.52) this.mouthSince ??= time;
    else {
      this.mouthSince = null;
      this.opened = false;
    }
    if (this.mouthSince !== null && time - this.mouthSince >= MOUTH && !this.opened) {
      this.openings++;
      this.opened = true;
      this.log("Sustained mouth opening");
    }
    const alarm = this.closedSince !== null && time - this.closedSince >= CLOSURE && !this.alarmed;
    if (alarm) {
      this.closures++;
      this.alarmed = true;
      this.log("Prolonged eye closure");
    }
    this.state = this.alarmed ? "Eyes closed" : this.opened ? "Mouth open" : "Monitoring";
    return alarm;
  }
  report() {
    return {
      durationMs: Math.round(this.time),
      trackedMs: Math.round(this.validMs),
      calibrated: !!this.baseline,
      closures: this.closures,
      mouthOpenings: this.openings,
      events: this.events.slice(),
    };
  }
}
