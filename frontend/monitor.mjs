import { SignalWindow, valid, GAP, STEP } from "./features.mjs";
import { predict } from "./gru.mjs";
import trees from "./forest.mjs";
import { MotionHistory, combine, forestScore } from "./context.mjs";
export { measure, CALIBRATION, GAP } from "./features.mjs";

import { WarningPolicy } from "./warning.mjs";
export { HIGH } from "./warning.mjs";
export const CLOSURE = 1200, MOUTH = 1800;
const clamp = (x) => Math.min(1, Math.max(0, x));

export class Monitor {
  constructor() {
    this.events = [];
    this.window = new SignalWindow();
    this.mlAlerts = 0;
    this.peak = null;
    this.intervals = [];
    this.validMs = 0;
    this.closures = 0;
    this.openings = 0;
    this.time = 0;
    this.state = "Calibrating";
    this.resetRuns();
  }
  get baseline() { return this.window.baseline; }
  get progress() { return this.window.progress; }
  recalibrate() {
    this.window = new SignalWindow();
    this.intervals = [];
    this.resetRuns();
    this.previous = null;
    this.eye = this.mouth = this.share = null;
    this.state = "Calibrating";
    this.log("Recalibration started");
  }
  resetRuns() {
    this.window.clear();
    this.history = new MotionHistory();
    this.warning = new WarningPolicy();
    this.score = null;
    this.high = false;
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
    const good = valid(signal);
    const gap = dt > GAP || !good;
    if (gap) {
      this.resetRuns();
      this.lastValid = false;
      this.previous = null;
      this.eye = this.mouth = this.share = null;
      if (this.state !== "Tracking lost") this.log("Tracking lost");
      this.state = "Tracking lost";
      if (!good) return false;
    }
    if (this.state === "Tracking lost") this.log("Tracking resumed");
    if (this.lastValid) this.validMs += dt;
    this.lastValid = true;
    const calibrated = !!this.baseline;
    const sequence = this.window.push(time, signal);
    if (!calibrated) {
      this.state = "Calibrating";
      if (!this.baseline) return false;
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
    const wasHigh = this.high;
    if (sequence) {
      const at = this.window.next - STEP;
      const stats = this.history.update(at, sequence);
      this.score = combine(sequence, predict(sequence), forestScore(trees, stats));
      this.peak = Math.max(this.peak ?? 0, this.score);
      this.high = this.warning.update(at, sequence, this.score);
      if (this.high && !wasHigh) {
        this.mlAlerts++;
        this.log("Elevated drowsiness score");
      }
    }
    this.state = this.alarmed ? "Eyes closed" : this.high ? "Possible drowsiness"
      : this.opened ? "Mouth open" : "Monitoring";
    // Avoid a second chime when one sustained event triggers both detectors.
    return (alarm && !wasHigh) || (this.high && !wasHigh && !this.alarmed);
  }
  report() {
    return {
      durationMs: Math.round(this.time),
      trackedMs: Math.round(this.validMs),
      calibrated: this.calibratedAt != null,
      model: "dds-hybrid-v2",
      mlAlerts: this.mlAlerts,
      peakScore: this.peak,
      closures: this.closures,
      mouthOpenings: this.openings,
      events: this.events.slice(),
    };
  }
}
