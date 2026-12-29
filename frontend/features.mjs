// Both the camera and offline dataset builder use this exact pipeline.
export const CALIBRATION = 3000, GAP = 400, STEP = 200, LENGTH = 16;
const clamp = (x) => Math.min(1, Math.max(0, x));

export function measure(faces, width, height) {
  if (faces.length !== 1) return null;
  const f = faces[0];
  const distance = (i, j) => Math.hypot((f[i].x - f[j].x) * width, (f[i].y - f[j].y) * height);
  const eyes = [distance(33, 133), distance(362, 263)];
  const mouthWidth = distance(78, 308);
  if (Math.min(...eyes) < 12 || Math.min(...eyes) / Math.max(...eyes) < 0.58 || mouthWidth < 12)
    return null;
  if (
    [33, 133, 362, 263, 78, 308, 13, 14, 1].some(
      (i) => Math.min(f[i].x, f[i].y, 1 - f[i].x, 1 - f[i].y) < 0.02,
    )
  ) return null;
  // Signed nose distance from the eye line, in units of outer eye span.
  const dx = (f[263].x - f[33].x) * width, dy = (f[263].y - f[33].y) * height;
  if (Math.hypot(dx, dy) < 24) return null;
  return {
    left: (distance(160, 144) + distance(158, 153)) / (2 * eyes[0]),
    right: (distance(385, 380) + distance(387, 373)) / (2 * eyes[1]),
    mouth: distance(13, 14) / mouthWidth,
    pose: (dx * (f[1].y - f[33].y) * height - dy * (f[1].x - f[33].x) * width) / (dx*dx + dy*dy),
  };
}

export function valid(s) {
  return !!s && ["left", "right", "mouth"].every(
    (k) => Number.isFinite(s[k]) && s[k] >= 0 && s[k] <= 1.5,
  ) && Number.isFinite(s.pose ?? 0);
}

export class SignalWindow {
  constructor(baseline = null) {
    this.baseline = baseline;
    this.clear();
  }
  clear() {
    this.samples = [];
    this.progress = 0;
    this.rows = [];
    this.previous = null;
  }
  calibrate(time, s) {
    if (this.samples.length && time - this.samples.at(-1).time > GAP) this.clear();
    if (Math.min(s.left, s.right) < 0.1) return;
    this.samples.push({ ...s, time });
    this.progress = clamp((time - this.samples[0].time) / CALIBRATION);
    if (this.progress < 1 || this.samples.length < 12) return;
    const quantile = (key, q) => this.samples.map((v) => v[key] ?? 0)
      .sort((a,b) => a-b)[Math.floor((this.samples.length - 1) * q)];
    this.baseline = [quantile("left", .75), quantile("right", .75), quantile("pose", .5)];
    this.samples = [];
  }
  // Linear interpolation onto a fixed clock keeps the sequence independent of webcam FPS.
  push(time, s) {
    if (!valid(s) || (this.previous && time - this.previous.time > GAP)) this.clear();
    if (!valid(s)) return null;
    if (!this.baseline) this.calibrate(time, s);
    if (!this.baseline) return null;
    const [l, r, pose] = this.baseline;
    const row = [
      2 * (1 - clamp(Math.max(s.left / l, s.right / r))),
      2 * clamp(s.mouth),
      Math.max(-1, Math.min(1, 6 * ((s.pose ?? 0) - pose))),
    ];
    const prev = this.previous;
    this.previous = { time, row };
    if (!prev) {
      this.rows.push(row);
      this.next = time + STEP;
      return null;
    }
    if (time < this.next) return null;
    while (this.next <= time) {
      const fraction = (this.next - prev.time) / (time - prev.time);
      this.rows.push(row.map((x,i) => prev.row[i] + fraction * (x - prev.row[i])));
      if (this.rows.length > LENGTH) this.rows.shift();
      this.next += STEP;
    }
    return this.rows.length === LENGTH ? this.rows.slice() : null;
  }
}
