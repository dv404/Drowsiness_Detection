import test from "node:test";
import assert from "node:assert/strict";
import { Monitor, measure } from "../frontend/monitor.mjs";

const open = { left: 0.32, right: 0.3, mouth: 0.08 };
const shut = { ...open, left: 0, right: 0 };
function calibrated(level = open) {
  const m = new Monitor();
  for (let time = 0; time <= 3000; time += 100) m.update(time, level);
  assert.equal(m.state, "Monitoring");
  return m;
}
test("personal calibration and short blinks", () => {
  const person = { left: 0.17, right: 0.18, mouth: 0.05 };
  const m = calibrated(person);
  for (let i = 1; i <= 40; i++) m.update(3000 + 100 * i, i % 4 >= 2 ? shut : person);
  assert.equal(m.closures, 0);
  assert.equal(m.share, 0.5);
});
test("one alarm per continuous bilateral closure, regardless of frame rate", () => {
  for (const step of [50, 80, 100, 200]) {
    const m = calibrated();
    const times = [];
    for (let t = 3200; t < 6400; t += step) if (m.update(t, shut)) times.push(t);
    assert.deepEqual(times, [4400]);
    m.update(6400, open);
    for (let t = 6500; t <= 7800; t += 100) m.update(t, shut);
    assert.equal(m.closures, 2);
  }
});
test("a wink or sustained mouth opening alone cannot sound the alarm", () => {
  const m = calibrated();
  for (let t = 3100; t <= 7100; t += 100)
    assert.equal(m.update(t, { ...open, left: 0, mouth: 0.66 }), false);
  assert.equal(m.openings, 1);
  assert.equal(m.closures, 0);
});
test("missing, invalid and delayed frames break a closure", () => {
  const m = calibrated();
  for (let t = 3100; t <= 4100; t += 100) m.update(t, shut);
  m.update(4200, null);
  assert.equal(m.state, "Tracking lost");
  for (let t = 4300; t <= 5300; t += 100) m.update(t, shut);
  m.update(6000, shut);
  m.update(6100, { ...open, mouth: NaN });
  assert.equal(m.state, "Tracking lost");
  assert.equal(m.closures, 0);
  assert.equal(m.report().trackedMs, 5100);
  assert.throws(() => m.update(4000, open));
});
test("closure percentage requires valid time and discards stale intervals", () => {
  const m = calibrated();
  for (let t = 3100; t < 6000; t += 100) m.update(t, shut);
  assert.equal(m.share, null);
  m.update(6000, open);
  assert.ok(m.share > 0.9);
  for (let t = 6100; t <= 9000; t += 100) m.update(t, null);
  m.update(9100, open);
  assert.equal(m.share, null);
  for (let t = 9200; t <= 75000; t += 100) m.update(t, open);
  assert.equal(m.share, 0);
  assert.ok(m.intervals.length <= 600);
});
test("multiple or degenerate face detections are unavailable", () => {
  assert.equal(measure([], 640, 480), null);
  assert.equal(measure([[], []], 640, 480), null);
  assert.equal(measure([Array(478).fill({ x: 0.5, y: 0.5 })], 640, 480), null);
});
test("closed eyes alone do not establish an open-eye baseline", () => {
  const m = new Monitor();
  for (let t = 0; t <= 5000; t += 100) m.update(t, shut);
  assert.equal(m.report().calibrated, false);
  assert.equal(m.closures, 0);
});
