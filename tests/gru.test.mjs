import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Monitor } from "../frontend/monitor.mjs";
import { predict } from "../frontend/gru.mjs";
import { SignalWindow } from "../frontend/features.mjs";

const open = { left: .3, right: .3, mouth: .08, pose: .35 };
const droop = { ...open, left: .195, right: .195 };

function ready() {
  const m = new Monitor();
  for (let t = 0; t < 6000; t += 100) {
    m.update(t, open);
    assert.equal(m.score, null);
  }
  m.update(6000, open);
  assert.ok(m.score > 0 && m.score < .5);
  return m;
}

test("JS GRU agrees with Keras on five synthetic sequences", () => {
  const { x, scores } = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url)));
  assert.equal(x.length, 5);
  x.forEach((sequence,i) => assert.ok(Math.abs(predict(sequence) - scores[i]) < 1e-5));
  assert.throws(() => predict([]));
});

test("moderate drooping triggers ML independently of the closure rule", () => {
  const m = ready();
  let tones = 0;
  for (let t = 6100; t <= 10500; t += 100) if (m.update(t, droop)) tones++;
  assert.equal(tones, 1);
  assert.equal(m.closures, 0);
  assert.equal(m.mlAlerts, 1);
  assert.equal(m.state, "Possible drowsiness");
  assert.ok(m.report().peakScore >= .75);
  for (let t = 10600; t <= 15000; t += 100) m.update(t, open);
  assert.equal(m.high, false);
  assert.ok(m.score < .5);
});

test("lost faces, frame stalls and recalibration clear all live scores", () => {
  const m = ready();
  for (let t = 6100; t <= 9500; t += 100) m.update(t, droop);
  m.update(9600, null);
  assert.equal(m.score, null);
  assert.equal(m.high, false);
  for (let t = 9700; t < 12700; t += 100) m.update(t, open);
  assert.equal(m.score, null);
  m.update(12700, open);
  assert.ok(m.score > 0);
  m.update(13300, open);
  assert.equal(m.score, null);
  for (let t = 13400; t <= 16300; t += 100) m.update(t, open);
  assert.ok(m.score > 0);
  m.recalibrate();
  assert.equal(m.score, null);
  assert.equal(m.baseline, null);
  assert.equal(m.report().mlAlerts, 1);
});

test("a single continuous closure produces one tone when both mechanisms fire", () => {
  const m = ready();
  let tones = 0;
  for (let t = 6100; t <= 11100; t += 100)
    if (m.update(t, { ...open, left: .02, right: .02 })) tones++;
  assert.equal(m.mlAlerts, 1);
  assert.equal(m.closures, 1);
  assert.equal(tones, 1);
});

test("the same linear motion gives equivalent inference at different frame rates", () => {
  const predictions = [50, 80, 120, 200].map((step) => {
    const w = new SignalWindow([.3, .3, .35]);
    let rows;
    for (let t = 0; t < 3000; t += step)
      w.push(t, { ...open, left: .3 - t * .00004, right: .3 - t * .00004 });
    rows = w.push(3000, { ...open, left: .18, right: .18 });
    return predict(rows);
  });
  assert.ok(Math.max(...predictions) - Math.min(...predictions) < 1e-6);
});
