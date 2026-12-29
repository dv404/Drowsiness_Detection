import test from "node:test";
import assert from "node:assert/strict";
import { MotionHistory, combine, forestScore, CAPACITY } from "../frontend/context.mjs";
import { Monitor } from "../frontend/monitor.mjs";
import { WarningPolicy } from "../frontend/warning.mjs";
import trees from "../frontend/forest.mjs";

const still = Array.from({length: 16}, () => [0, .16, 0]);
const droop = Array.from({length: 16}, () => [.7, .16, 0]);

test("rolling history is bounded and never includes pre-gap observations", () => {
  const history = new MotionHistory();
  history.update(3000, droop);
  const mixed = history.update(3200, still);
  assert.equal(mixed.length, 23);
  assert.ok(mixed[0] > 0);
  for (let t = 3400; t <= 44000; t += 200) history.update(t, still);
  assert.equal(history.rows.length, CAPACITY);
  assert.equal(history.rows[0][0], 0);
  history.update(44200, droop);
  const afterGap = history.update(48000, still);
  assert.deepEqual(afterGap, new MotionHistory().update(48000, still));
  assert.equal(history.rows.length, 16);
});

test("a skipped inference step still adds both resampled observations", () => {
  const history = new MotionHistory();
  history.update(3000, still);
  history.update(3400, droop);
  assert.equal(history.rows.length, 18);
  assert.deepEqual(history.rows.slice(-2), droop.slice(-2));
});

test("tree inference respects scikit-learn split directions and averages leaves", () => {
  const toy = [[[0, .5, 2], .25, .75], [.5]];
  assert.equal(forestScore(toy, [.5]), .375);
  assert.equal(forestScore(toy, [.51]), .625);
  assert.equal(trees.length, 64);
  for (const tree of trees) {
    tree.forEach((node, i) => {
      if (Array.isArray(node)) {
        assert.ok(node[0] >= 0 && node[0] < 23 && node[2] > i && node[2] < tree.length);
      } else assert.ok(node >= 0 && node <= 1);
    });
  }
});

test("longer movement context drives ordinary scores, rapid droop can override", () => {
  assert.equal(combine(still, .96, .1), .1);
  assert.equal(combine(droop, .96, .1), .96);
  assert.equal(combine(droop, .9, .98), .98);
  assert.equal(combine(droop, .25, .73), .73);
  const policy = new WarningPolicy();
  for (const t of [0, 200, 400]) assert.equal(policy.update(t, droop, .56), false);
  assert.equal(policy.update(600, droop, .56), true);
  assert.equal(policy.update(800, droop, .54), false);
});

test("face loss and recalibration erase long-term motion immediately", () => {
  const m = new Monitor();
  const signal = {left: .3, right: .3, mouth: .08, pose: .3};
  for (let t = 0; t <= 15000; t += 100) m.update(t, signal);
  assert.ok(m.history.rows.length > 16);
  assert.equal(m.mlAlerts, 0);
  m.update(15100, null);
  assert.equal(m.history.rows.length, 0);
  for (let t = 15200; t <= 19500; t += 100) m.update(t, signal);
  assert.ok(m.history.rows.length > 16);
  m.recalibrate();
  assert.equal(m.history.rows.length, 0);
  assert.equal(m.report().model, "dds-hybrid-v2");
});
