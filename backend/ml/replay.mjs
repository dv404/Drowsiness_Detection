// Replay held-out predictions through the deployed history, fusion and alert logic.
import { readFileSync } from "node:fs";
import { WarningPolicy } from "../../frontend/warning.mjs";
import { MotionHistory, forestScore, combine } from "../../frontend/context.mjs";
import { STEP } from "../../frontend/features.mjs";

let previous, policy, history;
const { trees, rows } = JSON.parse(readFileSync(0, "utf8"));
const results = rows.map(row => {
  if (row.name !== previous?.name || row.t - previous.t !== STEP) {
    policy = new WarningPolicy();
    history = new MotionHistory();
  }
  previous = row;
  const forest = forestScore(trees, history.update(row.t, row.x));
  const score = combine(row.x, row.score, forest);
  return [forest, score, Number(policy.update(row.t, row.x, score))];
});
process.stdout.write(JSON.stringify(results));
