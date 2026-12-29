import { STEP } from "./features.mjs";

// Use only recent, contiguous measurements. The first 16 samples already
// exist when the GRU becomes ready, so this adds no startup delay.
export const CAPACITY = 1 + 36000 / STEP;
export class MotionHistory {
  rows = [];
  update(time, sequence) {
    const steps = (time - this.last) / STEP;
    if (!Number.isInteger(steps) || steps < 1 || steps > 2) this.rows = sequence.slice();
    else this.rows.push(...sequence.slice(-steps));
    this.last = time;
    if (this.rows.length > CAPACITY) this.rows.splice(0, this.rows.length - CAPACITY);
    return describe(this.rows);
  }
}

// Shared feature order for scikit-learn training and live inference.
function describe(rows) {
  const n = rows.length;
  const columns = [0, 1, 2].map(i => rows.map(row => row[i]));
  const sum = a => a.reduce((total, x) => total + x, 0);
  const mean = columns.map(a => sum(a) / n);
  const deviation = columns.map((a, i) => Math.sqrt(sum(a.map(x => (x - mean[i]) ** 2)) / n));
  const motion = columns.map(a => sum(a.slice(1).map((x, i) => Math.abs(x - a[i]))) / (n - 1));
  const sorted = columns.map(a => a.slice().sort((x, y) => x - y));
  function quantile(q) {
    const k = q * (n - 1), lo = Math.floor(k);
    return sorted.map(a => a[lo] + (k - lo) * (a[Math.ceil(k)] - a[lo]));
  }
  return [
    ...mean, ...deviation, ...quantile(0), ...quantile(1), ...motion,
    ...quantile(.1), ...quantile(.9),
    ...columns.slice(0, 2).map(a => a.filter(x => x > 1).length / n),
  ];
}

// A split stores [feature index, threshold, right child]. Left is the next
// node in depth-first order. A numeric leaf stores the drowsy class share.
export function forestScore(trees, stats) {
  const x = Float32Array.from(stats);
  let sum = 0;
  for (const tree of trees) {
    let i = 0;
    while (Array.isArray(tree[i])) {
      const [feature, threshold, right] = tree[i];
      i = x[feature] <= threshold ? i + 1 : right;
    }
    sum += tree[i];
  }
  return sum / trees.length;
}

export function combine(sequence, gru, forest) {
  // Give rapid bilateral drooping priority over a long stretch of normal motion.
  const recent = sequence.slice(-5).reduce((total, row) => total + row[0], 0) / 5;
  return recent >= 0.6 && gru >= 0.85 ? Math.max(gru, forest) : forest;
}
