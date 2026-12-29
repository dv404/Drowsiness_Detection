import weights from "./weights.mjs";
import { LENGTH } from "./features.mjs";

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

function affine(vector, matrix, bias) {
  const result = bias.slice();
  for (let i = 0; i < vector.length; i++) {
    for (let j = 0; j < result.length; j++) result[j] += vector[i] * matrix[i][j];
  }
  return result;
}

// Keras GRU(reset_after=true), gate order [update, reset, candidate].
// Each prediction starts with a zero hidden state, just like the training windows.
export function predict(sequence) {
  if (sequence.length !== LENGTH) throw Error("Incomplete GRU window");
  const { kernel, recurrent, bias, output, offset } = weights;
  const n = output.length;
  const state = new Float64Array(n);
  for (const row of sequence) {
    const x = affine(row, kernel, bias[0]);
    const h = affine(state, recurrent, bias[1]);
    for (let i = 0; i < n; i++) {
      const update = sigmoid(x[i] + h[i]);
      const reset = sigmoid(x[n+i] + h[n+i]);
      const candidate = Math.tanh(x[2*n+i] + reset * h[2*n+i]);
      state[i] = update * state[i] + (1 - update) * candidate;
    }
  }
  return sigmoid(output.reduce((sum, w, i) => sum + w * state[i], offset));
}
