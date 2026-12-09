"use strict";

function makeRng(seed = 42) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-12, 1.0 - rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Optimized Float64Array Multi-Layer Perceptron with Momentum SGD.
 */
class NeuralNetwork {
  constructor(layerSizes, seed = 42) {
    this.layerSizes = layerSizes.slice();
    this.numLayers = layerSizes.length - 1;
    const rng = makeRng(seed);

    this.weights = [];
    this.biases = [];
    this.velW = [];
    this.velB = [];

    for (let l = 0; l < this.numLayers; l++) {
      const inDim = layerSizes[l];
      const outDim = layerSizes[l + 1];
      const std = Math.sqrt(1.0 / inDim);
      const w = new Float64Array(inDim * outDim);
      for (let i = 0; i < w.length; i++) w[i] = randn(rng) * std;
      this.weights.push(w);
      this.biases.push(new Float64Array(outDim));
      this.velW.push(new Float64Array(inDim * outDim));
      this.velB.push(new Float64Array(outDim));
    }
  }

  forward(input) {
    let cur = Float64Array.from(input);
    const acts = [cur];
    for (let l = 0; l < this.numLayers; l++) {
      const inDim = this.layerSizes[l];
      const outDim = this.layerSizes[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const next = new Float64Array(outDim);
      const isHidden = l < this.numLayers - 1;

      for (let o = 0; o < outDim; o++) {
        let sum = b[o];
        for (let i = 0; i < inDim; i++) {
          sum += cur[i] * w[i * outDim + o];
        }
        next[o] = isHidden ? Math.tanh(sum) : sum;
      }
      cur = next;
      acts.push(cur);
    }
    return { logits: cur, acts };
  }

  static softmax(logits) {
    let maxV = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxV) maxV = logits[i];
    }
    const probs = new Float64Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxV);
      probs[i] = e;
      sum += e;
    }
    for (let i = 0; i < probs.length; i++) probs[i] /= sum;
    return probs;
  }

  trainStep(input, targetClass, lr = 0.03, momentum = 0.9) {
    const { logits, acts } = this.forward(input);
    const probs = NeuralNetwork.softmax(logits);
    const loss = -Math.log(Math.max(probs[targetClass], 1e-12));

    let dOut = probs;
    dOut[targetClass] -= 1.0;

    for (let l = this.numLayers - 1; l >= 0; l--) {
      const inDim = this.layerSizes[l];
      const outDim = this.layerSizes[l + 1];
      const prevAct = acts[l];
      const curAct = acts[l + 1];
      const w = this.weights[l];
      const b = this.biases[l];
      const vw = this.velW[l];
      const vb = this.velB[l];
      const isHidden = l < this.numLayers - 1;

      const dZ = new Float64Array(outDim);
      for (let o = 0; o < outDim; o++) {
        dZ[o] = isHidden ? dOut[o] * (1.0 - curAct[o] * curAct[o]) : dOut[o];
      }

      const dPrev = new Float64Array(inDim);
      for (let i = 0; i < inDim; i++) {
        let acc = 0.0;
        const wOff = i * outDim;
        for (let o = 0; o < outDim; o++) {
          acc += dZ[o] * w[wOff + o];
          const g = prevAct[i] * dZ[o];
          vw[wOff + o] = momentum * vw[wOff + o] + g;
          w[wOff + o] -= lr * vw[wOff + o];
        }
        dPrev[i] = acc;
      }

      for (let o = 0; o < outDim; o++) {
        vb[o] = momentum * vb[o] + dZ[o];
        b[o] -= lr * vb[o];
      }
      dOut = dPrev;
    }
    return loss;
  }

  predict(input) {
    const { logits } = this.forward(input);
    let best = 0;
    for (let i = 1; i < logits.length; i++) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }
}

module.exports = { NeuralNetwork, makeRng };
