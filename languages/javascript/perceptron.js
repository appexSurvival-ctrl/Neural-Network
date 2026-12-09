"use strict";

/**
 * Classic Perceptron (binary step classifier) using Float64Array weights.
 */
class Perceptron {
  constructor(inputSize, lr = 0.1, seed = 42) {
    this.inputSize = inputSize;
    this.lr = lr;
    this.weights = new Float64Array(inputSize);
    this.bias = 0.0;
    let s = seed >>> 0;
    for (let i = 0; i < inputSize; i++) {
      s = (1664525 * s + 1013904223) >>> 0;
      this.weights[i] = (s / 0xffffffff) * 2 - 1;
    }
  }

  predict(inputs) {
    let sum = this.bias;
    for (let i = 0; i < this.inputSize; i++) {
      sum += this.weights[i] * inputs[i];
    }
    return sum >= 0 ? 1 : 0;
  }

  trainStep(inputs, target) {
    const pred = this.predict(inputs);
    const err = target - pred;
    if (err !== 0) {
      for (let i = 0; i < this.inputSize; i++) {
        this.weights[i] += this.lr * err * inputs[i];
      }
      this.bias += this.lr * err;
    }
    return Math.abs(err);
  }
}

module.exports = { Perceptron };
