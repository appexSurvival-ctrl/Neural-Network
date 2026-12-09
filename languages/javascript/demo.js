"use strict";

const { Perceptron } = require("./perceptron");
const { NeuralNetwork, makeRng } = require("./nn");

function runPerceptronDemo() {
  const p = new Perceptron(2, 0.2, 7);
  const data = [
    [[0, 0], 0],
    [[0, 1], 1],
    [[1, 0], 1],
    [[1, 1], 1],
  ];
  for (let epoch = 0; epoch < 25; epoch++) {
    for (const [x, y] of data) p.trainStep(x, y);
  }
  const acc =
    data.filter(([x, y]) => p.predict(x) === y).length / data.length;
  console.log(`JS Perceptron (OR gate) accuracy: ${(acc * 100).toFixed(1)}%`);
}

function makeMoons(n = 200, noise = 0.12, seed = 42) {
  const rng = makeRng(seed);
  const out = [];
  const half = Math.floor(n / 2);
  for (let i = 0; i < half; i++) {
    const a = (Math.PI * i) / Math.max(1, half - 1);
    out.push([[Math.cos(a) + (rng() - 0.5) * noise * 2, Math.sin(a) + (rng() - 0.5) * noise * 2], 0]);
  }
  for (let i = 0; i < n - half; i++) {
    const a = (Math.PI * i) / Math.max(1, n - half - 1);
    out.push([[1 - Math.cos(a) + (rng() - 0.5) * noise * 2, 1 - Math.sin(a) - 0.5 + (rng() - 0.5) * noise * 2], 1]);
  }
  return out;
}

function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

function runMlpDemo() {
  const train = makeMoons(180, 0.12, 11);
  const val = makeMoons(60, 0.12, 99);
  const rng = makeRng(42);
  const nn = new NeuralNetwork([2, 16, 16, 2], 42);

  for (let epoch = 1; epoch <= 80; epoch++) {
    shuffleInPlace(train, rng);
    let totalLoss = 0;
    for (const [x, y] of train) {
      totalLoss += nn.trainStep(x, y, 0.015, 0.8);
    }
    if (epoch === 1 || epoch % 20 === 0) {
      const ok = val.filter(([x, y]) => nn.predict(x) === y).length;
      console.log(
        `Epoch ${String(epoch).padStart(2)}/80 | loss=${(totalLoss / train.length).toFixed(4)} | val_acc=${((ok / val.length) * 100).toFixed(1)}%`
      );
    }
  }
}

runPerceptronDemo();
runMlpDemo();
