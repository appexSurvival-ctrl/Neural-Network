"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { Perceptron } = require("./perceptron");
const { NeuralNetwork } = require("./nn");

test("Perceptron learns linear OR gate", () => {
  const p = new Perceptron(2, 0.2, 1);
  const data = [
    [[0, 0], 0],
    [[0, 1], 1],
    [[1, 0], 1],
    [[1, 1], 1],
  ];
  for (let epoch = 0; epoch < 30; epoch++) {
    for (const [x, y] of data) p.trainStep(x, y);
  }
  for (const [x, y] of data) {
    assert.equal(p.predict(x), y);
  }
});

test("NeuralNetwork learns non-linear XOR", () => {
  const nn = new NeuralNetwork([2, 8, 2], 7);
  const xor = [
    [[-1, -1], 0],
    [[-1, 1], 1],
    [[1, -1], 1],
    [[1, 1], 0],
  ];
  for (let epoch = 0; epoch < 150; epoch++) {
    for (const [x, y] of xor) nn.trainStep(x, y, 0.04, 0.85);
  }
  for (const [x, y] of xor) {
    assert.equal(nn.predict(x), y);
  }
});
