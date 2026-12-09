from math import exp
from random import Random

X, y, w = [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]], [0, 0, 1, 1], [
    Random(1).uniform(-1, 1) for _ in range(3)
]
for _ in range(500):
    for xi, yi in zip(X, y):
        p = 1.0 / (1.0 + exp(-sum(wi * xj for wi, xj in zip(w, xi))))
        w = [wi - 0.5 * (p - yi) * p * (1.0 - p) * xj for wi, xj in zip(w, xi)]
print("Preds:", [round(1.0 / (1.0 + exp(-sum(a * b for a, b in zip(w, xi)))), 3) for xi in X])
