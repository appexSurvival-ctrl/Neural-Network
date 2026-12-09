"""Unit tests and numerical gradient checks for the Scalar autograd engine."""

from __future__ import annotations

import unittest

from nn_scratch.nn import ScalarMLP
from nn_scratch.optim import AdamW
from nn_scratch.scalar import Value


def _numerical_grad(fn, inputs: list[Value], eps: float = 1e-6) -> list[float]:
    grads: list[float] = []
    for v in inputs:
        orig = v.data
        v.data = orig + eps
        f_plus = fn().data
        v.data = orig - eps
        f_minus = fn().data
        v.data = orig
        grads.append((f_plus - f_minus) / (2.0 * eps))
    return grads


class TestScalarAutograd(unittest.TestCase):
    def test_arithmetic_and_activations_match_finite_diff(self) -> None:
        a = Value(1.3)
        b = Value(-0.7)
        c = Value(2.1)

        def build() -> Value:
            z = ((a * b + c) / (a + 2.0)).tanh()
            u = (z ** 2 + a.relu() - b.leaky_relu(0.1)).sigmoid()
            return (u.exp() + (a * a + 1.0).log()) * 0.5

        out = build()
        out.backward()
        analytical = [a.grad, b.grad, c.grad]
        numerical = _numerical_grad(build, [a, b, c])
        for an, nu in zip(analytical, numerical):
            self.assertAlmostEqual(an, nu, places=5)

    def test_fused_dot_matches_finite_diff(self) -> None:
        w = [Value(0.4), Value(-1.2), Value(0.9)]
        x = [Value(1.5), Value(-0.3), Value(0.8)]
        b = Value(0.25)

        def build() -> Value:
            return Value.dot(w, x, b).tanh()

        out = build()
        out.backward()
        params = w + x + [b]
        analytical = [p.grad for p in params]
        numerical = _numerical_grad(build, params)
        for an, nu in zip(analytical, numerical):
            self.assertAlmostEqual(an, nu, places=5)

    def test_deep_graph_iterative_backward_no_recursion_error(self) -> None:
        x = Value(1.0)
        cur = x
        for _ in range(2500):
            cur = cur + 0.001
        cur.backward()
        self.assertAlmostEqual(x.grad, 1.0, places=6)

    def test_scalar_mlp_learns_xor(self) -> None:
        xs = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        ys = [-1.0, 1.0, 1.0, -1.0]
        model = ScalarMLP(2, [6, 1], activation="tanh", seed=42)
        opt = AdamW(model.parameters(), lr=0.08, weight_decay=0.0)

        for _ in range(120):
            opt.zero_grad()
            loss = Value(0.0)
            for xi, yi in zip(xs, ys):
                pred = model(xi)
                diff = pred - yi
                loss = loss + diff * diff
            loss = loss / len(xs)
            loss.backward()
            opt.step()

        preds = [1.0 if model(xi).data > 0.0 else -1.0 for xi in xs]
        self.assertEqual(preds, ys)


if __name__ == "__main__":
    unittest.main()
