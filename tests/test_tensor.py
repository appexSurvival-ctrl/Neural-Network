"""Unit tests and numerical finite-difference gradient checks for Tensor autograd."""

from __future__ import annotations

import unittest

from nn_scratch.losses import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from nn_scratch.nn import LayerNorm, Linear
from nn_scratch.tensor import Tensor, no_grad


def _check_tensor_grad(
    test: unittest.TestCase,
    fn,
    params: list[Tensor],
    eps: float = 1e-5,
    places: int = 4,
) -> None:
    for p in params:
        p.zero_grad()
    loss = fn()
    loss.backward()

    for p in params:
        test.assertIsNotNone(p.grad)
        analytical = list(p.grad)
        for i in range(len(p.data)):
            orig = p.data[i]
            p.data[i] = orig + eps
            with no_grad():
                f_plus = fn().item()
            p.data[i] = orig - eps
            with no_grad():
                f_minus = fn().item()
            p.data[i] = orig
            num = (f_plus - f_minus) / (2.0 * eps)
            test.assertAlmostEqual(analytical[i], num, places=places)


class TestTensorAutograd(unittest.TestCase):
    def test_matmul_broadcast_and_activations_grad(self) -> None:
        x = Tensor([[0.5, -1.1, 0.3], [-0.4, 0.8, 1.2]], requires_grad=True)
        layer = Linear(3, 4, init="kaiming", seed=1)
        weights = Tensor([0.2, -0.5, 0.7, 0.1], requires_grad=True)

        def fn() -> Tensor:
            h = layer(x).gelu() + layer(x).leaky_relu(0.1) + layer(x).tanh() + layer(x).sigmoid()
            return (h * weights).sum()

        _check_tensor_grad(self, fn, [x, layer.weight, layer.bias, weights])

    def test_layernorm_grad(self) -> None:
        x = Tensor([[0.3, -0.7, 1.2, 0.4], [-1.5, 0.2, 0.8, -0.1]], requires_grad=True)
        ln = LayerNorm(4)
        proj = Tensor([1.0, -0.5, 0.3, 0.8], requires_grad=True)

        def fn() -> Tensor:
            return (ln(x) * proj).sum()

        _check_tensor_grad(self, fn, [x, ln.gamma, ln.beta, proj], places=4)

    def test_softmax_and_log_softmax_grad(self) -> None:
        logits = Tensor([[1.2, -0.4, 0.8], [-0.5, 2.1, 0.3]], requires_grad=True)
        w = Tensor([[0.4, -0.2, 0.7], [0.1, 0.9, -0.6]], requires_grad=True)

        def fn_sm() -> Tensor:
            return (logits.softmax() * w).sum()

        _check_tensor_grad(self, fn_sm, [logits])

        def fn_lsm() -> Tensor:
            return (logits.log_softmax() * w).sum()

        _check_tensor_grad(self, fn_lsm, [logits])

    def test_losses_grad(self) -> None:
        logits = Tensor([[1.1, -0.6, 0.2], [-0.3, 1.4, -0.8]], requires_grad=True)
        ce = CrossEntropyLoss(label_smoothing=0.1)
        _check_tensor_grad(self, lambda: ce(logits, [0, 1]), [logits])

        bce = BCEWithLogitsLoss()
        bin_logits = Tensor([[0.7, -1.2], [2.5, -0.1]], requires_grad=True)
        targets = Tensor([[1.0, 0.0], [1.0, 1.0]])
        _check_tensor_grad(self, lambda: bce(bin_logits, targets), [bin_logits])

        mse = MSELoss()
        _check_tensor_grad(self, lambda: mse(bin_logits, targets), [bin_logits])

    def test_no_grad_disables_tracking(self) -> None:
        x = Tensor([[1.0, 2.0]], requires_grad=True)
        with no_grad():
            y = (x * 3.0).relu().sum()
        self.assertFalse(y.requires_grad)


if __name__ == "__main__":
    unittest.main()
