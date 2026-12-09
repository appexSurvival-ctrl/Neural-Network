"""Unit tests and numerical gradient checks for Conv2D, MaxPool2D, Flatten, and LSTM."""

from __future__ import annotations

import unittest

from nn_scratch.cnn import Conv2D, Flatten, MaxPool2D
from nn_scratch.losses import CrossEntropyLoss
from nn_scratch.nn import Sequential
from nn_scratch.rnn import LSTM, LSTMCell
from nn_scratch.tensor import Tensor, no_grad


def _check_grad(test: unittest.TestCase, fn, params: list[Tensor], eps: float = 1e-5) -> None:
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
                fp = fn().item()
            p.data[i] = orig - eps
            with no_grad():
                fm = fn().item()
            p.data[i] = orig
            num = (fp - fm) / (2.0 * eps)
            test.assertAlmostEqual(analytical[i], num, places=4)


class TestCnnAndRnn(unittest.TestCase):
    def test_conv2d_pool_flatten_gradients(self) -> None:
        x = Tensor(
            [[[[0.2, -0.4, 0.7, 0.1],
               [0.5, 0.9, -0.3, 0.6],
               [-0.8, 0.3, 0.4, -0.2],
               [0.1, -0.5, 0.8, 0.2]]]],
            requires_grad=True,
        )
        conv = Conv2D(1, 2, kernel_size=2, stride=1, padding=1, seed=7)
        pool = MaxPool2D(kernel_size=2, stride=2)
        flat = Flatten()

        def fn() -> Tensor:
            h = pool(conv(x).tanh())
            return (flat(h) ** 2).sum()

        _check_grad(self, fn, [x, conv.weight, conv.bias])

    def test_lstm_cell_and_sequence_gradients(self) -> None:
        x = Tensor(
            [[[0.3, -0.5], [0.8, 0.1], [-0.2, 0.6]]],
            requires_grad=True,
        )
        lstm = LSTM(2, 3, seed=5)

        def fn() -> Tensor:
            out, (hn, cn) = lstm(x, return_sequences=True)
            return (out ** 2).sum() + (hn + cn).sum() * 0.5

        _check_grad(self, fn, [x, lstm.cell.w_ih, lstm.cell.w_hh, lstm.cell.bias])

    def test_lstm_cell_single_step(self) -> None:
        cell = LSTMCell(2, 3, seed=1)
        xt = Tensor([[1.0, -1.0], [0.5, 0.2]])
        h, c = cell(xt)
        self.assertEqual(h.shape, (2, 3))
        self.assertEqual(c.shape, (2, 3))

    def test_cnn_forward_shape(self) -> None:
        net = Sequential(
            Conv2D(3, 4, kernel_size=3),
            MaxPool2D(2),
            Flatten(),
        )
        out = net(Tensor.ones((2, 3, 8, 8)))
        self.assertEqual(out.shape, (2, 4 * 3 * 3))
        loss = CrossEntropyLoss()(Tensor([[1.0, 0.0], [0.0, 1.0]]), [0, 1])
        self.assertGreater(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
