"""Recurrent layers: packed-gate LSTMCell and multi-step LSTM with BPTT."""

from __future__ import annotations

import math
import random

from .nn import Module
from .tensor import Tensor, _GRAD_ENABLED


class LSTMCell(Module):
    """Single-step LSTM cell with fused 4-gate matrix multiplications."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        rng = random.Random(seed)
        std_x = math.sqrt(1.0 / input_size)
        std_h = math.sqrt(1.0 / hidden_size)

        self.w_ih = Tensor._from_raw(
            [rng.gauss(0.0, std_x) for _ in range(input_size * 4 * hidden_size)],
            (input_size, 4 * hidden_size),
            requires_grad=True,
        )
        self.w_hh = Tensor._from_raw(
            [rng.gauss(0.0, std_h) for _ in range(hidden_size * 4 * hidden_size)],
            (hidden_size, 4 * hidden_size),
            requires_grad=True,
        )
        # Initialize forget-gate bias [H:2H] to 1.0 to preserve long-range gradients
        bias_data = [0.0] * (4 * hidden_size)
        for j in range(hidden_size, 2 * hidden_size):
            bias_data[j] = 1.0
        self.bias = Tensor._from_raw(bias_data, (4 * hidden_size,), requires_grad=True)

    def forward(
        self, x: Tensor, state: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        if len(x.shape) != 2 or x.shape[1] != self.input_size:
            raise ValueError(f"Expected (B, {self.input_size}), got {x.shape}")
        batch_size = x.shape[0]
        h_size = self.hidden_size
        if state is None:
            h_prev = Tensor.zeros((batch_size, h_size))
            c_prev = Tensor.zeros((batch_size, h_size))
        else:
            h_prev, c_prev = state

        gates = (x @ self.w_ih) + (h_prev @ self.w_hh) + self.bias
        i_gate = gates.slice_cols(0, h_size).sigmoid()
        f_gate = gates.slice_cols(h_size, 2 * h_size).sigmoid()
        g_gate = gates.slice_cols(2 * h_size, 3 * h_size).tanh()
        o_gate = gates.slice_cols(3 * h_size, 4 * h_size).sigmoid()

        c_next = f_gate * c_prev + i_gate * g_gate
        h_next = o_gate * c_next.tanh()
        return h_next, c_next


def _slice_time_step(x: Tensor, t: int) -> Tensor:
    """Extract (B, D) slice at step t from a 3D (B, T, D) tensor."""
    b, steps, d = x.shape
    out_data: list[float] = []
    stride_b = steps * d
    t_off = t * d
    for n in range(b):
        base = n * stride_b + t_off
        out_data.extend(x.data[base:base + d])
    req = x.requires_grad and _GRAD_ENABLED
    out = Tensor._from_raw(
        out_data, (b, d), requires_grad=req, _children=(x,), _op=f"step[{t}]"
    )
    if req:

        def _backward() -> None:
            if x.requires_grad and out.grad is not None:
                gx = x._ensure_grad()
                og = out.grad
                for n in range(b):
                    dst = n * stride_b + t_off
                    src = n * d
                    for j in range(d):
                        gx[dst + j] += og[src + j]

        out._backward = _backward
    return out


def _concat_time_steps(steps: list[Tensor]) -> Tensor:
    """Combine list of T tensors of shape (B, D) into (B, T, D)."""
    t_len = len(steps)
    b, d = steps[0].shape
    out_data: list[float] = []
    for n in range(b):
        base = n * d
        for st in steps:
            out_data.extend(st.data[base:base + d])
    req = _GRAD_ENABLED and any(st.requires_grad for st in steps)
    out = Tensor._from_raw(
        out_data,
        (b, t_len, d),
        requires_grad=req,
        _children=tuple(steps),
        _op="stack_time",
    )
    if req:

        def _backward() -> None:
            if out.grad is None:
                return
            og = out.grad
            stride_b = t_len * d
            for t_idx, st in enumerate(steps):
                if st.requires_grad:
                    gs = st._ensure_grad()
                    t_off = t_idx * d
                    for n in range(b):
                        src = n * stride_b + t_off
                        dst = n * d
                        for j in range(d):
                            gs[dst + j] += og[src + j]

        out._backward = _backward
    return out


class LSTM(Module):
    """Multi-step LSTM processing sequences of shape (B, T, input_size)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.cell = LSTMCell(input_size, hidden_size, seed=seed)

    def forward(
        self,
        x: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
        return_sequences: bool = True,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        if len(x.shape) != 3:
            raise ValueError(f"LSTM expects 3D input (B, T, D), got {x.shape}")
        b, t_len, _ = x.shape
        h, c = (
            (Tensor.zeros((b, self.cell.hidden_size)), Tensor.zeros((b, self.cell.hidden_size)))
            if state is None
            else state
        )
        outputs: list[Tensor] = []
        for t in range(t_len):
            xt = _slice_time_step(x, t)
            h, c = self.cell(xt, (h, c))
            if return_sequences:
                outputs.append(h)
        out = _concat_time_steps(outputs) if return_sequences else h
        return out, (h, c)
