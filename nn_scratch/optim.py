"""Optimizers, learning rate schedulers, and gradient clipping utilities."""

from __future__ import annotations

import math
from typing import Iterable, Union

from .scalar import Value
from .tensor import Tensor

Param = Union[Tensor, Value]


class Optimizer:
    """Base optimizer supporting both Tensor and scalar Value parameters."""

    def __init__(self, params: Iterable[Param], lr: float) -> None:
        self.params: list[Param] = list(params)
        self.lr: float = float(lr)

    def zero_grad(self) -> None:
        for p in self.params:
            if isinstance(p, Value):
                p.grad = 0.0
            else:
                p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent with optional momentum, Nesterov, and weight decay."""

    def __init__(
        self,
        params: Iterable[Param],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self._velocities: dict[int, list[float]] = {}

    def step(self) -> None:
        for p in self.params:
            if isinstance(p, Value):
                g = p.grad + self.weight_decay * p.data
                pid = id(p)
                if self.momentum != 0.0:
                    v = self._velocities.get(pid, [0.0])
                    v[0] = self.momentum * v[0] + g
                    self._velocities[pid] = v
                    update = (g + self.momentum * v[0]) if self.nesterov else v[0]
                else:
                    update = g
                p.data -= self.lr * update
                continue

            if p.grad is None:
                continue
            data = p.data
            grad = p.grad
            pid = id(p)
            if self.momentum != 0.0:
                vel = self._velocities.get(pid)
                if vel is None:
                    vel = [0.0] * len(data)
                    self._velocities[pid] = vel
                for i in range(len(data)):
                    g = grad[i] + self.weight_decay * data[i]
                    vel[i] = self.momentum * vel[i] + g
                    upd = (g + self.momentum * vel[i]) if self.nesterov else vel[i]
                    data[i] -= self.lr * upd
            else:
                for i in range(len(data)):
                    g = grad[i] + self.weight_decay * data[i]
                    data[i] -= self.lr * g


class AdamW(Optimizer):
    """AdamW optimizer with decoupled weight decay and bias correction."""

    def __init__(
        self,
        params: Iterable[Param],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t: int = 0
        self._m: dict[int, list[float]] = {}
        self._v: dict[int, list[float]] = {}

    def step(self) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bias_corr1 = 1.0 - b1 ** self.t
        bias_corr2 = 1.0 - b2 ** self.t
        step_size = self.lr / bias_corr1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bias_corr2)

        for p in self.params:
            pid = id(p)
            if isinstance(p, Value):
                m = self._m.setdefault(pid, [0.0])
                v = self._v.setdefault(pid, [0.0])
                if self.weight_decay != 0.0:
                    p.data -= self.lr * self.weight_decay * p.data
                g = p.grad
                m[0] = b1 * m[0] + (1.0 - b1) * g
                v[0] = b2 * v[0] + (1.0 - b2) * g * g
                denom = math.sqrt(v[0]) * inv_sqrt_bc2 + self.eps
                p.data -= step_size * (m[0] / denom)
                continue

            if p.grad is None:
                continue
            data = p.data
            grad = p.grad
            n = len(data)
            m = self._m.get(pid)
            if m is None:
                m = [0.0] * n
                v = [0.0] * n
                self._m[pid] = m
                self._v[pid] = v
            else:
                v = self._v[pid]

            wd_factor = 1.0 - self.lr * self.weight_decay
            one_minus_b1 = 1.0 - b1
            one_minus_b2 = 1.0 - b2
            eps = self.eps

            for i in range(n):
                if self.weight_decay != 0.0:
                    data[i] *= wd_factor
                g = grad[i]
                mi = b1 * m[i] + one_minus_b1 * g
                vi = b2 * v[i] + one_minus_b2 * g * g
                m[i] = mi
                v[i] = vi
                data[i] -= step_size * mi / (math.sqrt(vi) * inv_sqrt_bc2 + eps)


class CosineAnnealingLR:
    """Cosine annealing learning rate schedule."""

    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0) -> None:
        if T_max <= 0:
            raise ValueError("T_max must be positive")
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.base_lr = optimizer.lr
        self.last_epoch = 0

    def step(self) -> float:
        self.last_epoch += 1
        t = min(self.last_epoch, self.T_max)
        cosine = 0.5 * (1.0 + math.cos(math.pi * t / self.T_max))
        lr = self.eta_min + (self.base_lr - self.eta_min) * cosine
        self.optimizer.lr = lr
        return lr


class StepLR:
    """Multiplicative step decay learning rate schedule."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1) -> None:
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.last_epoch = 0

    def step(self) -> float:
        self.last_epoch += 1
        if self.last_epoch % self.step_size == 0:
            self.optimizer.lr *= self.gamma
        return self.optimizer.lr


def clip_grad_norm_(parameters: Iterable[Param], max_norm: float) -> float:
    """Clip global L2 gradient norm across parameters in-place; returns original norm."""
    params = list(parameters)
    sq_sum = 0.0
    for p in params:
        if isinstance(p, Value):
            sq_sum += p.grad * p.grad
        elif p.grad is not None:
            sq_sum += sum(g * g for g in p.grad)

    total_norm = math.sqrt(sq_sum)
    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for p in params:
            if isinstance(p, Value):
                p.grad *= scale
            elif p.grad is not None:
                p.grad = [g * scale for g in p.grad]
    return total_norm
