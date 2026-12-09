"""Optimized scalar reverse-mode automatic differentiation engine."""

from __future__ import annotations

import math
from typing import Callable, Iterable


def _noop() -> None:
    return None


class Value:
    """Scalar node in a dynamic computation graph supporting reverse-mode autograd.

    Uses ``__slots__`` to minimize per-node memory overhead and an iterative
    topological sort during ``backward()`` to avoid Python recursion limits.
    """

    __slots__ = ("data", "grad", "_backward", "_prev", "_op")

    def __init__(
        self,
        data: float,
        _children: tuple[Value, ...] = (),
        _op: str = "",
    ) -> None:
        self.data: float = float(data)
        self.grad: float = 0.0
        self._backward: Callable[[], None] = _noop
        self._prev: tuple[Value, ...] = _children
        self._op: str = _op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"

    @staticmethod
    def _coerce(other: Value | int | float) -> Value:
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other: Value | int | float) -> Value:
        rhs = self._coerce(other)
        out = Value(self.data + rhs.data, (self, rhs), "+")

        def _backward() -> None:
            g = out.grad
            self.grad += g
            rhs.grad += g

        out._backward = _backward
        return out

    def __radd__(self, other: int | float) -> Value:
        return self.__add__(other)

    def __mul__(self, other: Value | int | float) -> Value:
        rhs = self._coerce(other)
        out = Value(self.data * rhs.data, (self, rhs), "*")

        def _backward() -> None:
            g = out.grad
            self.grad += rhs.data * g
            rhs.grad += self.data * g

        out._backward = _backward
        return out

    def __rmul__(self, other: int | float) -> Value:
        return self.__mul__(other)

    def __neg__(self) -> Value:
        out = Value(-self.data, (self,), "neg")

        def _backward() -> None:
            self.grad -= out.grad

        out._backward = _backward
        return out

    def __sub__(self, other: Value | int | float) -> Value:
        return self + (-self._coerce(other))

    def __rsub__(self, other: int | float) -> Value:
        return self._coerce(other) + (-self)

    def __truediv__(self, other: Value | int | float) -> Value:
        return self * (self._coerce(other) ** -1)

    def __rtruediv__(self, other: int | float) -> Value:
        return self._coerce(other) * (self ** -1)

    def __pow__(self, exponent: int | float) -> Value:
        if not isinstance(exponent, (int, float)):
            raise TypeError("Exponent must be an int or float")
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            if exponent == 0:
                return
            self.grad += (exponent * (self.data ** (exponent - 1))) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            if out.data > 0.0:
                self.grad += out.grad

        out._backward = _backward
        return out

    def leaky_relu(self, alpha: float = 0.01) -> Value:
        pos = self.data > 0.0
        out = Value(self.data if pos else alpha * self.data, (self,), "LeakyReLU")

        def _backward() -> None:
            self.grad += (1.0 if pos else alpha) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Value:
        if self.data >= 0.0:
            z = math.exp(-self.data)
            s = 1.0 / (1.0 + z)
        else:
            z = math.exp(self.data)
            s = z / (1.0 + z)
        out = Value(s, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += s * (1.0 - s) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Value:
        clamped = min(max(self.data, -50.0), 50.0)
        e = math.exp(clamped)
        out = Value(e, (self,), "exp")

        def _backward() -> None:
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        val = max(self.data, 1e-12)
        out = Value(math.log(val), (self,), "log")

        def _backward() -> None:
            self.grad += (1.0 / val) * out.grad

        out._backward = _backward
        return out

    @staticmethod
    def dot(
        weights: Iterable[Value],
        inputs: Iterable[Value | float],
        bias: Value | None = None,
    ) -> Value:
        """Fused weighted sum + optional bias creating a single graph node.

        Reduces graph size by ~2N nodes per neuron compared to chained ``+`` and ``*``.
        """
        w_list = list(weights)
        x_list = [x if isinstance(x, Value) else Value(x) for x in inputs]
        if len(w_list) != len(x_list):
            raise ValueError(f"Mismatched lengths in dot: {len(w_list)} vs {len(x_list)}")

        total = bias.data if bias is not None else 0.0
        for w, x in zip(w_list, x_list):
            total += w.data * x.data

        children: tuple[Value, ...] = tuple(w_list + x_list + ([bias] if bias is not None else []))
        out = Value(total, children, "dot")

        def _backward() -> None:
            g = out.grad
            for w, x in zip(w_list, x_list):
                w.grad += x.data * g
                x.grad += w.data * g
            if bias is not None:
                bias.grad += g

        out._backward = _backward
        return out

    def backward(self) -> None:
        """Run reverse-mode autodiff from this node using an iterative post-order DFS."""
        topo: list[Value] = []
        visited: set[int] = set()
        stack: list[tuple[Value, bool]] = [(self, False)]

        while stack:
            node, expanded = stack.pop()
            nid = id(node)
            if expanded:
                topo.append(node)
                continue
            if nid in visited:
                continue
            visited.add(nid)
            stack.append((node, True))
            for child in node._prev:
                if id(child) not in visited:
                    stack.append((child, False))

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
