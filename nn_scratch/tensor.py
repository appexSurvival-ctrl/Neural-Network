"""Optimized pure-Python Tensor and reverse-mode autograd engine."""

from __future__ import annotations

from contextlib import contextmanager
import math
from operator import add, mul, sub, truediv
from typing import Iterable, Iterator, Sequence

from .accel import matmul_dispatch

_GRAD_ENABLED = True


def _prod(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def _infer_shape_and_flatten(data: object) -> tuple[tuple[int, ...], list[float]]:
    if isinstance(data, (int, float)):
        return (), [float(data)]
    if not isinstance(data, (list, tuple)):
        raise TypeError(f"Unsupported tensor data type: {type(data).__name__}")
    if len(data) == 0:
        return (0,), []
    if isinstance(data[0], (list, tuple)):
        first_shape, _ = _infer_shape_and_flatten(data[0])
        flat: list[float] = []
        for item in data:
            sub_shape, sub_flat = _infer_shape_and_flatten(item)
            if sub_shape != first_shape:
                raise ValueError(f"Ragged nested sequence: expected {first_shape}, got {sub_shape}")
            flat.extend(sub_flat)
        return (len(data),) + first_shape, flat
    return (len(data),), [float(x) for x in data]


def _broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    ndim = max(len(a), len(b))
    pa = (1,) * (ndim - len(a)) + a
    pb = (1,) * (ndim - len(b)) + b
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Shapes {a} and {b} are not broadcastable")
    return tuple(out)


def _expand_to_shape(data: list[float], src: tuple[int, ...], dst: tuple[int, ...]) -> list[float]:
    if src == dst:
        return data
    if src == ():
        return [data[0]] * _prod(dst)
    if len(dst) == 2:
        rows, cols = dst
        if src == (cols,) or src == (1, cols):
            return data * rows
        if src == (rows, 1):
            return [v for v in data for _ in range(cols)]

    # General N-D broadcast via coordinate strides
    ndim = len(dst)
    psrc = (1,) * (ndim - len(src)) + src
    strides = [0] * ndim
    stride = 1
    for i in range(ndim - 1, -1, -1):
        if psrc[i] != 1:
            strides[i] = stride
        stride *= psrc[i]

    total = _prod(dst)
    out = [0.0] * total
    for flat_idx in range(total):
        rem = flat_idx
        src_idx = 0
        for dim_idx in range(ndim - 1, -1, -1):
            coord = rem % dst[dim_idx]
            rem //= dst[dim_idx]
            src_idx += coord * strides[dim_idx]
        out[flat_idx] = data[src_idx]
    return out


def _accumulate_unbroadcast(
    grad_dst: list[float],
    src_shape: tuple[int, ...],
    grad_out: list[float],
    out_shape: tuple[int, ...],
) -> None:
    if src_shape == out_shape:
        for i in range(len(grad_dst)):
            grad_dst[i] += grad_out[i]
        return
    if src_shape == ():
        grad_dst[0] += sum(grad_out)
        return
    if len(out_shape) == 2:
        rows, cols = out_shape
        if src_shape == (cols,) or src_shape == (1, cols):
            for c in range(cols):
                grad_dst[c] += sum(grad_out[c::cols])
            return
        if src_shape == (rows, 1):
            for r in range(rows):
                start = r * cols
                grad_dst[r] += sum(grad_out[start:start + cols])
            return

    ndim = len(out_shape)
    psrc = (1,) * (ndim - len(src_shape)) + src_shape
    strides = [0] * ndim
    stride = 1
    for i in range(ndim - 1, -1, -1):
        if psrc[i] != 1:
            strides[i] = stride
        stride *= psrc[i]

    for flat_idx, g in enumerate(grad_out):
        rem = flat_idx
        src_idx = 0
        for dim_idx in range(ndim - 1, -1, -1):
            coord = rem % out_shape[dim_idx]
            rem //= out_shape[dim_idx]
            src_idx += coord * strides[dim_idx]
        grad_dst[src_idx] += g


def _matmul_raw(a: list[float], m: int, k: int, b: list[float], n: int) -> list[float]:
    """Cache-friendly GEMM delegating to native FFI when present, else CPython map(mul)."""
    return matmul_dispatch(a, m, k, b, n)


def _transpose_2d_raw(data: list[float], rows: int, cols: int) -> list[float]:
    out: list[float] = []
    for c in range(cols):
        out.extend(data[c::cols])
    return out


@contextmanager
def no_grad() -> Iterator[None]:
    """Disable autograd graph construction within the context."""
    global _GRAD_ENABLED
    prev = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = prev


class Tensor:
    """N-dimensional pure-Python tensor with reverse-mode automatic differentiation."""

    __slots__ = ("data", "grad", "shape", "requires_grad", "_backward", "_prev", "_op")

    def __init__(
        self,
        data: object,
        requires_grad: bool = False,
        _shape: tuple[int, ...] | None = None,
        _flat: list[float] | None = None,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        if _shape is not None and _flat is not None:
            self.shape = _shape
            self.data = _flat
        elif isinstance(data, Tensor):
            self.shape = data.shape
            self.data = list(data.data)
        else:
            self.shape, self.data = _infer_shape_and_flatten(data)

        self.requires_grad: bool = _GRAD_ENABLED and (
            bool(requires_grad) or any(c.requires_grad for c in _children)
        )
        self.grad: list[float] | None = None
        self._backward = lambda: None
        self._prev: tuple[Tensor, ...] = _children if self.requires_grad else ()
        self._op: str = _op

    @classmethod
    def _from_raw(
        cls,
        flat: list[float],
        shape: tuple[int, ...],
        requires_grad: bool = False,
        _children: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> Tensor:
        return cls(
            None,
            requires_grad=requires_grad,
            _shape=shape,
            _flat=flat,
            _children=_children,
            _op=_op,
        )

    @classmethod
    def zeros(cls, shape: tuple[int, ...], requires_grad: bool = False) -> Tensor:
        return cls._from_raw([0.0] * _prod(shape), shape, requires_grad=requires_grad)

    @classmethod
    def ones(cls, shape: tuple[int, ...], requires_grad: bool = False) -> Tensor:
        return cls._from_raw([1.0] * _prod(shape), shape, requires_grad=requires_grad)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return len(self.data)

    def _ensure_grad(self) -> list[float]:
        if self.grad is None:
            self.grad = [0.0] * len(self.data)
        return self.grad

    def zero_grad(self) -> None:
        if self.grad is not None:
            self.grad = [0.0] * len(self.data)

    def item(self) -> float:
        if len(self.data) != 1:
            raise ValueError(f"item() requires 1 element, got shape {self.shape}")
        return self.data[0]

    def tolist(self) -> object:
        if self.shape == ():
            return self.data[0]

        def _build(offset: int, dims: tuple[int, ...]) -> tuple[object, int]:
            if len(dims) == 1:
                n = dims[0]
                return self.data[offset:offset + n], offset + n
            res = []
            cur = offset
            for _ in range(dims[0]):
                sub, cur = _build(cur, dims[1:])
                res.append(sub)
            return res, cur

        nested, _ = _build(0, self.shape)
        return nested

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    @staticmethod
    def _coerce(other: Tensor | int | float | list) -> Tensor:
        return other if isinstance(other, Tensor) else Tensor(other)

    def reshape(self, *shape: int) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if -1 in shape:
            known = 1
            neg_idx = -1
            for i, d in enumerate(shape):
                if d == -1:
                    if neg_idx != -1:
                        raise ValueError("Only one -1 dimension allowed in reshape")
                    neg_idx = i
                else:
                    known *= d
            inferred = len(self.data) // known
            shape = tuple(inferred if i == neg_idx else d for i, d in enumerate(shape))
        if _prod(shape) != len(self.data):
            raise ValueError(f"Cannot reshape {self.shape} into {shape}")
        out = Tensor._from_raw(
            list(self.data),
            shape,
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="reshape",
        )
        if out.requires_grad:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    for i in range(len(g)):
                        g[i] += out.grad[i]

            out._backward = _backward
        return out

    @property
    def T(self) -> Tensor:
        if len(self.shape) != 2:
            raise ValueError(f"T requires 2D tensor, got {self.shape}")
        rows, cols = self.shape
        out_data = _transpose_2d_raw(self.data, rows, cols)
        out = Tensor._from_raw(
            out_data,
            (cols, rows),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="T",
        )
        if out.requires_grad:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    tg = _transpose_2d_raw(out.grad, cols, rows)
                    for i in range(len(g)):
                        g[i] += tg[i]

            out._backward = _backward
        return out

    def slice_cols(self, start: int, end: int) -> Tensor:
        """Slice columns [start:end] from a 2D tensor with exact autograd."""
        if len(self.shape) != 2:
            raise ValueError(f"slice_cols requires 2D tensor, got {self.shape}")
        rows, cols = self.shape
        if not (0 <= start <= end <= cols):
            raise ValueError(f"Invalid column slice [{start}:{end}] for width {cols}")
        width = end - start
        out_data: list[float] = []
        for r in range(rows):
            base = r * cols
            out_data.extend(self.data[base + start:base + end])
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            (rows, width),
            requires_grad=req,
            _children=(self,),
            _op=f"slice[{start}:{end}]",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    og = out.grad
                    for r in range(rows):
                        dst = r * cols + start
                        src = r * width
                        for c in range(width):
                            g[dst + c] += og[src + c]

            out._backward = _backward
        return out

    def _binary_op(
        self,
        other: Tensor | int | float | list,
        op_name: str,
        fn,
    ) -> Tensor:
        rhs = self._coerce(other)
        out_shape = _broadcast_shapes(self.shape, rhs.shape)
        a_exp = _expand_to_shape(self.data, self.shape, out_shape)
        b_exp = _expand_to_shape(rhs.data, rhs.shape, out_shape)
        out_data = list(map(fn, a_exp, b_exp))
        req = (self.requires_grad or rhs.requires_grad) and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            out_shape,
            requires_grad=req,
            _children=(self, rhs),
            _op=op_name,
        )
        if req:

            def _backward() -> None:
                if out.grad is None:
                    return
                og = out.grad
                if op_name == "+":
                    if self.requires_grad:
                        _accumulate_unbroadcast(self._ensure_grad(), self.shape, og, out_shape)
                    if rhs.requires_grad:
                        _accumulate_unbroadcast(rhs._ensure_grad(), rhs.shape, og, out_shape)
                elif op_name == "-":
                    if self.requires_grad:
                        _accumulate_unbroadcast(self._ensure_grad(), self.shape, og, out_shape)
                    if rhs.requires_grad:
                        neg_og = [-v for v in og]
                        _accumulate_unbroadcast(rhs._ensure_grad(), rhs.shape, neg_og, out_shape)
                elif op_name == "*":
                    if self.requires_grad:
                        ga = list(map(mul, og, b_exp))
                        _accumulate_unbroadcast(self._ensure_grad(), self.shape, ga, out_shape)
                    if rhs.requires_grad:
                        gb = list(map(mul, og, a_exp))
                        _accumulate_unbroadcast(rhs._ensure_grad(), rhs.shape, gb, out_shape)
                elif op_name == "/":
                    if self.requires_grad:
                        ga = [g / bv for g, bv in zip(og, b_exp)]
                        _accumulate_unbroadcast(self._ensure_grad(), self.shape, ga, out_shape)
                    if rhs.requires_grad:
                        gb = [-g * av / (bv * bv) for g, av, bv in zip(og, a_exp, b_exp)]
                        _accumulate_unbroadcast(rhs._ensure_grad(), rhs.shape, gb, out_shape)

            out._backward = _backward
        return out

    def __add__(self, other: Tensor | int | float | list) -> Tensor:
        return self._binary_op(other, "+", add)

    def __radd__(self, other: int | float | list) -> Tensor:
        return self._coerce(other)._binary_op(self, "+", add)

    def __sub__(self, other: Tensor | int | float | list) -> Tensor:
        return self._binary_op(other, "-", sub)

    def __rsub__(self, other: int | float | list) -> Tensor:
        return self._coerce(other)._binary_op(self, "-", sub)

    def __mul__(self, other: Tensor | int | float | list) -> Tensor:
        return self._binary_op(other, "*", mul)

    def __rmul__(self, other: int | float | list) -> Tensor:
        return self._coerce(other)._binary_op(self, "*", mul)

    def __truediv__(self, other: Tensor | int | float | list) -> Tensor:
        return self._binary_op(other, "/", truediv)

    def __rtruediv__(self, other: int | float | list) -> Tensor:
        return self._coerce(other)._binary_op(self, "/", truediv)

    def __neg__(self) -> Tensor:
        out_data = [-v for v in self.data]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="neg",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    for i, gv in enumerate(out.grad):
                        g[i] -= gv

            out._backward = _backward
        return out

    def __pow__(self, exponent: int | float) -> Tensor:
        if not isinstance(exponent, (int, float)):
            raise TypeError("Exponent must be int or float")
        out_data = [v ** exponent for v in self.data]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op=f"**{exponent}",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None and exponent != 0:
                    g = self._ensure_grad()
                    for i, (v, gv) in enumerate(zip(self.data, out.grad)):
                        g[i] += exponent * (v ** (exponent - 1)) * gv

            out._backward = _backward
        return out

    def __matmul__(self, other: Tensor) -> Tensor:
        rhs = self._coerce(other)
        if len(self.shape) != 2 or len(rhs.shape) != 2:
            raise ValueError(f"matmul requires 2D tensors, got {self.shape} and {rhs.shape}")
        m, k = self.shape
        k2, n = rhs.shape
        if k != k2:
            raise ValueError(f"Incompatible shapes for matmul: {self.shape} @ {rhs.shape}")

        out_data = _matmul_raw(self.data, m, k, rhs.data, n)
        req = (self.requires_grad or rhs.requires_grad) and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            (m, n),
            requires_grad=req,
            _children=(self, rhs),
            _op="@",
        )
        if req:

            def _backward() -> None:
                if out.grad is None:
                    return
                og = out.grad
                if self.requires_grad:
                    b_t = _transpose_2d_raw(rhs.data, k, n)
                    da = _matmul_raw(og, m, n, b_t, k)
                    ga = self._ensure_grad()
                    for i in range(len(ga)):
                        ga[i] += da[i]
                if rhs.requires_grad:
                    a_t = _transpose_2d_raw(self.data, m, k)
                    db = _matmul_raw(a_t, k, m, og, n)
                    gb = rhs._ensure_grad()
                    for i in range(len(gb)):
                        gb[i] += db[i]

            out._backward = _backward
        return out

    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        req = self.requires_grad and _GRAD_ENABLED
        if axis is None:
            total = sum(self.data)
            out_shape = (1,) * len(self.shape) if keepdims and self.shape else ()
            out = Tensor._from_raw(
                [total],
                out_shape,
                requires_grad=req,
                _children=(self,),
                _op="sum",
            )
            if req:

                def _backward() -> None:
                    if self.requires_grad and out.grad is not None:
                        g = self._ensure_grad()
                        gv = out.grad[0]
                        for i in range(len(g)):
                            g[i] += gv

                out._backward = _backward
            return out

        if len(self.shape) != 2:
            raise ValueError("Axis sum currently supports 2D tensors")
        if axis < 0:
            axis += 2
        rows, cols = self.shape
        if axis == 0:
            out_data = [sum(self.data[c::cols]) for c in range(cols)]
            out_shape = (1, cols) if keepdims else (cols,)
        elif axis == 1:
            out_data = [sum(self.data[r * cols:(r + 1) * cols]) for r in range(rows)]
            out_shape = (rows, 1) if keepdims else (rows,)
        else:
            raise ValueError(f"Invalid axis {axis} for 2D tensor")

        out = Tensor._from_raw(
            out_data,
            out_shape,
            requires_grad=req,
            _children=(self,),
            _op=f"sum(axis={axis})",
        )
        if req:
            kept_shape = (1, cols) if axis == 0 else (rows, 1)

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    expanded = _expand_to_shape(out.grad, kept_shape, self.shape)
                    g = self._ensure_grad()
                    for i in range(len(g)):
                        g[i] += expanded[i]

            out._backward = _backward
        return out

    def mean(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        if axis is None:
            return self.sum() / len(self.data)
        if axis < 0:
            axis += len(self.shape)
        return self.sum(axis=axis, keepdims=keepdims) / self.shape[axis]

    def relu(self) -> Tensor:
        out_data = [v if v > 0.0 else 0.0 for v in self.data]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="ReLU",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    for i, (ov, gv) in enumerate(zip(out_data, out.grad)):
                        if ov > 0.0:
                            g[i] += gv

            out._backward = _backward
        return out

    def leaky_relu(self, alpha: float = 0.01) -> Tensor:
        out_data = [v if v > 0.0 else alpha * v for v in self.data]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="LeakyReLU",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    for i, (v, gv) in enumerate(zip(self.data, out.grad)):
                        g[i] += gv if v > 0.0 else alpha * gv

            out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        out_data = [math.tanh(v) for v in self.data]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="tanh",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    for i, (tv, gv) in enumerate(zip(out_data, out.grad)):
                        g[i] += (1.0 - tv * tv) * gv

            out._backward = _backward
        return out

    def sigmoid(self) -> Tensor:
        out_data = [
            1.0 / (1.0 + math.exp(-v)) if v >= 0.0 else math.exp(v) / (1.0 + math.exp(v))
            for v in self.data
        ]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="sigmoid",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    for i, (sv, gv) in enumerate(zip(out_data, out.grad)):
                        g[i] += sv * (1.0 - sv) * gv

            out._backward = _backward
        return out

    def gelu(self) -> Tensor:
        """Exact Gaussian Error Linear Unit: 0.5 * x * (1 + erf(x / sqrt(2)))."""
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        erfs = [math.erf(v * inv_sqrt2) for v in self.data]
        out_data = [0.5 * v * (1.0 + e) for v, e in zip(self.data, erfs)]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="GELU",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    for i, (v, e, gv) in enumerate(zip(self.data, erfs, out.grad)):
                        pdf = math.exp(-0.5 * v * v) * inv_sqrt2pi
                        cdf = 0.5 * (1.0 + e)
                        g[i] += (cdf + v * pdf) * gv

            out._backward = _backward
        return out

    def log_softmax(self) -> Tensor:
        """Numerically stable log-softmax along the last axis for 1D or 2D tensors."""
        if len(self.shape) == 1:
            n = self.shape[0]
            m = max(self.data)
            shifted = [v - m for v in self.data]
            lse = math.log(sum(math.exp(s) for s in shifted))
            out_data = [s - lse for s in shifted]
            rows, cols = 1, n
        elif len(self.shape) == 2:
            rows, cols = self.shape
            out_data = [0.0] * (rows * cols)
            for r in range(rows):
                start = r * cols
                row = self.data[start:start + cols]
                m = max(row)
                shifted = [v - m for v in row]
                lse = math.log(sum(math.exp(s) for s in shifted))
                for c in range(cols):
                    out_data[start + c] = shifted[c] - lse
        else:
            raise ValueError(f"log_softmax supports 1D/2D tensors, got {self.shape}")

        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="log_softmax",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    g = self._ensure_grad()
                    og = out.grad
                    for r in range(rows):
                        start = r * cols
                        row_og = og[start:start + cols]
                        sum_og = sum(row_og)
                        for c in range(cols):
                            idx = start + c
                            g[idx] += row_og[c] - math.exp(out_data[idx]) * sum_og

            out._backward = _backward
        return out

    def softmax(self) -> Tensor:
        lsm = self.log_softmax()
        out_data = [math.exp(v) for v in lsm.data]
        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(lsm,),
            _op="softmax",
        )
        if req:

            def _backward() -> None:
                if lsm.requires_grad and out.grad is not None:
                    lg = lsm._ensure_grad()
                    for i, (sv, gv) in enumerate(zip(out_data, out.grad)):
                        lg[i] += sv * gv

            out._backward = _backward
        return out

    def l2_normalize(self, eps: float = 1e-8) -> Tensor:
        """L2-normalize vectors along the last axis for 1D (D,) or 2D (B, D) tensors."""
        if len(self.shape) == 1:
            rows, cols = 1, self.shape[0]
        elif len(self.shape) == 2:
            rows, cols = self.shape
        else:
            raise ValueError(f"l2_normalize expects 1D or 2D tensor, got {self.shape}")

        out_data = [0.0] * (rows * cols)
        inv_norms = [0.0] * rows
        for r in range(rows):
            start = r * cols
            row = self.data[start:start + cols]
            norm = math.sqrt(sum(v * v for v in row) + eps)
            inv_n = 1.0 / norm
            inv_norms[r] = inv_n
            for c in range(cols):
                out_data[start + c] = row[c] * inv_n

        req = self.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            self.shape,
            requires_grad=req,
            _children=(self,),
            _op="l2_norm",
        )
        if req:

            def _backward() -> None:
                if self.requires_grad and out.grad is not None:
                    gx = self._ensure_grad()
                    og = out.grad
                    for r in range(rows):
                        start = r * cols
                        inv_n = inv_norms[r]
                        dot_gy = sum(
                            og[start + c] * out_data[start + c] for c in range(cols)
                        )
                        for c in range(cols):
                            idx = start + c
                            gx[idx] += inv_n * (og[idx] - out_data[idx] * dot_gy)

            out._backward = _backward
        return out

    def argmax(self, axis: int = -1) -> list[int] | int:
        if len(self.shape) == 1:
            return max(range(self.shape[0]), key=lambda i: self.data[i])
        if len(self.shape) == 2 and axis in (-1, 1):
            rows, cols = self.shape
            preds: list[int] = []
            for r in range(rows):
                start = r * cols
                row = self.data[start:start + cols]
                preds.append(max(range(cols), key=lambda c: row[c]))
            return preds
        raise ValueError(f"Unsupported argmax shape {self.shape} axis={axis}")

    def backward(self, gradient: list[float] | None = None) -> None:
        """Compute reverse-mode gradients using an iterative topological sort."""
        if not self.requires_grad:
            raise RuntimeError("Called backward() on a Tensor with requires_grad=False")
        if gradient is None:
            if len(self.data) != 1:
                raise RuntimeError("gradient must be specified for non-scalar Tensor")
            self.grad = [1.0]
        else:
            self.grad = list(gradient)

        topo: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]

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
                if child.requires_grad and id(child) not in visited:
                    stack.append((child, False))

        for node in reversed(topo):
            node._backward()


def stack_tensors(tensors: Iterable[Tensor]) -> Tensor:
    """Stack 1D tensors into a 2D batch tensor."""
    items = list(tensors)
    if not items:
        raise ValueError("Cannot stack empty sequence")
    return Tensor([t.tolist() for t in items])
