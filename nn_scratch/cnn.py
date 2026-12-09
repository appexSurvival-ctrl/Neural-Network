"""Optimized pure-Python Convolutional Neural Network layers (im2col GEMM)."""

from __future__ import annotations

import math
import random

from .nn import Module
from .tensor import Tensor, _GRAD_ENABLED, _matmul_raw, _transpose_2d_raw


class Flatten(Module):
    """Flatten N-D tensor (B, ...) into 2D (B, -1)."""

    def forward(self, x: Tensor) -> Tensor:
        if len(x.shape) < 2:
            raise ValueError(f"Flatten expects at least 2D tensor, got {x.shape}")
        return x.reshape(x.shape[0], -1)


class Conv2D(Module):
    """2D Convolution implemented via im2col + C-accelerated map(mul) GEMM."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * kernel_size * kernel_size
        std = math.sqrt(2.0 / fan_in)
        rng = random.Random(seed)
        # Stored as (out_channels, in_channels * k * k) for direct matmul
        w_data = [rng.gauss(0.0, std) for _ in range(out_channels * fan_in)]
        self.weight = Tensor._from_raw(
            w_data, (out_channels, fan_in), requires_grad=True
        )
        self.bias = Tensor.zeros((out_channels,), requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if len(x.shape) != 4:
            raise ValueError(f"Conv2D expects 4D input (B, C, H, W), got {x.shape}")
        b, c_in, h, w = x.shape
        if c_in != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {c_in}")

        k = self.kernel_size
        s = self.stride
        p = self.padding
        h_out = (h + 2 * p - k) // s + 1
        w_out = (w + 2 * p - k) // s + 1
        if h_out <= 0 or w_out <= 0:
            raise ValueError(f"Invalid output spatial size ({h_out}, {w_out})")

        patch_dim = c_in * k * k
        num_patches = b * h_out * w_out

        # im2col: (B * H_out * W_out, C_in * k * k)
        col = [0.0] * (num_patches * patch_dim)
        x_data = x.data
        hw = h * w
        chw = c_in * hw

        row_idx = 0
        for n in range(b):
            n_off = n * chw
            for oh in range(h_out):
                ih0 = oh * s - p
                for ow in range(w_out):
                    iw0 = ow * s - p
                    dst_base = row_idx * patch_dim
                    col_pos = 0
                    for c in range(c_in):
                        c_off = n_off + c * hw
                        for kh in range(k):
                            ih = ih0 + kh
                            if 0 <= ih < h:
                                row_off = c_off + ih * w
                                for kw in range(k):
                                    iw = iw0 + kw
                                    if 0 <= iw < w:
                                        col[dst_base + col_pos] = x_data[row_off + iw]
                                    col_pos += 1
                            else:
                                col_pos += k
                    row_idx += 1

        # Matmul: (num_patches, patch_dim) @ (patch_dim, out_channels)
        w_t = _transpose_2d_raw(self.weight.data, self.out_channels, patch_dim)
        gemm = _matmul_raw(col, num_patches, patch_dim, w_t, self.out_channels)

        # Reorder (B, H_out, W_out, C_out) -> (B, C_out, H_out, W_out) + bias
        spatial_out = h_out * w_out
        out_data = [0.0] * (b * self.out_channels * spatial_out)
        b_data = self.bias.data if self.bias is not None else None
        for n in range(b):
            for oh in range(h_out):
                for ow in range(w_out):
                    src_base = ((n * h_out + oh) * w_out + ow) * self.out_channels
                    sp = oh * w_out + ow
                    for oc in range(self.out_channels):
                        val = gemm[src_base + oc]
                        if b_data is not None:
                            val += b_data[oc]
                        out_data[(n * self.out_channels + oc) * spatial_out + sp] = val

        children = [x, self.weight]
        if self.bias is not None:
            children.append(self.bias)
        req = _GRAD_ENABLED and any(ch.requires_grad for ch in children)
        out = Tensor._from_raw(
            out_data,
            (b, self.out_channels, h_out, w_out),
            requires_grad=req,
            _children=tuple(children),
            _op="Conv2D",
        )

        if req:

            def _backward() -> None:
                if out.grad is None:
                    return
                og = out.grad
                # Reorder og (B, C_out, H_out, W_out) -> d_gemm (num_patches, C_out)
                d_gemm = [0.0] * (num_patches * self.out_channels)
                for n in range(b):
                    for oh in range(h_out):
                        for ow in range(w_out):
                            dst_base = ((n * h_out + oh) * w_out + ow) * self.out_channels
                            sp = oh * w_out + ow
                            for oc in range(self.out_channels):
                                d_gemm[dst_base + oc] = og[
                                    (n * self.out_channels + oc) * spatial_out + sp
                                ]

                if self.bias is not None and self.bias.requires_grad:
                    gb = self.bias._ensure_grad()
                    for oc in range(self.out_channels):
                        gb[oc] += sum(d_gemm[oc::self.out_channels])

                if self.weight.requires_grad:
                    d_gemm_t = _transpose_2d_raw(d_gemm, num_patches, self.out_channels)
                    dw = _matmul_raw(d_gemm_t, self.out_channels, num_patches, col, patch_dim)
                    gw = self.weight._ensure_grad()
                    for i in range(len(gw)):
                        gw[i] += dw[i]

                if x.requires_grad:
                    d_col = _matmul_raw(
                        d_gemm, num_patches, self.out_channels, self.weight.data, patch_dim
                    )
                    gx = x._ensure_grad()
                    r_idx = 0
                    for n in range(b):
                        n_off = n * chw
                        for oh in range(h_out):
                            ih0 = oh * s - p
                            for ow in range(w_out):
                                iw0 = ow * s - p
                                src_base = r_idx * patch_dim
                                col_pos = 0
                                for c in range(c_in):
                                    c_off = n_off + c * hw
                                    for kh in range(k):
                                        ih = ih0 + kh
                                        if 0 <= ih < h:
                                            row_off = c_off + ih * w
                                            for kw in range(k):
                                                iw = iw0 + kw
                                                if 0 <= iw < w:
                                                    gx[row_off + iw] += d_col[src_base + col_pos]
                                                col_pos += 1
                                        else:
                                            col_pos += k
                                r_idx += 1

            out._backward = _backward
        return out


class MaxPool2D(Module):
    """2D Max Pooling layer with exact argmax gradient routing."""

    def __init__(self, kernel_size: int = 2, stride: int | None = None) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride

    def forward(self, x: Tensor) -> Tensor:
        if len(x.shape) != 4:
            raise ValueError(f"MaxPool2D expects 4D input (B, C, H, W), got {x.shape}")
        b, c, h, w = x.shape
        k = self.kernel_size
        s = self.stride
        h_out = (h - k) // s + 1
        w_out = (w - k) // s + 1
        if h_out <= 0 or w_out <= 0:
            raise ValueError(f"Invalid pooled size ({h_out}, {w_out})")

        total_out = b * c * h_out * w_out
        out_data = [0.0] * total_out
        argmax_idx = [0] * total_out
        x_data = x.data
        hw = h * w
        chw = c * hw
        out_idx = 0

        for n in range(b):
            n_off = n * chw
            for ch in range(c):
                c_off = n_off + ch * hw
                for oh in range(h_out):
                    ih0 = oh * s
                    for ow in range(w_out):
                        iw0 = ow * s
                        best_val = -math.inf
                        best_pos = 0
                        for kh in range(k):
                            row_off = c_off + (ih0 + kh) * w
                            for kw in range(k):
                                pos = row_off + iw0 + kw
                                val = x_data[pos]
                                if val > best_val:
                                    best_val = val
                                    best_pos = pos
                        out_data[out_idx] = best_val
                        argmax_idx[out_idx] = best_pos
                        out_idx += 1

        req = x.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            (b, c, h_out, w_out),
            requires_grad=req,
            _children=(x,),
            _op="MaxPool2D",
        )
        if req:

            def _backward() -> None:
                if x.requires_grad and out.grad is not None:
                    gx = x._ensure_grad()
                    for pos, gv in zip(argmax_idx, out.grad):
                        gx[pos] += gv

            out._backward = _backward
        return out
