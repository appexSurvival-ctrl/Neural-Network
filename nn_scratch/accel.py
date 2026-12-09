"""Acceleration backend: optional Rust/C FFI, NumPy BLAS, and pure-Python fallback."""

from __future__ import annotations

import ctypes
from operator import mul
from pathlib import Path
from typing import Callable

try:
    import numpy as _np
except ImportError:
    _np = None  # type: ignore[assignment]

_LIB_NAMES = ("neural_net_rs.dll", "libneural_net_rs.so", "libneural_net_rs.dylib")


def _locate_native_lib() -> Path | None:
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "languages" / "rust" / "target" / "release",
        root / "languages" / "rust" / "target" / "debug",
        root,
    ]
    for folder in candidates:
        for name in _LIB_NAMES:
            p = folder / name
            if p.exists():
                return p
    return None


def _load_c_matmul() -> Callable[[list[float], int, int, list[float], int], list[float]] | None:
    lib_path = _locate_native_lib()
    if lib_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.nn_matmul_f64
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = None

        def _native_matmul(a: list[float], m: int, k: int, b: list[float], n: int) -> list[float]:
            a_arr = (ctypes.c_double * len(a))(*a)
            b_arr = (ctypes.c_double * len(b))(*b)
            out_arr = (ctypes.c_double * (m * n))()
            fn(a_arr, m, k, b_arr, n, out_arr)
            return list(out_arr)

        return _native_matmul
    except (OSError, AttributeError):
        return None


_NATIVE_MATMUL = _load_c_matmul()


def python_matmul(a: list[float], m: int, k: int, b: list[float], n: int) -> list[float]:
    """Optimized CPython GEMM using C-level map(mul, ...)."""
    b_cols = [b[j::n] for j in range(n)]
    out = [0.0] * (m * n)
    for i in range(m):
        a_row = a[i * k:(i + 1) * k]
        base = i * n
        for j in range(n):
            out[base + j] = sum(map(mul, a_row, b_cols[j]))
    return out


def matmul_dispatch(a: list[float], m: int, k: int, b: list[float], n: int) -> list[float]:
    """Use compiled Rust FFI or NumPy BLAS when available, else pure-Python C-map GEMM."""
    if _NATIVE_MATMUL is not None and m * k * n >= 2048:
        return _NATIVE_MATMUL(a, m, k, b, n)
    if _np is not None and m * k * n >= 512:
        a_mat = _np.array(a, dtype=_np.float64).reshape(m, k)
        b_mat = _np.array(b, dtype=_np.float64).reshape(k, n)
        return (a_mat @ b_mat).ravel().tolist()
    return python_matmul(a, m, k, b, n)


def im2col_fast(
    x_data: list[float], b: int, c_in: int, h: int, w: int, k: int, s: int, p: int
) -> tuple[list[float], int, int]:
    """Fast im2col returning (col_flat, h_out, w_out) using NumPy when installed."""
    h_out = (h + 2 * p - k) // s + 1
    w_out = (w + 2 * p - k) // s + 1
    if _np is not None:
        arr = _np.array(x_data, dtype=_np.float64).reshape(b, c_in, h, w)
        if p > 0:
            arr = _np.pad(arr, ((0, 0), (0, 0), (p, p), (p, p)))
        col = _np.empty((b, c_in, k, k, h_out, w_out), dtype=_np.float64)
        for kh in range(k):
            kh_end = kh + s * h_out
            for kw in range(k):
                kw_end = kw + s * w_out
                col[:, :, kh, kw, :, :] = arr[:, :, kh:kh_end:s, kw:kw_end:s]
        # (B, H_out, W_out, C_in, k, k) -> (B * H_out * W_out, C_in * k * k)
        col_2d = col.transpose(0, 4, 5, 1, 2, 3).reshape(b * h_out * w_out, c_in * k * k)
        return col_2d.ravel().tolist(), h_out, w_out

    patch_dim = c_in * k * k
    num_patches = b * h_out * w_out
    col_list = [0.0] * (num_patches * patch_dim)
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
                                    col_list[dst_base + col_pos] = x_data[row_off + iw]
                                col_pos += 1
                        else:
                            col_pos += k
                row_idx += 1
    return col_list, h_out, w_out


def col2im_fast(
    d_col: list[float], b: int, c_in: int, h: int, w: int, k: int, s: int, p: int,
    h_out: int, w_out: int,
) -> list[float]:
    """Fast col2im returning dx flat list using NumPy when installed."""
    if _np is not None:
        col_6d = (
            _np.array(d_col, dtype=_np.float64)
            .reshape(b, h_out, w_out, c_in, k, k)
            .transpose(0, 3, 4, 5, 1, 2)
        )
        dx_pad = _np.zeros((b, c_in, h + 2 * p, w + 2 * p), dtype=_np.float64)
        for kh in range(k):
            kh_end = kh + s * h_out
            for kw in range(k):
                kw_end = kw + s * w_out
                dx_pad[:, :, kh:kh_end:s, kw:kw_end:s] += col_6d[:, :, kh, kw, :, :]
        if p > 0:
            dx_pad = dx_pad[:, :, p:p + h, p:p + w]
        return dx_pad.ravel().tolist()

    patch_dim = c_in * k * k
    hw = h * w
    chw = c_in * hw
    gx = [0.0] * (b * chw)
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
    return gx


def gemm_to_nchw(
    gemm: list[float], b: int, h_out: int, w_out: int, c_out: int, bias: list[float] | None
) -> list[float]:
    """Reorder (B, H_out, W_out, C_out) -> (B, C_out, H_out, W_out) + optional bias."""
    if _np is not None:
        arr = _np.array(gemm, dtype=_np.float64).reshape(b, h_out, w_out, c_out)
        if bias is not None:
            arr = arr + _np.array(bias, dtype=_np.float64).reshape(1, 1, 1, c_out)
        return arr.transpose(0, 3, 1, 2).ravel().tolist()

    spatial = h_out * w_out
    out = [0.0] * (b * c_out * spatial)
    for n in range(b):
        for oh in range(h_out):
            for ow in range(w_out):
                src = ((n * h_out + oh) * w_out + ow) * c_out
                sp = oh * w_out + ow
                for oc in range(c_out):
                    val = gemm[src + oc]
                    if bias is not None:
                        val += bias[oc]
                    out[(n * c_out + oc) * spatial + sp] = val
    return out


def nchw_to_gemm_grad(
    og: list[float], b: int, h_out: int, w_out: int, c_out: int
) -> list[float]:
    """Reorder (B, C_out, H_out, W_out) grad -> (B * H_out * W_out, C_out)."""
    if _np is not None:
        return (
            _np.array(og, dtype=_np.float64)
            .reshape(b, c_out, h_out, w_out)
            .transpose(0, 2, 3, 1)
            .ravel()
            .tolist()
        )
    spatial = h_out * w_out
    d_gemm = [0.0] * (b * spatial * c_out)
    for n in range(b):
        for oh in range(h_out):
            for ow in range(w_out):
                dst = ((n * h_out + oh) * w_out + ow) * c_out
                sp = oh * w_out + ow
                for oc in range(c_out):
                    d_gemm[dst + oc] = og[(n * c_out + oc) * spatial + sp]
    return d_gemm


def backend_status() -> dict[str, str]:
    """Describe active compute backend."""
    lib_path = _locate_native_lib()
    if _NATIVE_MATMUL is not None and lib_path is not None:
        return {"backend": "native_ffi", "library": str(lib_path)}
    if _np is not None:
        return {"backend": "numpy_blas", "library": f"numpy {_np.__version__}"}
    return {"backend": "pure_python_map_gemm", "library": "none (zero-dependency fallback)"}
