"""Optional native FFI acceleration bridge with zero-dependency Python fallback."""

from __future__ import annotations

import ctypes
from operator import mul
from pathlib import Path
from typing import Callable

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
    """Use compiled Rust/C FFI GEMM when available, else pure-Python C-map GEMM."""
    if _NATIVE_MATMUL is not None and m * k * n >= 2048:
        return _NATIVE_MATMUL(a, m, k, b, n)
    return python_matmul(a, m, k, b, n)


def backend_status() -> dict[str, str]:
    """Describe active compute backend."""
    lib_path = _locate_native_lib()
    if _NATIVE_MATMUL is not None and lib_path is not None:
        return {"backend": "native_ffi", "library": str(lib_path)}
    return {"backend": "pure_python_map_gemm", "library": "none (zero-dependency fallback)"}
