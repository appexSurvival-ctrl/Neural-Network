"""Benchmark comparing Scalar Autograd vs Optimized Tensor Autograd throughput."""

from __future__ import annotations

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_scratch import (  # noqa: E402
    MLP,
    AdamW,
    CrossEntropyLoss,
    ScalarMLP,
    Tensor,
    Value,
    make_moons,
)


def bench_scalar_unfused_vs_fused(x: list[list[float]], y: list[int], steps: int = 15) -> float:
    """Measure ScalarMLP (with __slots__ + fused Value.dot + iterative backward) on 2-8-8-1."""
    model = ScalarMLP(2, [8, 8, 1], activation="tanh", seed=42)
    opt = AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        loss = Value(0.0)
        for xi, yi in zip(x, y):
            pred = model(xi)
            target = 1.0 if yi == 1 else -1.0
            diff = pred - target
            loss = loss + (diff * diff)
        loss = loss / len(x)
        loss.backward()
        opt.step()
    return time.perf_counter() - t0


def bench_tensor_batched(x: list[list[float]], y: list[int], steps: int = 15) -> float:
    """Measure batched Tensor MLP (flat buffer + map(mul) GEMM + fused CrossEntropy)."""
    model = MLP(2, [8, 8], 2, activation="tanh", seed=42)
    opt = AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    loss_fn = CrossEntropyLoss()
    bx = Tensor(x)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        logits = model(bx)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
    return time.perf_counter() - t0


def main() -> None:
    x, y = make_moons(n_samples=120, noise=0.1, seed=42)
    steps = 15

    t_scalar = bench_scalar_unfused_vs_fused(x, y, steps=steps)
    t_tensor = bench_tensor_batched(x, y, steps=steps)
    speedup = t_scalar / max(t_tensor, 1e-9)

    print("Autograd Benchmark (120 samples, 2->8->8->out MLP, 15 AdamW steps)")
    print("-" * 64)
    print(
        f"ScalarMLP (fused Value.dot + __slots__): "
        f"{t_scalar:.4f}s ({steps / t_scalar:.1f} steps/s)"
    )
    print(
        f"Tensor MLP (batched map-GEMM + fused CE): "
        f"{t_tensor:.4f}s ({steps / t_tensor:.1f} steps/s)"
    )
    print(f"Speedup (Tensor vs Scalar):              {speedup:.1f}x faster")


if __name__ == "__main__":
    main()
