"""GPU vs CPU Benchmark: Pure Python vs PyTorch CPU vs NVIDIA RTX 5050 CUDA."""

from __future__ import annotations

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu_pipeline import FacePipelineCUDA, benchmark_cuda_vs_cpu, get_gpu_status  # noqa: E402
from nn_scratch import train_face_encoder_scratch  # noqa: E402


def main() -> None:
    status = get_gpu_status()
    print("GPU Status:", status)

    gemm = benchmark_cuda_vs_cpu(matrix_size=1024, iters=20)
    print(f"\n1024x1024 FP32 GEMM ({gemm['iters']} iters):")
    print(f"  PyTorch CPU: {gemm['cpu_sec']:.4f}s ({gemm['cpu_gflops']:.1f} GFLOP/s)")
    if gemm["cuda_available"]:
        print(
            f"  {gemm['gpu_name']}: {gemm['gpu_sec']:.4f}s "
            f"({gemm['gpu_gflops']:.1f} GFLOP/s) -> {gemm['gpu_speedup']}x faster"
        )

    t0 = time.perf_counter()
    _, s_stats = train_face_encoder_scratch(epochs=20, seed=42)
    t_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    cuda_pipe = FacePipelineCUDA(image_size=24, emb_dim=16)
    c_stats = cuda_pipe.train_synthetic(epochs=30, seed=42)
    t_c = time.perf_counter() - t1

    print("\nFace Embedding Training Comparison:")
    print(
        f"  nn_scratch (Pure Python): {t_s:.3f}s | "
        f"same={s_stats['mean_same_sim']} diff={s_stats['mean_diff_sim']}"
    )
    print(
        f"  PyTorch ({c_stats['device']} - {c_stats['gpu_name']}): {t_c:.3f}s | "
        f"same={c_stats['mean_same_sim']} diff={c_stats['mean_diff_sim']}"
    )


if __name__ == "__main__":
    main()
