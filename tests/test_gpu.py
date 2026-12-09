"""Unit tests for NVIDIA RTX CUDA GPU acceleration and FacePipelineCUDA."""

from __future__ import annotations

import unittest

from gpu_pipeline import FacePipelineCUDA, benchmark_cuda_vs_cpu, get_gpu_status


class TestGpuPipeline(unittest.TestCase):
    def test_gpu_status_and_gemm_benchmark(self) -> None:
        status = get_gpu_status()
        self.assertIn("available", status)
        bench = benchmark_cuda_vs_cpu(matrix_size=512, iters=6)
        self.assertGreater(bench["cpu_gflops"], 0.0)
        if status["available"]:
            self.assertTrue(bench["cuda_available"])
            self.assertGreater(bench["gpu_gflops"], bench["cpu_gflops"])

    def test_face_pipeline_cuda_separates_identities(self) -> None:
        pipe = FacePipelineCUDA(image_size=24, emb_dim=16)
        stats = pipe.train_synthetic(epochs=30, seed=42)
        self.assertGreater(stats["mean_same_sim"], stats["mean_diff_sim"] + 0.3)
        if get_gpu_status()["available"]:
            self.assertEqual(stats["device"], "cuda:0")


if __name__ == "__main__":
    unittest.main()
