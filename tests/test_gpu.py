"""Unit tests for NVIDIA RTX CUDA GPU acceleration, RealMnistCUDA, and VGGFace2."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from gpu_pipeline import FacePipelineCUDA, RealMnistCUDA, benchmark_cuda_vs_cpu, get_gpu_status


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

    def test_real_mnist_cuda_model_forward(self) -> None:
        mnist = RealMnistCUDA()
        mnist.trained = True  # Skip network download in CI if cache absent; test forward pass
        out = mnist.predict_28x28([0.0] * 784)
        self.assertIn(out["pred"], range(10))
        self.assertAlmostEqual(sum(out["probs"]), 1.0, places=3)
        self.assertEqual(len(out["feature_maps"]), 8)
        self.assertEqual(len(out["feature_maps"][0]), 784)
        self.assertEqual(len(out["top3"]), 3)

        photo = Image.new("RGB", (80, 80), color=(245, 245, 245))
        ImageDraw.Draw(photo).line([(40, 14), (40, 66)], fill=(15, 15, 15), width=8)
        pbuf = io.BytesIO()
        photo.save(pbuf, format="PNG")
        img_out = mnist.predict_image_bytes(pbuf.getvalue())
        self.assertTrue(img_out["inverted"])
        self.assertEqual(len(img_out["pixels"]), 784)
        self.assertGreater(max(img_out["pixels"]), 0.5)
        self.assertEqual(len(img_out["feature_maps"]), 8)

        # Off-center faint stroke inside 28x28 should normalize to near center (13.5, 13.5)
        import numpy as np

        off = np.zeros((28, 28), dtype=np.float32)
        off[2:14, 4] = 0.65
        norm = np.asarray(mnist._normalize_digit_array(off), dtype=np.float32).reshape(28, 28)
        gy, gx = np.mgrid[0:28, 0:28]
        cx = float((gx * norm).sum() / norm.sum())
        cy = float((gy * norm).sum() / norm.sum())
        self.assertAlmostEqual(cx, 13.5, delta=1.5)
        self.assertAlmostEqual(cy, 13.5, delta=1.5)
        self.assertGreater(float(norm.max()), 0.9)

    def test_vggface2_when_available(self) -> None:
        try:
            import facenet_pytorch  # noqa: F401
        except ImportError:
            self.skipTest("facenet_pytorch not installed")
        from gpu_pipeline import FaceNetVGGFace2

        with tempfile.TemporaryDirectory() as tmp:
            vgg = FaceNetVGGFace2(gallery_path=Path(tmp) / "gal.json")
            buf = io.BytesIO()
            Image.new("RGB", (180, 180), color=(190, 150, 120)).save(buf, format="JPEG")
            raw = buf.getvalue()
            enr = vgg.enroll("Tester", raw)
            self.assertEqual(enr["enrolled"], "Tester")
            self.assertTrue(enr["preview"].startswith("data:image/jpeg;base64,"))
            res = vgg.verify_pair(raw, raw)
            self.assertGreater(res["similarity"], 0.99)
            self.assertTrue(res["same_person"])


if __name__ == "__main__":
    unittest.main()
