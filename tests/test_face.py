"""Unit tests and finite-difference gradient checks for L2 norm, metric losses, and FaceEncoder."""

from __future__ import annotations

import io
import unittest

from PIL import Image

from nn_scratch import (
    CosineContrastiveLoss,
    Tensor,
    TripletMarginLoss,
    no_grad,
    preprocess_face_bytes,
    train_face_encoder_scratch,
)


def _check_grad(test: unittest.TestCase, fn, params: list[Tensor], eps: float = 1e-5) -> None:
    for p in params:
        p.zero_grad()
    loss = fn()
    loss.backward()
    for p in params:
        test.assertIsNotNone(p.grad)
        analytical = list(p.grad)
        for i in range(len(p.data)):
            orig = p.data[i]
            p.data[i] = orig + eps
            with no_grad():
                fp = fn().item()
            p.data[i] = orig - eps
            with no_grad():
                fm = fn().item()
            p.data[i] = orig
            num = (fp - fm) / (2.0 * eps)
            test.assertAlmostEqual(analytical[i], num, places=4)


class TestFacePipelineScratch(unittest.TestCase):
    def test_l2_normalize_and_metric_losses_gradients(self) -> None:
        a = Tensor([[0.4, -0.8, 1.2], [-0.5, 0.3, 0.7]], requires_grad=True)
        b = Tensor([[0.9, 0.2, -0.4], [-0.4, 0.4, 0.6]], requires_grad=True)
        c = Tensor([[-0.2, 0.7, -0.5], [0.8, -0.6, 0.1]], requires_grad=True)

        w = Tensor([[1.0, -0.5, 0.3], [0.2, 0.9, -0.4]])
        _check_grad(self, lambda: (a.l2_normalize() * w).sum(), [a])

        closs = CosineContrastiveLoss(margin=0.2)
        _check_grad(self, lambda: closs(a, b, [0, 1]), [a, b])

        tloss = TripletMarginLoss(margin=0.25)
        _check_grad(
            self,
            lambda: tloss(a.l2_normalize(), b.l2_normalize(), c.l2_normalize()),
            [a, b, c],
        )

    def test_preprocess_face_bytes_returns_normalized_chw(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (40, 30), color=(255, 128, 0)).save(buf, format="PNG")
        arr = preprocess_face_bytes(buf.getvalue(), size=24)
        self.assertEqual(len(arr), 3)
        self.assertEqual(len(arr[0]), 24)
        self.assertEqual(len(arr[0][0]), 24)
        self.assertAlmostEqual(arr[0][0][0], 1.0, places=2)
        self.assertAlmostEqual(arr[2][0][0], 0.0, places=2)

    def test_scratch_face_encoder_separates_identities(self) -> None:
        _, stats = train_face_encoder_scratch(epochs=18, seed=7)
        self.assertGreater(stats["mean_same_sim"], stats["mean_diff_sim"] + 0.3)

    def test_tensorflow_face_pipeline_and_opencv_hook(self) -> None:
        from tensorflow_pipeline import FacePipelineTF, detect_face_bbox_opencv

        buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(40, 40, 40)).save(buf, format="PNG")
        self.assertIsNone(detect_face_bbox_opencv(buf.getvalue()))

        pipe = FacePipelineTF(image_size=24, emb_dim=16)
        stats = pipe.train_synthetic(epochs=20, seed=7)
        self.assertGreater(stats["mean_same_sim"], stats["mean_diff_sim"] + 0.3)


if __name__ == "__main__":
    unittest.main()
