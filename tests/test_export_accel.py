"""Tests for gradient health diagnostics and native acceleration bridge."""

from __future__ import annotations

import unittest

from nn_scratch import MLP, analyze_gradient_health, backend_status


class TestDiagnosticsAndAccel(unittest.TestCase):
    def test_gradient_health_flags_all_states(self) -> None:
        model = MLP(2, [4], 2, activation="relu", seed=1)
        params = model.parameters()
        params[0].grad = [1e-7] * params[0].size  # vanishing
        params[1].grad = [0.2] * params[1].size   # healthy
        params[2].grad = [25.0] * params[2].size  # exploding
        report = analyze_gradient_health(model)
        statuses = [entry["status"] for entry in report]
        self.assertIn("vanishing", statuses)
        self.assertIn("healthy", statuses)
        self.assertIn("exploding", statuses)

    def test_backend_status_reports_active_backend(self) -> None:
        info = backend_status()
        self.assertIn(info["backend"], ("native_ffi", "numpy_blas", "pure_python_map_gemm"))


if __name__ == "__main__":
    unittest.main()
