"""Tests for INT8 quantization, polyglot code export, gradient health, and accel bridge."""

from __future__ import annotations

import json
import subprocess
import unittest

from nn_scratch import (
    MLP,
    Tensor,
    analyze_gradient_health,
    backend_status,
    dequantize_int8,
    export_mlp_code,
    no_grad,
    quantize_int8,
    quantize_mlp_report,
)


class TestExportAndAccel(unittest.TestCase):
    def test_quantize_int8_and_mlp_report(self) -> None:
        vals = [0.0, 0.5, -1.0, 0.25, -0.75]
        q, scale, err = quantize_int8(vals)
        self.assertLess(err, 0.01)
        rec = dequantize_int8(q, scale)
        for a, b in zip(vals, rec):
            self.assertAlmostEqual(a, b, places=2)

        model = MLP(4, [16, 16], 3, activation="gelu", seed=1)
        rep = quantize_mlp_report(model)
        self.assertGreater(rep["compression_ratio"], 3.0)
        self.assertLess(rep["max_weight_err"], 0.02)

    def test_export_python_and_js_match_model_predictions(self) -> None:
        model = MLP(3, [8], 2, activation="gelu", layer_norm=True, seed=7)
        model.eval()
        sample = [0.4, -0.8, 1.2]
        mean = [0.1, 0.0, -0.2]
        std = [1.5, 0.8, 2.0]
        normed = [(sample[i] - mean[i]) / std[i] for i in range(3)]
        with no_grad():
            expected = model(Tensor([normed])).softmax().data

        py_code = export_mlp_code(model, "python", scaler_mean=mean, scaler_std=std)
        ns: dict = {}
        exec(py_code, ns)
        py_out = ns["predict"](sample)
        for a, b in zip(expected, py_out):
            self.assertAlmostEqual(a, b, places=4)

        js_code = export_mlp_code(model, "javascript", scaler_mean=mean, scaler_std=std)
        script = f"{js_code}\nconsole.log(JSON.stringify(predict({json.dumps(sample)})));"
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        js_out = json.loads(proc.stdout.strip())
        for a, b in zip(expected, js_out):
            self.assertAlmostEqual(a, b, places=4)

        cs_code = export_mlp_code(model, "csharp")
        self.assertIn("double[] W0", cs_code)
        rs_code = export_mlp_code(model, "rust")
        self.assertIn("const W0:", rs_code)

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
