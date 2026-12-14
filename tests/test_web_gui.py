"""End-to-end HTTP API tests for the nn_scratch web workbench."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from nn_scratch.web_gui import create_server


class TestWebGuiServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path: str) -> bytes:
        with urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            self.assertEqual(resp.status, 200)
            return resp.read()

    def _post(self, path: str, payload: dict) -> dict:
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_static_assets_served(self) -> None:
        html = self._get("/").decode("utf-8")
        self.assertIn("nn-scratch", html)
        css = self._get("/styles.css").decode("utf-8")
        self.assertIn(".topbar", css)
        js = self._get("/app.js").decode("utf-8")
        self.assertIn("jsForwardOcr", js)

    def test_lab_init_step_and_point(self) -> None:
        init_res = self._post("/api/lab/init", {"dataset": "xor", "hidden": 12})
        self.assertEqual(init_res["epoch"], 0)
        self.assertEqual(init_res["n_classes"], 2)

        step_res = self._post("/api/lab/step", {"epochs": 4})
        self.assertEqual(step_res["epoch"], 4)
        self.assertEqual(len(step_res["grid_probs"]), 26 * 26 * 2)
        self.assertGreater(len(step_res["grad_health"]), 0)

        before = len(step_res["points"])
        pt_res = self._post("/api/lab/point", {"x": 0.25, "y": -0.25, "label": 1})
        self.assertEqual(len(pt_res["points"]), before + 1)

    def test_transformer_and_export_endpoints(self) -> None:
        tr = self._post(
            "/api/transformer/train",
            {"text": "abcabcabcabc ", "steps": 45},
        )
        self.assertGreaterEqual(tr["acc"], 0.7)
        self.assertEqual(len(tr["attn_maps"]), 2)

        gen = self._post("/api/transformer/generate", {"prompt": "abc", "max_new": 8})
        self.assertGreaterEqual(len(gen["generated"]), 11)

        ocr_exp = self._post("/api/export", {"source": "ocr", "lang": "javascript"})
        self.assertGreater(ocr_exp["quantization"]["compression_ratio"], 2.0)
        self.assertIn("function predict", ocr_exp["exported_code"])

        exp_res = self._post("/api/export", {"source": "lab", "lang": "python"})
        self.assertIn("def predict", exp_res["exported_code"])

    def test_face_verify_and_train_endpoints(self) -> None:
        same_res = self._post(
            "/api/face/verify",
            {"engine": "scratch", "a": {"id": 0, "variant": 0}, "b": {"id": 0, "variant": 1}},
        )
        self.assertTrue(same_res["same_person"])
        self.assertEqual(len(same_res["emb_a"]), 16)

        diff_res = self._post(
            "/api/face/verify",
            {"engine": "scratch", "a": {"id": 0, "variant": 0}, "b": {"id": 2, "variant": 0}},
        )
        self.assertGreater(same_res["similarity"], diff_res["similarity"])

        tf_res = self._post("/api/face/train", {})
        self.assertGreater(
            tf_res["tensorflow"]["mean_same_sim"],
            tf_res["tensorflow"]["mean_diff_sim"],
        )
        self.assertGreater(
            tf_res["cuda"]["mean_same_sim"],
            tf_res["cuda"]["mean_diff_sim"],
        )

        gpu_info = json.loads(self._get("/api/gpu").decode("utf-8"))
        self.assertIn("available", gpu_info)

        import base64
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 48), color=(180, 140, 110)).save(buf, format="JPEG")
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        enr = self._post("/api/face/enroll", {"name": "LiveTester", "b64": b64_img})
        self.assertEqual(enr["enrolled"], "LiveTester")
        self.assertGreaterEqual(enr["total_custom_identities"], 1)

        det = self._post("/api/face/detect_live", {"b64": b64_img, "engine": "scratch"})
        self.assertEqual(det["frame_w"], 64)
        self.assertEqual(det["frame_h"], 48)
        self.assertIsInstance(det["faces"], list)

        det_default = self._post("/api/face/detect_live", {"b64": b64_img})
        self.assertIsInstance(det_default["faces"], list)

        ver_default = self._post("/api/face/verify", {"a": {"b64": b64_img}, "b": {"b64": b64_img}})
        self.assertTrue(ver_default["same_person"])

        gal = json.loads(self._get("/api/face/gallery").decode("utf-8"))
        self.assertIn("enrolled", gal)

        # Clean up test entry from persisted gallery if VGGFace2 was initialized
        self._post("/api/face/gallery/remove", {"name": "LiveTester"})

    def test_ocr_lstm_and_benchmark_endpoints(self) -> None:
        weights = json.loads(self._get("/api/ocr/weights").decode("utf-8"))
        self.assertEqual(len(weights["layers"]), 3)
        self.assertEqual(len(weights["sample_x"]), 64)

        pred = self._post("/api/ocr/predict", {"pixels": weights["sample_x"]})
        self.assertIn(pred["pred"], range(10))
        self.assertEqual(len(pred["probs"]), 10)
        self.assertAlmostEqual(sum(pred["probs"]), 1.0, places=3)

        root_outputs = Path(__file__).resolve().parents[1] / "outputs"
        if (root_outputs / "mnist_cnn.pt").exists() and (root_outputs / "mnist_cache.npz").exists():
            sample = json.loads(self._get("/api/mnist/sample").decode("utf-8"))
            self.assertEqual(len(sample["pixels"]), 784)
            m_pred = self._post("/api/mnist/predict", {"pixels": sample["pixels"]})
            self.assertIn(m_pred["pred"], range(10))
            self.assertEqual(len(m_pred["feature_maps"]), 8)
            ev = json.loads(self._get("/api/mnist/eval").decode("utf-8"))
            self.assertEqual(ev["total_tested"], 10000)
            self.assertEqual(len(ev["samples"]), 12)

        for removed in ("/api/csv/train", "/api/cnn/inspect"):
            with self.assertRaises(HTTPError) as ctx:
                self._post(removed, {})
            self.assertEqual(ctx.exception.code, 404)
            ctx.exception.close()

        lstm = self._post("/api/lstm/generate", {"seed": [0, 2, 4, 7], "length": 8})
        self.assertEqual(len(lstm["notes"]), 12)
        self.assertEqual(len(lstm["freqs"]), 12)

        bench = self._post("/api/benchmark", {})
        self.assertGreater(bench["speedup"], 1.0)

    def test_security_headers_origin_check_and_size_cap(self) -> None:
        with urlopen(f"http://127.0.0.1:{self.port}/") as resp:
            self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
            self.assertIn("script-src 'self'", resp.headers.get("Content-Security-Policy", ""))

        req_csrf = Request(
            f"http://127.0.0.1:{self.port}/api/lab/step",
            data=b'{"epochs": 1}',
            headers={"Content-Type": "application/json", "Origin": "https://untrusted.example"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req_csrf)
        self.assertEqual(ctx.exception.code, 403)
        ctx.exception.close()

        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.putrequest("POST", "/api/lab/step")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(20 * 1024 * 1024))
        conn.endheaders()
        r = conn.getresponse()
        r.read()
        self.assertEqual(r.status, 413)
        conn.close()


if __name__ == "__main__":
    unittest.main()
