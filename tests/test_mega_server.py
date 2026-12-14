"""Integration tests for the custom raw-socket HTTP server and workbench router."""

from __future__ import annotations

import gzip
import http.client
import json
import unittest

from mega_app import create_mega_server


class TestMegaServer(unittest.TestCase):
    def _assert_mega_flow(self, mode: str) -> None:
        srv = create_mega_server(host="127.0.0.1", port=0, mode=mode)
        port = srv.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)

            # 1) Studio UI with gzip & Keep-Alive reuse
            conn.request(
                "GET",
                "/",
                headers={"Accept-Encoding": "gzip", "Connection": "keep-alive"},
            )
            r1 = conn.getresponse()
            body1 = gzip.decompress(r1.read()).decode("utf-8")
            self.assertEqual(r1.status, 200)
            self.assertEqual(r1.getheader("Content-Encoding"), "gzip")
            self.assertEqual(r1.getheader("Cache-Control"), "no-store")
            self.assertEqual(r1.getheader("Permissions-Policy"), "camera=(self)")
            self.assertIn("nn-scratch", body1)

            # 2) Same TCP socket: Neural Network GPU check
            conn.request("GET", "/api/gpu", headers={"Connection": "keep-alive"})
            r2 = conn.getresponse()
            gpu = json.loads(r2.read().decode("utf-8"))
            self.assertEqual(r2.status, 200)
            self.assertIn("available", gpu)

            # 3) Same TCP socket: Boundary Lab training step + gzip
            conn.request(
                "POST",
                "/api/lab/step",
                body=json.dumps({"epochs": 2}),
                headers={"Content-Type": "application/json", "Accept-Encoding": "gzip"},
            )
            r3 = conn.getresponse()
            raw3 = r3.read()
            if r3.getheader("Content-Encoding") == "gzip":
                raw3 = gzip.decompress(raw3)
            step = json.loads(raw3.decode("utf-8"))
            self.assertEqual(r3.status, 200)
            self.assertEqual(step["epoch"], 2)

            # 4) Built-in HTTP-Server inspector & telemetry still active
            conn.request("GET", "/api/stats")
            r4 = conn.getresponse()
            stats = json.loads(r4.read().decode("utf-8"))
            self.assertEqual(r4.status, 200)
            self.assertEqual(stats["mode"], mode)
            self.assertGreaterEqual(stats["total_requests"], 3)
            conn.close()
        finally:
            srv.stop()

    def test_threadpool_and_selector_engines_serve_neural_studio(self) -> None:
        self._assert_mega_flow("threadpool")
        self._assert_mega_flow("selector")

    def test_bearer_auth_protects_neural_api(self) -> None:
        srv = create_mega_server(host="127.0.0.1", port=0, auth_token="secret123")
        port = srv.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/api/lab/step",
                body=b'{"epochs": 1}',
                headers={"Content-Type": "application/json"},
            )
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 401)
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/api/lab/step",
                body=b'{"epochs": 1}',
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer secret123",
                },
            )
            r2 = conn.getresponse()
            r2.read()
            self.assertEqual(r2.status, 200)
            conn.close()
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main()
