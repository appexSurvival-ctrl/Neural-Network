"""Mega-Project Launcher: Neural Network Studio served over raw-socket HTTP-Server-from-SCRATCH."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Optional
import webbrowser

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from http_engine.server import HttpRequest, HttpResponseData, HttpServer  # noqa: E402
from nn_scratch.web_gui import GuiState  # noqa: E402

_STATIC_DIR = ROOT / "nn_scratch" / "gui_static"


def _json_response(payload: dict, status: int = 200, is_head: bool = False) -> HttpResponseData:
    raw = json.dumps(payload).encode("utf-8")
    return HttpResponseData(status, raw, "application/json; charset=utf-8", is_head=is_head)


def make_mega_router(state: GuiState) -> Callable[[HttpRequest], Optional[HttpResponseData]]:
    """Plug all Neural Network & Face AI routes into raw-socket HttpServer."""

    def router(req: HttpRequest) -> Optional[HttpResponseData]:
        path = req.target.split("?", 1)[0]
        method = req.method
        is_head = method == "HEAD"
        eff = "GET" if is_head else method

        if eff == "GET" and path in ("/", "/index.html", "/styles.css", "/app.js"):
            fname = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            fpath = _STATIC_DIR / fname
            if not fpath.is_file():
                return HttpResponseData(404, b"Missing static asset", "text/plain", is_head=is_head)
            ctype = (
                "text/html; charset=utf-8"
                if fname.endswith(".html")
                else "text/css; charset=utf-8"
                if fname.endswith(".css")
                else "application/javascript; charset=utf-8"
            )
            return HttpResponseData(
                200,
                fpath.read_bytes(),
                ctype,
                is_head=is_head,
                extra_headers=[("Permissions-Policy", "camera=(self)")],
            )

        if eff == "GET" and path == "/api/ocr/weights":
            with state.lock:
                return _json_response(state.ocr_weights_payload(), is_head=is_head)

        if eff == "GET" and path == "/api/gpu":
            from gpu_pipeline import get_gpu_status

            return _json_response(get_gpu_status(), is_head=is_head)

        if eff == "GET" and path == "/api/mnist/sample":
            with state.lock:
                return _json_response(state.mnist_sample(), is_head=is_head)

        if eff == "GET" and path == "/api/face/gallery":
            with state.lock:
                return _json_response(state.face_gallery_list(), is_head=is_head)

        if method == "POST" and path.startswith("/api/"):
            # Let HTTP-Server handle its own /api/notes endpoints
            if path == "/api/notes" or path.startswith("/api/notes/"):
                return None
            try:
                body = json.loads(req.body.decode("utf-8")) if req.body else {}
                with state.lock:
                    if path == "/api/lab/init":
                        return _json_response(state.init_lab(body))
                    if path == "/api/lab/step":
                        return _json_response(state.step_lab(int(body.get("epochs", 3))))
                    if path == "/api/lab/point":
                        return _json_response(
                            state.add_lab_point(
                                float(body["x"]), float(body["y"]), int(body["label"])
                            )
                        )
                    if path == "/api/ocr/predict":
                        return _json_response(state.ocr_predict(body["pixels"]))
                    if path == "/api/mnist/train":
                        return _json_response(
                            state.mnist_train(int(body.get("epochs", 3)))
                        )
                    if path == "/api/mnist/predict":
                        return _json_response(state.mnist_predict(body["pixels"]))
                    if path == "/api/cnn/inspect_image":
                        return _json_response(state.cnn_inspect_image(body["b64"]))
                    if path == "/api/cnn/inspect":
                        return _json_response(
                            state.cnn_inspect(
                                int(body.get("cls", 0)),
                                float(body.get("noise", 0.06)),
                                int(body.get("dx", 0)),
                                int(body.get("dy", 0)),
                            )
                        )
                    if path == "/api/lstm/generate":
                        return _json_response(
                            state.lstm_generate(
                                body.get("seed", [0, 2, 4, 7]),
                                int(body.get("length", 16)),
                            )
                        )
                    if path == "/api/transformer/train":
                        return _json_response(
                            state.transformer_train(
                                str(body.get("text", "")),
                                int(body.get("steps", 45)),
                            )
                        )
                    if path == "/api/transformer/generate":
                        return _json_response(
                            state.transformer_generate(
                                str(body.get("prompt", "")),
                                int(body.get("max_new", 24)),
                            )
                        )
                    if path == "/api/csv/train":
                        return _json_response(
                            state.csv_train_and_export(
                                str(body["csv"]),
                                int(body.get("hidden", 24)),
                                int(body.get("epochs", 45)),
                                str(body.get("lang", "python")),
                            )
                        )
                    if path == "/api/export":
                        return _json_response(
                            state.export_active_model(
                                str(body.get("source", "lab")),
                                str(body.get("lang", "python")),
                            )
                        )
                    if path == "/api/benchmark":
                        return _json_response(state.run_benchmark())
                    if path == "/api/face/train":
                        return _json_response(state.face_train_both())
                    if path == "/api/face/verify":
                        return _json_response(state.face_verify(body))
                    if path == "/api/face/enroll":
                        return _json_response(
                            state.face_enroll(str(body.get("name", "You")), body["b64"])
                        )
                    if path == "/api/face/detect_live":
                        engine = str(body.get("engine", "vggface2"))
                        return _json_response(state.face_detect_live(body["b64"], engine))
                    if path == "/api/face/gallery/remove":
                        return _json_response(
                            state.face_gallery_remove(str(body["name"]))
                        )
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                return _json_response({"error": str(exc)}, status=400)

        return None

    return router


def create_mega_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    mode: str = "threadpool",
    rate_limit: int = 0,
    auth_token: Optional[str] = None,
    tls_cert: Optional[str] = None,
    tls_key: Optional[str] = None,
) -> HttpServer:
    """Create raw-socket HttpServer serving the full Neural Network & Face AI Studio."""
    state = GuiState()
    return HttpServer(
        host=host,
        port=port,
        mode=mode,
        rate_limit=rate_limit,
        auth_token=auth_token,
        tls_cert=tls_cert,
        tls_key=tls_key,
        custom_router=make_mega_router(state),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mega-Project: Neural Network Studio + Raw-Socket HTTP/1.1 Server"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", choices=("threadpool", "selector"), default="threadpool")
    parser.add_argument("--rate-limit", type=int, default=0)
    parser.add_argument("--auth-token", default=None)
    parser.add_argument("--tls-cert", default=None)
    parser.add_argument("--tls-key", default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    srv = create_mega_server(
        host=args.host,
        port=args.port,
        mode=args.mode,
        rate_limit=args.rate_limit,
        auth_token=args.auth_token,
        tls_cert=args.tls_cert,
        tls_key=args.tls_key,
    )
    actual_port = srv.start()
    scheme = "https" if args.tls_cert and args.tls_key else "http"
    url = f"{scheme}://{args.host}:{actual_port}"
    print(f"Mega Neural Server ({args.mode} mode) listening at {url}")
    print(f"HTTP Inspector UI: {url}/dashboard | WebSocket: ws://{args.host}:{actual_port}/ws")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping Mega Neural Server.")
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
