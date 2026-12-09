"""Stateful localhost HTTP server powering the interactive GlassBox NN GUI."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import threading
import time
from typing import Any
from urllib.parse import urlparse

from .cnn import Conv2D, Flatten, MaxPool2D
from .data import (
    StandardScaler,
    make_digits,
    make_moons,
    make_spirals,
    make_xor,
    train_val_split,
)
from .losses import CrossEntropyLoss
from .nn import MLP, Linear, Module, ReLU, ScalarMLP, Sequential
from .optim import SGD, AdamW, CosineAnnealingLR, clip_grad_norm_
from .rnn import LSTM
from .scalar import Value
from .tensor import Tensor, no_grad

_STATIC_DIR = Path(__file__).resolve().parent / "gui_static"
_SIGN_NAMES = ["STOP", "YIELD", "SPEED_LIMIT", "TURN_RIGHT"]
_NOTES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
_FREQS = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]


def _make_traffic_sign(cls: int, noise: float, dx: int, dy: int, seed: int = 7):
    rng = random.Random(seed)
    sz = 16
    img = [
        [[0.1 + rng.gauss(0.0, noise) for _ in range(sz)] for _ in range(sz)]
        for _ in range(3)
    ]
    for y in range(sz):
        for x in range(sz):
            cx = (x - dx) - 7.5
            cy = (y - dy) - 7.5
            dist = math.hypot(cx, cy)
            if cls == 0:
                if abs(cx) + abs(cy) <= 7.5 and max(abs(cx), abs(cy)) <= 5.5:
                    r, g, b = (0.95, 0.95, 0.95) if abs(cy) < 1.2 else (0.9, 0.12, 0.12)
                else:
                    continue
            elif cls == 1:
                if -4.5 <= cy <= 5.5 and abs(cx) <= (5.5 - cy) * 0.65:
                    r, g, b = (0.95, 0.78, 0.1)
                else:
                    continue
            elif cls == 2:
                if 3.8 <= dist <= 6.2:
                    r, g, b = (0.9, 0.15, 0.15)
                elif dist < 3.8:
                    r, g, b = (0.95, 0.95, 0.95)
                else:
                    continue
            else:
                if dist <= 6.2:
                    is_arrow = (abs(cy) < 1.2 and cx < 3.0) or (
                        cx >= 0.0 and abs(abs(cy) - (3.5 - cx)) < 1.2
                    )
                    r, g, b = (0.95, 0.95, 0.95) if is_arrow else (0.12, 0.42, 0.92)
                else:
                    continue
            img[0][y][x] = min(1.0, max(0.0, r + rng.gauss(0.0, noise)))
            img[1][y][x] = min(1.0, max(0.0, g + rng.gauss(0.0, noise)))
            img[2][y][x] = min(1.0, max(0.0, b + rng.gauss(0.0, noise)))
    return img


class _MusicLSTM(Module):
    def __init__(self, vocab_size: int = 8, hidden_size: int = 16, seed: int = 42) -> None:
        super().__init__()
        self.lstm = LSTM(vocab_size, hidden_size, seed=seed)
        self.head = Linear(hidden_size, vocab_size, init="xavier", seed=seed)

    def forward(self, x: Tensor):
        h_last, state = self.lstm(x, return_sequences=False)
        return self.head(h_last), state


def _one_hot_seq(indices: list[int], vocab: int = 8) -> list[list[float]]:
    return [[1.0 if j == idx else 0.0 for j in range(vocab)] for idx in indices]


class GuiState:
    """Thread-safe holder for live Playground, OCR, CNN, and LSTM models."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lab: dict[str, Any] = {}
        self.ocr_model: MLP | None = None
        self.ocr_samples: list[tuple[list[float], int]] = []
        self.cnn_model: Sequential | None = None
        self.lstm_model: _MusicLSTM | None = None
        self.init_lab({})

    def init_lab(self, cfg: dict[str, Any]) -> dict[str, Any]:
        dataset = cfg.get("dataset", "spirals")
        activation = cfg.get("activation", "gelu")
        opt_name = cfg.get("optimizer", "adamw")
        hidden = int(cfg.get("hidden", 24))
        lr = float(cfg.get("lr", 0.03))
        layer_norm = bool(cfg.get("layer_norm", True))

        if dataset == "xor":
            x_raw, y_raw = make_xor(n_samples=160, noise=0.18, seed=7)
            n_classes = 2
        elif dataset == "moons":
            x_raw, y_raw = make_moons(n_samples=200, noise=0.14, seed=7)
            n_classes = 2
        else:
            x_raw, y_raw = make_spirals(n_samples_per_class=70, n_classes=3, noise=0.18, seed=7)
            n_classes = 3

        x_tr_raw, y_tr, x_va_raw, y_va = train_val_split(x_raw, y_raw, val_ratio=0.2, seed=7)
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_tr_raw)
        x_va = scaler.transform(x_va_raw)
        x_all = scaler.transform(x_raw)

        model = MLP(
            in_features=2,
            hidden_dims=[hidden, hidden],
            out_features=n_classes,
            activation=activation,
            layer_norm=layer_norm,
            seed=42,
        )
        if opt_name == "sgd":
            optimizer: Any = SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
        else:
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

        self.lab = {
            "dataset": dataset,
            "n_classes": n_classes,
            "x_tr": x_tr,
            "y_tr": y_tr,
            "x_va": x_va,
            "y_va": y_va,
            "x_all": x_all,
            "y_all": y_raw,
            "model": model,
            "optimizer": optimizer,
            "loss_fn": CrossEntropyLoss(label_smoothing=0.02),
            "epoch": 0,
        }
        return self._lab_snapshot(train_loss=None, train_acc=None, grad_norm=0.0)

    def add_lab_point(self, x: float, y: float, label: int) -> dict[str, Any]:
        lab = self.lab
        c = max(0, min(lab["n_classes"] - 1, int(label)))
        lab["x_tr"].append([float(x), float(y)])
        lab["y_tr"].append(c)
        lab["x_all"].append([float(x), float(y)])
        lab["y_all"].append(c)
        return self._lab_snapshot(train_loss=None, train_acc=None, grad_norm=0.0)

    def step_lab(self, epochs: int = 3) -> dict[str, Any]:
        lab = self.lab
        model: MLP = lab["model"]
        opt = lab["optimizer"]
        loss_fn: CrossEntropyLoss = lab["loss_fn"]
        x_tr, y_tr = lab["x_tr"], lab["y_tr"]

        bx = Tensor(x_tr)
        train_loss = 0.0
        train_acc = 0.0
        grad_norm = 0.0
        model.train(True)
        for _ in range(max(1, min(10, epochs))):
            opt.zero_grad()
            logits = model(bx)
            loss = loss_fn(logits, y_tr)
            loss.backward()
            grad_norm = clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            lab["epoch"] += 1
            train_loss = loss.item()
            preds = logits.argmax(axis=1)
            train_acc = sum(1 for p, t in zip(preds, y_tr) if p == t) / max(1, len(y_tr))

        return self._lab_snapshot(train_loss, train_acc, grad_norm)

    def _lab_snapshot(
        self, train_loss: float | None, train_acc: float | None, grad_norm: float
    ) -> dict[str, Any]:
        lab = self.lab
        model: MLP = lab["model"]
        n_classes = lab["n_classes"]
        x_all = lab["x_all"]
        xs = [p[0] for p in x_all]
        ys = [p[1] for p in x_all]
        xmin, xmax = min(xs) - 0.35, max(xs) + 0.35
        ymin, ymax = min(ys) - 0.35, max(ys) + 0.35

        res = 34
        grid_pts: list[list[float]] = []
        for gy in range(res):
            wy = ymax - (gy / (res - 1)) * (ymax - ymin)
            for gx in range(res):
                wx = xmin + (gx / (res - 1)) * (xmax - xmin)
                grid_pts.append([wx, wy])

        model.eval()
        with no_grad():
            probs = model(Tensor(grid_pts)).softmax()
            v_logits = model(Tensor(lab["x_va"]))
            val_loss = lab["loss_fn"](v_logits, lab["y_va"]).item()
            v_preds = v_logits.argmax(axis=1)
            val_acc = sum(1 for p, t in zip(v_preds, lab["y_va"]) if p == t) / max(
                1, len(lab["y_va"])
            )
            if train_loss is None:
                t_logits = model(Tensor(lab["x_tr"]))
                train_loss = lab["loss_fn"](t_logits, lab["y_tr"]).item()
                t_preds = t_logits.argmax(axis=1)
                train_acc = sum(1 for p, t in zip(t_preds, lab["y_tr"]) if p == t) / max(
                    1, len(lab["y_tr"])
                )

        # Compact topology weights preview (first 8 neurons per layer)
        layer_weights: list[dict[str, Any]] = []
        for layer in model.net:
            if isinstance(layer, Linear):
                r_lim = min(8, layer.in_features)
                c_lim = min(8, layer.out_features)
                mat = [
                    [
                        round(layer.weight.data[r * layer.out_features + c], 3)
                        for c in range(c_lim)
                    ]
                    for r in range(r_lim)
                ]
                layer_weights.append(
                    {"in": layer.in_features, "out": layer.out_features, "sample": mat}
                )

        return {
            "epoch": lab["epoch"],
            "n_classes": n_classes,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "grad_norm": round(grad_norm, 4),
            "params": model.num_parameters(),
            "bounds": [xmin, xmax, ymin, ymax],
            "res": res,
            "grid_probs": [round(v, 3) for v in probs.data],
            "points": [[round(p[0], 3), round(p[1], 3), c] for p, c in zip(x_all, lab["y_all"])],
            "layer_weights": layer_weights,
        }

    def _ensure_ocr(self) -> MLP:
        if self.ocr_model is not None:
            return self.ocr_model
        x_raw, y_raw = make_digits(n_samples_per_class=28, noise=0.16, seed=12)
        x_tr, y_tr, x_va, y_va = train_val_split(x_raw, y_raw, val_ratio=0.2, seed=12)
        model = MLP(64, [48, 24], 10, activation="gelu", dropout=0.1, seed=42)
        ckpt = Path(__file__).resolve().parents[1] / "outputs" / "digits_checkpoint.json"
        if ckpt.exists():
            try:
                model.load(ckpt)
            except (KeyError, ValueError):
                self._quick_train_ocr(model, x_tr, y_tr)
        else:
            self._quick_train_ocr(model, x_tr, y_tr)
        model.eval()
        self.ocr_model = model
        self.ocr_samples = list(zip(x_va[:20], y_va[:20]))
        return model

    @staticmethod
    def _quick_train_ocr(model: MLP, x_tr: list[list[float]], y_tr: list[int]) -> None:
        opt = AdamW(model.parameters(), lr=0.02, weight_decay=5e-4)
        loss_fn = CrossEntropyLoss(label_smoothing=0.02)
        bx = Tensor(x_tr)
        for _ in range(45):
            opt.zero_grad()
            loss = loss_fn(model(bx), y_tr)
            loss.backward()
            opt.step()

    def ocr_weights_payload(self) -> dict[str, Any]:
        model = self._ensure_ocr()
        layers = []
        for mod in model.net:
            if isinstance(mod, Linear):
                layers.append(
                    {
                        "in": mod.in_features,
                        "out": mod.out_features,
                        "w": mod.weight.data,
                        "b": mod.bias.data if mod.bias is not None else [0.0] * mod.out_features,
                    }
                )
        sample_x, sample_y = random.choice(self.ocr_samples)
        return {"layers": layers, "sample_x": sample_x, "sample_y": sample_y}

    def ocr_predict(self, pixels: list[float]) -> dict[str, Any]:
        model = self._ensure_ocr()
        if len(pixels) != 64:
            raise ValueError(f"Expected 64 pixels, got {len(pixels)}")
        model.eval()
        with no_grad():
            probs = model(Tensor([pixels])).softmax().data
        pred = max(range(10), key=lambda i: probs[i])
        return {"pred": pred, "probs": [round(p, 5) for p in probs]}

    def _ensure_cnn(self) -> Sequential:
        if self.cnn_model is not None:
            return self.cnn_model
        imgs, labels = [], []
        rng = random.Random(7)
        for cls in range(4):
            for s in range(12):
                dx = rng.choice((-1, 0, 0, 1))
                dy = rng.choice((-1, 0, 0, 1))
                imgs.append(_make_traffic_sign(cls, noise=0.07, dx=dx, dy=dy, seed=cls * 100 + s))
                labels.append(cls)

        model = Sequential(
            Conv2D(3, 6, kernel_size=3, stride=1, padding=0, seed=42),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Flatten(),
            Linear(6 * 7 * 7, 4, init="xavier", seed=42),
        )
        opt = AdamW(model.parameters(), lr=0.025, weight_decay=1e-3)
        sched = CosineAnnealingLR(opt, T_max=16, eta_min=1e-3)
        loss_fn = CrossEntropyLoss()
        bx = Tensor(imgs)
        for _ in range(16):
            opt.zero_grad()
            loss = loss_fn(model(bx), labels)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        self.cnn_model = model
        return model

    def cnn_inspect(self, cls: int, noise: float, dx: int, dy: int) -> dict[str, Any]:
        model = self._ensure_cnn()
        img = _make_traffic_sign(cls, noise=noise, dx=dx, dy=dy, seed=42)
        with no_grad():
            x = Tensor([img])
            conv_act = model.layers[1](model.layers[0](x))  # (1, 6, 14, 14)
            pooled = model.layers[2](conv_act)
            logits = model.layers[4](model.layers[3](pooled))
            probs = logits.softmax().data

        fmaps = []
        spatial = 14 * 14
        for ch in range(6):
            raw = conv_act.data[ch * spatial:(ch + 1) * spatial]
            hi = max(max(raw), 1e-6)
            fmaps.append([round(v / hi, 3) for v in raw])

        pred_idx = max(range(4), key=lambda i: probs[i])
        return {
            "true_name": _SIGN_NAMES[cls],
            "pred_name": _SIGN_NAMES[pred_idx],
            "names": _SIGN_NAMES,
            "probs": [round(p, 4) for p in probs],
            "image_rgb": img,  # [3][16][16]
            "feature_maps": fmaps,  # [6][196]
        }

    def _ensure_lstm(self) -> _MusicLSTM:
        if self.lstm_model is not None:
            return self.lstm_model
        melody = [0, 2, 4, 7, 4, 2, 0, 1, 3, 5, 3, 1] * 3
        seq_len = 4
        xs = [_one_hot_seq(melody[i:i + seq_len]) for i in range(len(melody) - seq_len)]
        ys = [melody[i + seq_len] for i in range(len(melody) - seq_len)]
        bx = Tensor(xs)
        model = _MusicLSTM(vocab_size=8, hidden_size=16, seed=42)
        opt = AdamW(model.parameters(), lr=0.06, weight_decay=1e-4)
        loss_fn = CrossEntropyLoss()
        for _ in range(36):
            opt.zero_grad()
            logits, _ = model(bx)
            loss = loss_fn(logits, ys)
            loss.backward()
            clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        model.eval()
        self.lstm_model = model
        return model

    def lstm_generate(self, seed_notes: list[int], length: int = 16) -> dict[str, Any]:
        model = self._ensure_lstm()
        seq = [max(0, min(7, int(n))) for n in seed_notes[-4:]]
        while len(seq) < 4:
            seq.insert(0, 0)
        generated = list(seq)
        with no_grad():
            for _ in range(max(4, min(32, length))):
                ctx = Tensor([_one_hot_seq(generated[-4:])])
                logits, _ = model(ctx)
                generated.append(logits.argmax(axis=1)[0])
        return {
            "indices": generated,
            "notes": [_NOTES[i] for i in generated],
            "freqs": [_FREQS[i] for i in generated],
        }

    def run_benchmark(self) -> dict[str, Any]:
        x, y = make_moons(n_samples=100, noise=0.1, seed=42)
        steps = 10

        s_model = ScalarMLP(2, [8, 8, 1], activation="tanh", seed=42)
        s_opt = AdamW(s_model.parameters(), lr=0.05, weight_decay=0.0)
        t0 = time.perf_counter()
        for _ in range(steps):
            s_opt.zero_grad()
            loss = Value(0.0)
            for xi, yi in zip(x, y):
                pred = s_model(xi)
                diff = pred - (1.0 if yi == 1 else -1.0)
                loss = loss + diff * diff
            (loss / len(x)).backward()
            s_opt.step()
        t_scalar = time.perf_counter() - t0

        t_model = MLP(2, [8, 8], 2, activation="tanh", seed=42)
        t_opt = AdamW(t_model.parameters(), lr=0.05, weight_decay=0.0)
        loss_fn = CrossEntropyLoss()
        bx = Tensor(x)
        t1 = time.perf_counter()
        for _ in range(steps):
            t_opt.zero_grad()
            loss_fn(t_model(bx), y).backward()
            t_opt.step()
        t_tensor = time.perf_counter() - t1

        return {
            "scalar_sec": round(t_scalar, 4),
            "tensor_sec": round(t_tensor, 4),
            "scalar_sps": round(steps / max(t_scalar, 1e-6), 1),
            "tensor_sps": round(steps / max(t_tensor, 1e-6), 1),
            "speedup": round(t_scalar / max(t_tensor, 1e-6), 1),
        }


def make_handler(state: GuiState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                self._serve_file(_STATIC_DIR / "index.html", "text/html; charset=utf-8")
            elif path == "/styles.css":
                self._serve_file(_STATIC_DIR / "styles.css", "text/css; charset=utf-8")
            elif path == "/app.js":
                self._serve_file(_STATIC_DIR / "app.js", "application/javascript; charset=utf-8")
            elif path == "/api/ocr/weights":
                with state.lock:
                    self._send_json(state.ocr_weights_payload())
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                with state.lock:
                    if path == "/api/lab/init":
                        self._send_json(state.init_lab(body))
                    elif path == "/api/lab/step":
                        self._send_json(state.step_lab(int(body.get("epochs", 3))))
                    elif path == "/api/lab/point":
                        self._send_json(
                            state.add_lab_point(
                                float(body["x"]), float(body["y"]), int(body["label"])
                            )
                        )
                    elif path == "/api/ocr/predict":
                        self._send_json(state.ocr_predict(body["pixels"]))
                    elif path == "/api/cnn/inspect":
                        self._send_json(
                            state.cnn_inspect(
                                int(body.get("cls", 0)),
                                float(body.get("noise", 0.06)),
                                int(body.get("dx", 0)),
                                int(body.get("dy", 0)),
                            )
                        )
                    elif path == "/api/lstm/generate":
                        self._send_json(
                            state.lstm_generate(
                                body.get("seed", [0, 2, 4, 7]),
                                int(body.get("length", 16)),
                            )
                        )
                    elif path == "/api/benchmark":
                        self._send_json(state.run_benchmark())
                    else:
                        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def _serve_file(self, file_path: Path, content_type: str) -> None:
            if not file_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    state = GuiState()
    return ThreadingHTTPServer((host, port), make_handler(state))
