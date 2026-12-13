"""Local HTTP API and static workbench server for nn_scratch."""

from __future__ import annotations

import base64
import binascii
import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import random
import threading
import time
from typing import Any
from urllib.parse import urlparse

from .accel import backend_status
from .cnn import Conv2D, Flatten, MaxPool2D
from .data import (
    StandardScaler,
    make_digits,
    make_moons,
    make_spirals,
    make_xor,
    train_val_split,
)
from .export import analyze_gradient_health, export_mlp_code, quantize_mlp_report
from .face import (
    FaceEncoderScratch,
    cosine_similarity,
    make_synthetic_faces,
    preprocess_face_bytes,
    train_face_encoder_scratch,
)
from .losses import CrossEntropyLoss
from .nn import MLP, Linear, Module, ReLU, ScalarMLP, Sequential
from .optim import SGD, AdamW, CosineAnnealingLR, clip_grad_norm_
from .rnn import LSTM
from .scalar import Value
from .tensor import Tensor, no_grad
from .transformer import MiniGPT

_STATIC_DIR = Path(__file__).resolve().parent / "gui_static"
_SIGN_NAMES = ["STOP", "YIELD", "SPEED_LIMIT", "TURN_RIGHT"]
_NOTES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
_FREQS = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]
_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_CSP_POLICY = (
    "default-src 'self'; img-src 'self' data: blob:; "
    "style-src 'self' 'unsafe-inline'; script-src 'self'; "
    "connect-src 'self'; media-src 'self' blob:"
)


class _PayloadTooLargeError(Exception):
    """Raised when an HTTP JSON payload exceeds _MAX_REQUEST_BYTES."""


def _decode_b64_bytes(b64_str: str) -> bytes:
    """Decode base64 data URI payloads while enforcing size bounds."""
    if not isinstance(b64_str, str) or not b64_str.strip():
        raise ValueError("Empty image payload")
    payload = b64_str.split(",")[-1]
    if len(payload) > (_MAX_REQUEST_BYTES * 4) // 3 + 16:
        raise ValueError("Encoded image exceeds 16 MB limit")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload") from exc
    if not raw:
        raise ValueError("Decoded image payload is empty")
    return raw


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


def _parse_csv_dataset(csv_text: str) -> tuple[list[list[float]], list[int], list[str], list[str]]:
    reader = csv.reader(io.StringIO(csv_text.strip()))
    rows = [r for r in reader if r and any(c.strip() for c in r)]
    if len(rows) < 6:
        raise ValueError("CSV must contain a header and at least 5 data rows")

    # Detect optional header row
    first_is_header = False
    for cell in rows[0][:-1]:
        try:
            float(cell)
        except ValueError:
            first_is_header = True
            break

    if first_is_header:
        headers = [h.strip() for h in rows[0]]
        data_rows = rows[1:]
    else:
        headers = [f"f{i}" for i in range(len(rows[0]) - 1)] + ["label"]
        data_rows = rows

    n_cols = len(data_rows[0])
    if n_cols < 2:
        raise ValueError("CSV needs at least 1 feature column and 1 label column")

    x: list[list[float]] = []
    raw_labels: list[str] = []
    for r in data_rows:
        if len(r) != n_cols:
            raise ValueError("Ragged CSV row length")
        x.append([float(c) for c in r[:-1]])
        raw_labels.append(r[-1].strip())

    class_names = sorted(set(raw_labels))
    if len(class_names) < 2:
        raise ValueError("Dataset must contain at least 2 distinct classes")
    label_map = {name: idx for idx, name in enumerate(class_names)}
    y = [label_map[lbl] for lbl in raw_labels]
    return x, y, headers[:-1], class_names


class GuiState:
    """Thread-safe holder for Playground, OCR, CNN, LSTM, Transformer, and CSV models."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lab: dict[str, Any] = {}
        self.ocr_model: MLP | None = None
        self.ocr_samples: list[tuple[list[float], int]] = []
        self.cnn_model: Sequential | None = None
        self.lstm_model: _MusicLSTM | None = None
        self.gpt: dict[str, Any] | None = None
        self.csv_model: dict[str, Any] | None = None
        self.face_scratch: tuple[FaceEncoderScratch, dict[str, Any]] | None = None
        self.face_tf: Any = None
        self.face_tf_stats: dict[str, Any] | None = None
        self.face_cuda: Any = None
        self.face_cuda_stats: dict[str, Any] | None = None
        self.vgg_face: Any = None
        self.mnist_gpu: Any = None
        self.custom_faces: dict[str, list[list[list[float]]]] = {}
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

        bx_tr = Tensor(x_tr)
        bx_va = Tensor(x_va)
        self.lab = {
            "dataset": dataset,
            "n_classes": n_classes,
            "x_tr": x_tr,
            "y_tr": y_tr,
            "x_va": x_va,
            "y_va": y_va,
            "bx_tr": bx_tr,
            "bx_va": bx_va,
            "x_all": x_all,
            "y_all": y_raw,
            "scaler": scaler,
            "model": model,
            "optimizer": optimizer,
            "loss_fn": CrossEntropyLoss(label_smoothing=0.02),
            "epoch": 0,
            "grad_health": [],
            "grid_cache": None,
        }
        return self._lab_snapshot(train_loss=None, train_acc=None, grad_norm=0.0)

    def add_lab_point(self, x: float, y: float, label: int) -> dict[str, Any]:
        lab = self.lab
        c = max(0, min(lab["n_classes"] - 1, int(label)))
        lab["x_tr"].append([float(x), float(y)])
        lab["y_tr"].append(c)
        lab["x_all"].append([float(x), float(y)])
        lab["y_all"].append(c)
        lab["bx_tr"] = Tensor(lab["x_tr"])
        lab["grid_cache"] = None
        return self._lab_snapshot(train_loss=None, train_acc=None, grad_norm=0.0)

    def step_lab(self, epochs: int = 3) -> dict[str, Any]:
        lab = self.lab
        model: MLP = lab["model"]
        opt = lab["optimizer"]
        loss_fn: CrossEntropyLoss = lab["loss_fn"]
        bx, y_tr = lab["bx_tr"], lab["y_tr"]

        train_loss = 0.0
        train_acc = 0.0
        grad_norm = 0.0
        model.train(True)
        for _ in range(max(1, min(10, epochs))):
            opt.zero_grad()
            logits = model(bx)
            loss = loss_fn(logits, y_tr)
            loss.backward()
            lab["grad_health"] = analyze_gradient_health(model)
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

        res = 26
        if lab["grid_cache"] is None:
            xs = [p[0] for p in x_all]
            ys = [p[1] for p in x_all]
            xmin, xmax = min(xs) - 0.35, max(xs) + 0.35
            ymin, ymax = min(ys) - 0.35, max(ys) + 0.35
            grid_pts: list[list[float]] = []
            for gy in range(res):
                wy = ymax - (gy / (res - 1)) * (ymax - ymin)
                for gx in range(res):
                    wx = xmin + (gx / (res - 1)) * (xmax - xmin)
                    grid_pts.append([wx, wy])
            lab["grid_cache"] = ([xmin, xmax, ymin, ymax], Tensor(grid_pts))

        bounds, grid_tensor = lab["grid_cache"]

        model.eval()
        with no_grad():
            probs = model(grid_tensor).softmax()
            v_logits = model(lab["bx_va"])
            val_loss = lab["loss_fn"](v_logits, lab["y_va"]).item()
            v_preds = v_logits.argmax(axis=1)
            val_acc = sum(1 for p, t in zip(v_preds, lab["y_va"]) if p == t) / max(
                1, len(lab["y_va"])
            )
            if train_loss is None:
                t_logits = model(lab["bx_tr"])
                train_loss = lab["loss_fn"](t_logits, lab["y_tr"]).item()
                t_preds = t_logits.argmax(axis=1)
                train_acc = sum(1 for p, t in zip(t_preds, lab["y_tr"]) if p == t) / max(
                    1, len(lab["y_tr"])
                )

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
            "grad_health": lab.get("grad_health", []),
            "params": model.num_parameters(),
            "bounds": bounds,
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
            conv_act = model.layers[1](model.layers[0](x))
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
            "image_rgb": img,
            "feature_maps": fmaps,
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

    def transformer_train(self, text: str, steps: int = 45) -> dict[str, Any]:
        clean = text.strip()
        if len(clean) < 6:
            raise ValueError("Please provide at least 6 characters of training text")
        clean = clean[:48]
        chars = sorted(set(clean))
        stoi = {c: i for i, c in enumerate(chars)}
        itos = {i: c for i, c in enumerate(chars)}
        ids = [stoi[c] for c in clean]
        x_seq = [ids[:-1]]
        y_seq = ids[1:]

        block_size = max(16, len(clean))
        model = MiniGPT(
            vocab_size=len(chars),
            block_size=block_size,
            d_model=16,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        n_steps = max(5, min(80, steps))
        opt = AdamW(model.parameters(), lr=0.035, weight_decay=0.0)
        sched = CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.003)
        loss_fn = CrossEntropyLoss()

        losses: list[float] = []
        for _ in range(n_steps):
            opt.zero_grad()
            logits = model(x_seq)
            loss = loss_fn(logits.reshape(-1, len(chars)), y_seq)
            loss.backward()
            clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            losses.append(round(loss.item(), 4))

        model.eval()
        with no_grad():
            final_logits = model(x_seq).reshape(-1, len(chars))
            preds = final_logits.argmax(axis=1)
        acc = sum(1 for p, t in zip(preds, y_seq) if p == t) / max(1, len(y_seq))

        self.gpt = {
            "model": model,
            "stoi": stoi,
            "itos": itos,
            "text": clean,
        }
        return {
            "vocab_size": len(chars),
            "params": model.num_parameters(),
            "final_loss": losses[-1],
            "acc": round(acc, 4),
            "losses": losses,
            "tokens": list(clean[:-1]),
            "attn_maps": model.attention_maps(),
        }

    def transformer_generate(self, prompt: str, max_new: int = 24) -> dict[str, Any]:
        if self.gpt is None:
            self.transformer_train("neural networks learn patterns! ", steps=25)
        assert self.gpt is not None
        model: MiniGPT = self.gpt["model"]
        stoi: dict[str, int] = self.gpt["stoi"]
        itos: dict[int, str] = self.gpt["itos"]

        ctx_chars = [c for c in prompt if c in stoi]
        if not ctx_chars:
            ctx_chars = [self.gpt["text"][0]]
        ids = [stoi[c] for c in ctx_chars]

        model.eval()
        with no_grad():
            for _ in range(max(1, min(40, max_new))):
                window = [ids[-model.block_size:]]
                logits = model(window)
                last_row = logits.reshape(-1, model.vocab_size)
                next_id = last_row.argmax(axis=1)[-1]
                ids.append(next_id)
            model([ids[-min(len(ids), 14):]])
            attn = model.attention_maps()

        out_text = "".join(itos[i] for i in ids)
        vis_tokens = [itos[i] for i in ids[-min(len(ids), 14):]]
        return {
            "generated": out_text,
            "tokens": vis_tokens,
            "attn_maps": attn,
        }

    def csv_train_and_export(
        self, csv_text: str, hidden: int = 24, epochs: int = 45, lang: str = "python"
    ) -> dict[str, Any]:
        x_raw, y_raw, feat_names, class_names = _parse_csv_dataset(csv_text)
        x_tr_raw, y_tr, x_va_raw, y_va = train_val_split(x_raw, y_raw, val_ratio=0.25, seed=42)
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_tr_raw)
        x_va = scaler.transform(x_va_raw)

        model = MLP(
            in_features=len(feat_names),
            hidden_dims=[hidden, hidden],
            out_features=len(class_names),
            activation="gelu",
            layer_norm=True,
            seed=42,
        )
        opt = AdamW(model.parameters(), lr=0.03, weight_decay=1e-3)
        sched = CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-3)
        loss_fn = CrossEntropyLoss(label_smoothing=0.02)

        bx = Tensor(x_tr)
        bv = Tensor(x_va)
        for _ in range(max(10, min(120, epochs))):
            model.train(True)
            opt.zero_grad()
            loss_fn(model(bx), y_tr).backward()
            clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

        model.eval()
        with no_grad():
            tr_preds = model(bx).argmax(axis=1)
            va_logits = model(bv)
            va_preds = va_logits.argmax(axis=1)
            va_loss = loss_fn(va_logits, y_va).item()

        tr_acc = sum(1 for p, t in zip(tr_preds, y_tr) if p == t) / max(1, len(y_tr))
        va_acc = sum(1 for p, t in zip(va_preds, y_va) if p == t) / max(1, len(y_va))
        self.csv_model = {
            "model": model,
            "scaler": scaler,
            "features": feat_names,
            "classes": class_names,
        }
        q_report = quantize_mlp_report(model)
        code = export_mlp_code(model, lang, scaler_mean=scaler.mean, scaler_std=scaler.std)
        return {
            "samples": len(x_raw),
            "features": feat_names,
            "classes": class_names,
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
            "val_loss": round(va_loss, 4),
            "quantization": {
                "fp32_bytes": q_report["fp32_bytes"],
                "int8_bytes": q_report["int8_bytes"],
                "compression_ratio": q_report["compression_ratio"],
                "max_weight_err": q_report["max_weight_err"],
            },
            "exported_code": code,
        }

    def export_active_model(self, source: str, lang: str) -> dict[str, Any]:
        if source == "csv" and self.csv_model is not None:
            model = self.csv_model["model"]
            scaler = self.csv_model["scaler"]
            mean, std = scaler.mean, scaler.std
        elif source == "ocr":
            model = self._ensure_ocr()
            mean, std = None, None
        else:
            model = self.lab["model"]
            scaler = self.lab["scaler"]
            mean, std = scaler.mean, scaler.std

        q_report = quantize_mlp_report(model)
        code = export_mlp_code(model, lang, scaler_mean=mean, scaler_std=std)
        return {
            "quantization": {
                "fp32_bytes": q_report["fp32_bytes"],
                "int8_bytes": q_report["int8_bytes"],
                "compression_ratio": q_report["compression_ratio"],
                "max_weight_err": q_report["max_weight_err"],
            },
            "exported_code": code,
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

        from gpu_pipeline import benchmark_cuda_vs_cpu, get_gpu_status

        gpu_bench = benchmark_cuda_vs_cpu(matrix_size=1024, iters=12)
        return {
            "scalar_sec": round(t_scalar, 4),
            "tensor_sec": round(t_tensor, 4),
            "scalar_sps": round(steps / max(t_scalar, 1e-6), 1),
            "tensor_sps": round(steps / max(t_tensor, 1e-6), 1),
            "speedup": round(t_scalar / max(t_tensor, 1e-6), 1),
            "backend": backend_status(),
            "gpu_status": get_gpu_status(),
            "gpu_bench": gpu_bench,
        }

    def _ensure_face_scratch(self) -> tuple[FaceEncoderScratch, dict[str, Any]]:
        if self.face_scratch is None:
            self.face_scratch = train_face_encoder_scratch(epochs=20, seed=42)
        return self.face_scratch

    def _ensure_face_tf(self):
        if self.face_tf is None:
            from tensorflow_pipeline.face_recognition_tf import FacePipelineTF

            pipe = FacePipelineTF(image_size=24, emb_dim=16)
            stats = pipe.train_synthetic(epochs=24, seed=42)
            self.face_tf = pipe
            self.face_tf_stats = stats
        return self.face_tf, self.face_tf_stats

    def _ensure_mnist_gpu(self):
        if self.mnist_gpu is None:
            from gpu_pipeline import RealMnistCUDA

            self.mnist_gpu = RealMnistCUDA()
        return self.mnist_gpu

    def mnist_train(self, epochs: int = 3) -> dict[str, Any]:
        m = self._ensure_mnist_gpu()
        return m.train(epochs=max(1, min(10, epochs)))

    def mnist_predict(self, pixels: list[float]) -> dict[str, Any]:
        if len(pixels) != 784:
            raise ValueError(f"Expected 784 pixels (28x28), got {len(pixels)}")
        return self._ensure_mnist_gpu().predict_28x28(pixels)

    def mnist_sample(self) -> dict[str, Any]:
        return self._ensure_mnist_gpu().sample_28x28()

    def cnn_inspect_image(self, b64: str) -> dict[str, Any]:
        raw = _decode_b64_bytes(b64)
        img = preprocess_face_bytes(raw, size=16)
        model = self._ensure_cnn()
        with no_grad():
            x = Tensor([img])
            conv_act = model.layers[1](model.layers[0](x))
            pooled = model.layers[2](conv_act)
            logits = model.layers[4](model.layers[3](pooled))
            probs = logits.softmax().data
        fmaps = []
        spatial = 14 * 14
        for ch in range(6):
            raw_fm = conv_act.data[ch * spatial:(ch + 1) * spatial]
            hi = max(max(raw_fm), 1e-6)
            fmaps.append([round(v / hi, 3) for v in raw_fm])
        pred_idx = max(range(4), key=lambda i: probs[i])
        return {
            "true_name": "Uploaded Image",
            "pred_name": _SIGN_NAMES[pred_idx],
            "names": _SIGN_NAMES,
            "probs": [round(p, 4) for p in probs],
            "image_rgb": img,
            "feature_maps": fmaps,
        }

    def _try_vgg_face(self):
        if self.vgg_face is False:
            return None
        if self.vgg_face is None:
            try:
                from gpu_pipeline import FaceNetVGGFace2

                gallery_file = (
                    Path(__file__).resolve().parents[1] / "outputs" / "face_gallery_vgg.json"
                )
                self.vgg_face = FaceNetVGGFace2(gallery_path=gallery_file)
            except (ImportError, OSError):
                self.vgg_face = False
                return None
        return self.vgg_face

    def face_gallery_list(self) -> dict[str, Any]:
        vgg = self._try_vgg_face()
        if vgg is not None:
            return {"enrolled": vgg.list_enrolled()}
        return {
            "enrolled": [
                {"name": name, "preview": self._chw_to_b64_jpeg(img)}
                for name, img in self.custom_faces.items()
            ]
        }

    def face_gallery_remove(self, name: str) -> dict[str, Any]:
        vgg = self._try_vgg_face()
        if vgg is not None:
            vgg.remove_enrolled(name)
        self.custom_faces.pop(name, None)
        return self.face_gallery_list()

    def _ensure_face_cuda(self):
        if self.face_cuda is None:
            from gpu_pipeline import FacePipelineCUDA

            pipe = FacePipelineCUDA(image_size=24, emb_dim=16)
            stats = pipe.train_synthetic(epochs=30, seed=42)
            self.face_cuda = pipe
            self.face_cuda_stats = stats
        return self.face_cuda, self.face_cuda_stats

    def face_train_both(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.face_scratch = train_face_encoder_scratch(epochs=20, seed=42)
        t_scratch = time.perf_counter() - t0
        s_model, s_stats = self.face_scratch

        t1 = time.perf_counter()
        from tensorflow_pipeline.face_recognition_tf import FacePipelineTF

        pipe = FacePipelineTF(image_size=24, emb_dim=16)
        tf_stats = pipe.train_synthetic(epochs=24, seed=42)
        t_tf = time.perf_counter() - t1
        self.face_tf = pipe
        self.face_tf_stats = tf_stats

        t2 = time.perf_counter()
        from gpu_pipeline import FacePipelineCUDA

        c_pipe = FacePipelineCUDA(image_size=24, emb_dim=16)
        c_stats = c_pipe.train_synthetic(epochs=30, seed=42)
        t_cuda = time.perf_counter() - t2
        self.face_cuda = c_pipe
        self.face_cuda_stats = c_stats

        return {
            "names": s_stats["names"],
            "scratch": {
                "params": s_model.num_parameters(),
                "sec": round(t_scratch, 3),
                "mean_same_sim": s_stats["mean_same_sim"],
                "mean_diff_sim": s_stats["mean_diff_sim"],
            },
            "tensorflow": {
                "version": tf_stats["tf_version"],
                "params": tf_stats["params"],
                "sec": round(t_tf, 3),
                "mean_same_sim": tf_stats["mean_same_sim"],
                "mean_diff_sim": tf_stats["mean_diff_sim"],
            },
            "cuda": {
                "device": c_stats["device"],
                "gpu_name": c_stats["gpu_name"],
                "params": c_stats["params"],
                "sec": round(t_cuda, 3),
                "mean_same_sim": c_stats["mean_same_sim"],
                "mean_diff_sim": c_stats["mean_diff_sim"],
            },
        }

    def _resolve_face_input(self, spec: dict[str, Any]) -> tuple[list[list[list[float]]], str]:
        if spec.get("b64"):
            raw = _decode_b64_bytes(spec["b64"])
            bbox = None
            source = "Center Crop"
            try:
                from tensorflow_pipeline.face_recognition_tf import detect_face_bbox_opencv

                bbox = detect_face_bbox_opencv(raw)
                if bbox is not None:
                    source = f"OpenCV Haar Face {bbox}"
            except ImportError:
                pass
            return preprocess_face_bytes(raw, size=24, box=bbox), source

        pid = max(0, min(4, int(spec.get("id", 0))))
        variant = int(spec.get("variant", 0))
        imgs, labels, names = make_synthetic_faces(
            samples_per_id=4, size=24, noise=0.04, seed=100 + variant
        )
        matches = [img for img, lbl in zip(imgs, labels) if lbl == pid]
        return matches[variant % len(matches)], f"Synthetic ({names[pid]} #{variant + 1})"

    def _embed_with_engine(
        self, imgs_chw: list[list[list[list[float]]]], engine: str
    ) -> tuple[list[list[float]], dict[str, list[float]]]:
        if engine == "tensorflow":
            pipe, _ = self._ensure_face_tf()
            embs = [pipe.embed_chw(img) for img in imgs_chw]
            gallery = dict(pipe.gallery)
            for name, c_img in self.custom_faces.items():
                gallery[name] = pipe.embed_chw(c_img)
            return embs, gallery
        if engine == "cuda":
            pipe, _ = self._ensure_face_cuda()
            embs = [pipe.embed_chw(img) for img in imgs_chw]
            gallery = dict(pipe.gallery)
            for name, c_img in self.custom_faces.items():
                gallery[name] = pipe.embed_chw(c_img)
            return embs, gallery

        s_model, s_stats = self._ensure_face_scratch()
        s_model.eval()
        all_imgs = imgs_chw + list(self.custom_faces.values())
        with no_grad():
            flat = s_model(Tensor(all_imgs)).data
        dim = 16
        embs = [flat[i * dim:(i + 1) * dim] for i in range(len(imgs_chw))]
        gallery = dict(s_stats["gallery"])
        offset = len(imgs_chw)
        for idx, name in enumerate(self.custom_faces.keys()):
            k = offset + idx
            gallery[name] = flat[k * dim:(k + 1) * dim]
        return embs, gallery

    def face_enroll(self, name: str, b64: str) -> dict[str, Any]:
        clean_name = "".join(ch for ch in name.strip() if ch.isprintable())[:48] or "Identity"
        if clean_name not in self.custom_faces and len(self.custom_faces) >= 100:
            raise ValueError("Enrolled gallery limit reached (max 100 identities)")
        raw = _decode_b64_bytes(b64)
        vgg = self._try_vgg_face()

        bbox = None
        try:
            from tensorflow_pipeline.face_recognition_tf import detect_face_bbox_opencv

            bbox = detect_face_bbox_opencv(raw)
        except ImportError:
            pass
        face_chw = preprocess_face_bytes(raw, size=24, box=bbox)
        self.custom_faces[clean_name] = face_chw

        if vgg is not None:
            vgg_res = vgg.enroll(clean_name, raw)
            return {
                "enrolled": clean_name,
                "detected_face_box": vgg_res["detected_face_box"],
                "total_custom_identities": vgg_res["total_identities"],
                "preview": vgg_res["preview"],
                "gallery": vgg.list_enrolled(),
            }
        return {
            "enrolled": clean_name,
            "detected_face_box": list(bbox) if bbox is not None else None,
            "total_custom_identities": len(self.custom_faces),
            "preview": self._chw_to_b64_jpeg(face_chw),
            "gallery": self.face_gallery_list()["enrolled"],
        }

    def face_detect_live(self, b64: str, engine: str = "vggface2") -> dict[str, Any]:
        raw = _decode_b64_bytes(b64)
        if engine == "vggface2":
            vgg = self._try_vgg_face()
            if vgg is not None:
                return vgg.detect_live(raw)
            engine = "cuda"

        t0 = time.perf_counter()
        fw = fh = 0
        boxes: list[tuple[int, int, int, int]] = []
        try:
            from tensorflow_pipeline.face_recognition_tf import detect_faces_with_dims_opencv

            fw, fh, boxes = detect_faces_with_dims_opencv(raw)
        except ImportError:
            pass

        if not boxes:
            return {
                "frame_w": fw,
                "frame_h": fh,
                "faces": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

        crops = [preprocess_face_bytes(raw, size=24, box=b) for b in boxes[:3]]
        embs, gallery = self._embed_with_engine(crops, engine)
        detected = []
        for box, emb in zip(boxes[:3], embs):
            best_name, best_emb = max(
                gallery.items(), key=lambda kv: cosine_similarity(emb, kv[1])
            )
            sim = cosine_similarity(emb, best_emb)
            detected.append(
                {
                    "box": list(box),
                    "landmarks": [],
                    "match": best_name,
                    "sim": round(sim, 3),
                    "known": sim >= 0.65,
                }
            )
        return {
            "frame_w": fw,
            "frame_h": fh,
            "faces": detected,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @staticmethod
    def _chw_to_b64_jpeg(img_chw: list[list[list[float]]]) -> str:
        from PIL import Image

        h, w = len(img_chw[0]), len(img_chw[0][0])
        im = Image.new("RGB", (w, h))
        px = im.load()
        for r in range(h):
            for c in range(w):
                px[c, r] = (
                    int(max(0, min(1, img_chw[0][r][c])) * 255),
                    int(max(0, min(1, img_chw[1][r][c])) * 255),
                    int(max(0, min(1, img_chw[2][r][c])) * 255),
                )
        up = im.resize((160, 160), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        up.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def face_verify(self, body: dict[str, Any]) -> dict[str, Any]:
        engine = body.get("engine", "vggface2")
        spec_a = body.get("a", {})
        spec_b = body.get("b", {})
        if engine == "vggface2":
            vgg = self._try_vgg_face()
            if vgg is not None:
                if not spec_a.get("b64") or not spec_b.get("b64"):
                    raise ValueError(
                        "VGGFace2 compares real uploaded or camera photos. "
                        "Upload/snap Face A & Face B (or switch engine for synthetic test)."
                    )
                raw_a = _decode_b64_bytes(spec_a["b64"])
                raw_b = _decode_b64_bytes(spec_b["b64"])
                return vgg.verify_pair(raw_a, raw_b)
            engine = "cuda"

        img_a, src_a = self._resolve_face_input(spec_a if spec_a else {"id": 0, "variant": 0})
        img_b, src_b = self._resolve_face_input(spec_b if spec_b else {"id": 0, "variant": 1})

        embs, gallery = self._embed_with_engine([img_a, img_b], engine)
        emb_a, emb_b = embs[0], embs[1]

        sim = cosine_similarity(emb_a, emb_b)
        dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(emb_a, emb_b)))
        best_a = max(gallery.items(), key=lambda kv: cosine_similarity(emb_a, kv[1]))
        best_b = max(gallery.items(), key=lambda kv: cosine_similarity(emb_b, kv[1]))

        return {
            "engine": engine,
            "similarity": round(sim, 4),
            "distance": round(dist, 4),
            "same_person": sim >= 0.65,
            "src_a": src_a,
            "src_b": src_b,
            "match_a": {"name": best_a[0], "sim": round(cosine_similarity(emb_a, best_a[1]), 4)},
            "match_b": {"name": best_b[0], "sim": round(cosine_similarity(emb_b, best_b[1]), 4)},
            "preview_a": self._chw_to_b64_jpeg(img_a),
            "preview_b": self._chw_to_b64_jpeg(img_b),
            "emb_a": [round(v, 3) for v in emb_a],
            "emb_b": [round(v, 3) for v in emb_b],
        }


def make_handler(state: GuiState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _write_security_headers(self, is_html: bool = False) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Referrer-Policy", "no-referrer")
            if is_html:
                self.send_header("Permissions-Policy", "camera=(self)")
                self.send_header("Content-Security-Policy", _CSP_POLICY)

        def _is_same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            host = self.headers.get("Host", "")
            return bool(host) and urlparse(origin).netloc == host

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._write_security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length < 0:
                raise ValueError("Negative Content-Length header")
            if length > _MAX_REQUEST_BYTES:
                raise _PayloadTooLargeError(
                    f"Request body exceeds {_MAX_REQUEST_BYTES // (1024 * 1024)} MB limit"
                )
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
            elif path == "/api/gpu":
                from gpu_pipeline import get_gpu_status

                self._send_json(get_gpu_status())
            elif path == "/api/mnist/sample":
                with state.lock:
                    self._send_json(state.mnist_sample())
            elif path == "/api/face/gallery":
                with state.lock:
                    self._send_json(state.face_gallery_list())
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._is_same_origin():
                self._send_json(
                    {"error": "Cross-origin request rejected"},
                    status=HTTPStatus.FORBIDDEN,
                )
                return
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
                    elif path == "/api/mnist/train":
                        self._send_json(state.mnist_train(int(body.get("epochs", 3))))
                    elif path == "/api/mnist/predict":
                        self._send_json(state.mnist_predict(body["pixels"]))
                    elif path == "/api/cnn/inspect":
                        self._send_json(
                            state.cnn_inspect(
                                int(body.get("cls", 0)),
                                float(body.get("noise", 0.06)),
                                int(body.get("dx", 0)),
                                int(body.get("dy", 0)),
                            )
                        )
                    elif path == "/api/cnn/inspect_image":
                        self._send_json(state.cnn_inspect_image(body["b64"]))
                    elif path == "/api/lstm/generate":
                        self._send_json(
                            state.lstm_generate(
                                body.get("seed", [0, 2, 4, 7]),
                                int(body.get("length", 16)),
                            )
                        )
                    elif path == "/api/transformer/train":
                        self._send_json(
                            state.transformer_train(
                                str(body.get("text", "")),
                                int(body.get("steps", 25)),
                            )
                        )
                    elif path == "/api/transformer/generate":
                        self._send_json(
                            state.transformer_generate(
                                str(body.get("prompt", "")),
                                int(body.get("max_new", 24)),
                            )
                        )
                    elif path == "/api/csv/train":
                        self._send_json(
                            state.csv_train_and_export(
                                str(body["csv"]),
                                int(body.get("hidden", 24)),
                                int(body.get("epochs", 45)),
                                str(body.get("lang", "python")),
                            )
                        )
                    elif path == "/api/export":
                        self._send_json(
                            state.export_active_model(
                                str(body.get("source", "lab")),
                                str(body.get("lang", "python")),
                            )
                        )
                    elif path == "/api/benchmark":
                        self._send_json(state.run_benchmark())
                    elif path == "/api/face/train":
                        self._send_json(state.face_train_both())
                    elif path == "/api/face/verify":
                        self._send_json(state.face_verify(body))
                    elif path == "/api/face/enroll":
                        self._send_json(
                            state.face_enroll(str(body.get("name", "You")), body["b64"])
                        )
                    elif path == "/api/face/detect_live":
                        self._send_json(
                            state.face_detect_live(
                                body["b64"], str(body.get("engine", "vggface2"))
                            )
                        )
                    elif path == "/api/face/gallery/remove":
                        self._send_json(state.face_gallery_remove(str(body["name"])))
                    else:
                        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except _PayloadTooLargeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception:
                self._send_json(
                    {"error": "Internal processing error"},
                    status=HTTPStatus.INTERNAL_SERVER_ERROR,
                )

        def _serve_file(self, file_path: Path, content_type: str) -> None:
            if not file_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self._write_security_headers(is_html=content_type.startswith("text/html"))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    state = GuiState()
    return ThreadingHTTPServer((host, port), make_handler(state))
