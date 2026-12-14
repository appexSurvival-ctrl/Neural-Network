"""Real 60,000-sample MNIST Handwritten Digit CNN trained on NVIDIA RTX CUDA."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

from PIL import Image

from nn_scratch.image_utils import decode_rgb_image_bytes

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if "KERAS_HOME" not in os.environ:
    _user_keras = Path.home() / ".keras" / "keras.json"
    if _user_keras.exists():
        try:
            _user_keras.read_bytes()
        except OSError:
            os.environ["KERAS_HOME"] = str(
                Path(__file__).resolve().parents[1] / "outputs" / ".keras"
            )

_OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"


class RealMnistCUDA:
    """PyTorch CUDA CNN trained on real human handwritten MNIST digits (28x28)."""

    def __init__(self) -> None:
        import torch
        import torch.nn as nn

        self.torch = torch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        ).to(self.device)
        self.trained = False
        self.test_acc = 0.0
        self.train_sec = 0.0
        self.samples_x = None
        self.samples_y = None
        self._x_te_all = None
        self._y_te_all = None
        self._load_cached_weights()

    def _checkpoint_path(self) -> Path:
        return _OUTPUTS_DIR / "mnist_cnn.pt"

    def _load_cached_weights(self) -> None:
        ckpt = self._checkpoint_path()
        cache_file = _OUTPUTS_DIR / "mnist_cache.npz"
        if not ckpt.exists() or not cache_file.exists():
            return
        try:
            import numpy as np

            state = self.torch.load(ckpt, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            data = np.load(cache_file)
            self._x_te_all = data["x_te"]
            self._y_te_all = data["y_te"]
            self.samples_x = self._x_te_all[:200]
            self.samples_y = self._y_te_all[:200]
            self.trained = True
        except (OSError, RuntimeError, KeyError):
            self.trained = False

    def _load_mnist_arrays(self):
        import numpy as np

        cache_file = _OUTPUTS_DIR / "mnist_cache.npz"
        if cache_file.exists():
            data = np.load(cache_file)
            return data["x_tr"], data["y_tr"], data["x_te"], data["y_te"]

        from tensorflow import keras

        (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te)
        return x_tr, y_tr, x_te, y_te

    def _augment_batch(self, bx):
        """Apply fast GPU-native affine jitter and stroke thickness variation."""
        import math

        torch = self.torch
        F = torch.nn.functional
        bsz = bx.shape[0]
        angles = (torch.rand(bsz, device=self.device) * 28.0 - 14.0) * (math.pi / 180.0)
        scales = torch.empty(bsz, device=self.device).uniform_(0.82, 1.16)
        tx = torch.empty(bsz, device=self.device).uniform_(-0.12, 0.12)
        ty = torch.empty(bsz, device=self.device).uniform_(-0.12, 0.12)

        cos_a = torch.cos(angles) / scales
        sin_a = torch.sin(angles) / scales
        theta = torch.stack(
            [
                torch.stack([cos_a, -sin_a, tx], dim=-1),
                torch.stack([sin_a, cos_a, ty], dim=-1),
            ],
            dim=1,
        )
        grid = F.affine_grid(theta, bx.size(), align_corners=False)
        aug = F.grid_sample(bx, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        # Mild random dilation / erosion teaches both thin (1px) and thick (3px) strokes
        if torch.rand(1).item() < 0.35:
            dil = F.max_pool2d(aug, kernel_size=3, stride=1, padding=1)
            alpha = torch.rand(bsz, 1, 1, 1, device=self.device) * 0.4
            aug = aug * (1.0 - alpha) + dil * alpha
        elif torch.rand(1).item() < 0.35:
            ero = -F.max_pool2d(-aug, kernel_size=3, stride=1, padding=1)
            alpha = torch.rand(bsz, 1, 1, 1, device=self.device) * 0.4
            aug = aug * (1.0 - alpha) + ero * alpha
        return aug.clamp(0.0, 1.0)

    def train(self, epochs: int = 5, batch_size: int = 256) -> dict[str, Any]:
        torch = self.torch
        t0 = time.perf_counter()
        x_tr_np, y_tr_np, x_te_np, y_te_np = self._load_mnist_arrays()

        x_tr = torch.from_numpy(x_tr_np).float().unsqueeze(1).div(255.0).to(self.device)
        y_tr = torch.from_numpy(y_tr_np).long().to(self.device)
        x_te = torch.from_numpy(x_te_np).float().unsqueeze(1).div(255.0).to(self.device)
        y_te = torch.from_numpy(y_te_np).long().to(self.device)

        self._x_te_all = x_te_np
        self._y_te_all = y_te_np
        self.samples_x = x_te_np[:200]
        self.samples_y = y_te_np[:200]

        opt = torch.optim.AdamW(self.model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        loss_fn = torch.nn.CrossEntropyLoss()

        n = x_tr.shape[0]
        self.model.train()
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                bx = self._augment_batch(x_tr[idx])
                opt.zero_grad()
                logits = self.model(bx)
                loss = loss_fn(logits, y_tr[idx])
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
            sched.step()

        self.model.eval()
        with torch.no_grad():
            preds = self.model(x_te).argmax(dim=-1)
            acc = float((preds == y_te).float().mean().item())
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        ckpt = self._checkpoint_path()
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), ckpt)

        self.trained = True
        self.test_acc = round(acc, 4)
        self.train_sec = round(time.perf_counter() - t0, 2)
        return {
            "dataset": "Real MNIST (60,000 train / 10,000 test handwritten digits)",
            "device": str(self.device),
            "epochs": epochs,
            "train_sec": self.train_sec,
            "test_acc": self.test_acc,
            "final_loss": round(last_loss, 4),
            "params": sum(p.numel() for p in self.model.parameters()),
        }

    @staticmethod
    def _normalize_digit_array(arr) -> list[float]:
        """Scale foreground digit to a 20x20 box and align center-of-mass to (13.5, 13.5)."""
        import numpy as np

        hi = float(arr.max())
        if hi <= 0.05:
            return [0.0] * 784
        if hi < 0.99:
            arr = np.clip(arr / hi, 0.0, 1.0)

        ys, xs = np.nonzero(arr > 0.12)
        if len(xs) == 0:
            ys, xs = np.nonzero(arr > 0.05)
        if len(xs) == 0:
            return [0.0] * 784

        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        ch, cw = y1 - y0 + 1, x1 - x0 + 1

        if arr.shape == (28, 28) and 17 <= max(ch, cw) <= 22:
            mass = float(arr.sum())
            gy, gx = np.mgrid[0:28, 0:28]
            cy = float((gy * arr).sum() / mass)
            cx = float((gx * arr).sum() / mass)
            if abs(cx - 13.5) <= 1.2 and abs(cy - 13.5) <= 1.2:
                return [round(float(v), 4) for v in arr.ravel().tolist()]

        crop = arr[y0:y1 + 1, x0:x1 + 1]
        scale = 20.0 / max(ch, cw)
        nw = max(1, min(20, int(round(cw * scale))))
        nh = max(1, min(20, int(round(ch * scale))))
        pil_crop = Image.fromarray((crop * 255).astype("uint8"), mode="L").resize(
            (nw, nh), Image.Resampling.BILINEAR
        )
        sub = np.asarray(pil_crop, dtype=np.float32) / 255.0
        sub_hi = float(sub.max())
        if 0.05 < sub_hi < 0.99:
            sub = np.clip(sub / sub_hi, 0.0, 1.0)
        canvas = np.zeros((28, 28), dtype=np.float32)
        ox = (28 - nw) // 2
        oy = (28 - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = sub

        mass = float(canvas.sum())
        if mass > 1e-4:
            gy, gx = np.mgrid[0:28, 0:28]
            cy = float((gy * canvas).sum() / mass)
            cx = float((gx * canvas).sum() / mass)
            dx = int(round(13.5 - cx))
            dy = int(round(13.5 - cy))
            shifted = np.zeros_like(canvas)
            sx0, sx1 = max(0, dx), min(28, 28 + dx)
            sy0, sy1 = max(0, dy), min(28, 28 + dy)
            if sx1 > sx0 and sy1 > sy0:
                shifted[sy0:sy1, sx0:sx1] = canvas[sy0 - dy:sy1 - dy, sx0 - dx:sx1 - dx]
                canvas = shifted
        return [round(float(v), 4) for v in canvas.ravel().tolist()]

    def predict_28x28(self, grid_784: list[float]) -> dict[str, Any]:
        import numpy as np

        if not self.trained:
            self.train(epochs=5)
        torch = self.torch
        t0 = time.perf_counter()
        norm_grid = self._normalize_digit_array(
            np.asarray(grid_784, dtype=np.float32).reshape(28, 28)
        )
        self.model.eval()
        x = torch.tensor(norm_grid, dtype=torch.float32, device=self.device).reshape(1, 1, 28, 28)
        with torch.no_grad():
            conv1_relu = self.model[1](self.model[0](x))
            cur = conv1_relu
            for layer in list(self.model)[2:]:
                cur = layer(cur)
            probs = torch.softmax(cur, dim=-1)[0].cpu().tolist()

            # Pick the 8 highest-energy Conv1 28x28 feature maps for inspection
            acts = conv1_relu[0]  # (32, 28, 28)
            energies = acts.mean(dim=(1, 2))
            top_filters = torch.topk(energies, k=min(8, acts.shape[0])).indices.tolist()
            fmaps: list[list[float]] = []
            for ch in top_filters:
                fm = acts[ch].cpu()
                hi = float(fm.max().item())
                if hi > 1e-6:
                    fm = fm / hi
                fmaps.append([round(float(v), 3) for v in fm.reshape(-1).tolist()])

        ranked = sorted(range(10), key=lambda i: probs[i], reverse=True)
        return {
            "pred": ranked[0],
            "probs": [round(p, 5) for p in probs],
            "top3": [{"digit": d, "prob": round(probs[d], 4)} for d in ranked[:3]],
            "feature_maps": fmaps,
            "filter_indices": top_filters,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "device": str(self.device),
        }

    def predict_image_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        """Preprocess a photographed handwritten digit (auto-invert, crop, center) and predict."""
        import numpy as np

        img = decode_rgb_image_bytes(raw_bytes).convert("L")
        arr = np.asarray(img, dtype=np.float32) / 255.0

        # Auto-invert light paper backgrounds to white-on-black MNIST convention
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        inverted = float(border.mean()) > 0.5
        if inverted:
            arr = 1.0 - arr

        lo, hi = float(np.percentile(arr, 10)), float(np.percentile(arr, 99.5))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
        arr[arr < 0.22] = 0.0
        grid = self._normalize_digit_array(arr)

        res = self.predict_28x28(grid)
        res["pixels"] = grid
        res["inverted"] = inverted
        return res

    def sample_28x28(self) -> dict[str, Any]:
        import random

        if not self.trained:
            self.train(epochs=5)
        assert self.samples_x is not None and self.samples_y is not None
        idx = random.randrange(len(self.samples_x))
        pixels = (self.samples_x[idx].astype("float32") / 255.0).ravel().tolist()
        return {"pixels": [round(v, 4) for v in pixels], "label": int(self.samples_y[idx])}

    def evaluate_test_gallery(self, count: int = 12) -> dict[str, Any]:
        """Evaluate accuracy across the 10k MNIST test split and return sample cards."""
        import random

        if not self.trained:
            self.train(epochs=5)
        if self._x_te_all is None or self._y_te_all is None:
            _, _, x_te_np, y_te_np = self._load_mnist_arrays()
            self._x_te_all = x_te_np
            self._y_te_all = y_te_np

        torch = self.torch
        t0 = time.perf_counter()
        self.model.eval()
        x_te = (
            torch.from_numpy(self._x_te_all).float().unsqueeze(1).div(255.0).to(self.device)
        )
        y_te = torch.from_numpy(self._y_te_all).long().to(self.device)
        with torch.no_grad():
            probs_all = torch.softmax(self.model(x_te), dim=-1)
            confs, preds = probs_all.max(dim=-1)
            acc = float((preds == y_te).float().mean().item())
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        eval_ms = round((time.perf_counter() - t0) * 1000, 1)

        preds_list = preds.cpu().tolist()
        confs_list = confs.cpu().tolist()
        n_total = len(preds_list)
        picks = random.sample(range(n_total), min(count, n_total))
        cards = []
        for idx in picks:
            true_lbl = int(self._y_te_all[idx])
            pred_lbl = int(preds_list[idx])
            px = (self._x_te_all[idx].astype("float32") / 255.0).ravel().tolist()
            cards.append(
                {
                    "pixels": [round(v, 3) for v in px],
                    "true_label": true_lbl,
                    "pred": pred_lbl,
                    "conf": round(float(confs_list[idx]), 4),
                    "correct": pred_lbl == true_lbl,
                }
            )
        return {
            "total_tested": n_total,
            "test_acc": round(acc, 4),
            "eval_ms": eval_ms,
            "device": str(self.device),
            "samples": cards,
        }
