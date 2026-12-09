"""Real 60,000-sample MNIST Handwritten Digit CNN trained on NVIDIA RTX CUDA."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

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
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        ).to(self.device)
        self.trained = False
        self.test_acc = 0.0
        self.train_sec = 0.0
        self.samples_x = None
        self.samples_y = None

    def _load_mnist_arrays(self):
        import numpy as np

        cache_file = Path(__file__).resolve().parents[1] / "outputs" / "mnist_cache.npz"
        if cache_file.exists():
            data = np.load(cache_file)
            return data["x_tr"], data["y_tr"], data["x_te"], data["y_te"]

        from tensorflow import keras

        (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te)
        return x_tr, y_tr, x_te, y_te

    def train(self, epochs: int = 3, batch_size: int = 256) -> dict[str, Any]:
        torch = self.torch
        t0 = time.perf_counter()
        x_tr_np, y_tr_np, x_te_np, y_te_np = self._load_mnist_arrays()

        x_tr = torch.from_numpy(x_tr_np).float().unsqueeze(1).div(255.0).to(self.device)
        y_tr = torch.from_numpy(y_tr_np).long().to(self.device)
        x_te = torch.from_numpy(x_te_np).float().unsqueeze(1).div(255.0).to(self.device)
        y_te = torch.from_numpy(y_te_np).long().to(self.device)

        self.samples_x = x_te_np[:100]
        self.samples_y = y_te_np[:100]

        opt = torch.optim.AdamW(self.model.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss()

        n = x_tr.shape[0]
        self.model.train()
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                opt.zero_grad()
                logits = self.model(x_tr[idx])
                loss = loss_fn(logits, y_tr[idx])
                loss.backward()
                opt.step()
                last_loss = float(loss.item())

        self.model.eval()
        with torch.no_grad():
            preds = self.model(x_te).argmax(dim=-1)
            acc = float((preds == y_te).float().mean().item())
        if self.device.type == "cuda":
            torch.cuda.synchronize()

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

    def predict_28x28(self, grid_784: list[float]) -> dict[str, Any]:
        if not self.trained:
            self.train(epochs=3)
        torch = self.torch
        self.model.eval()
        x = torch.tensor(grid_784, dtype=torch.float32, device=self.device).reshape(1, 1, 28, 28)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=-1)[0].cpu().tolist()
        pred = max(range(10), key=lambda i: probs[i])
        return {"pred": pred, "probs": [round(p, 5) for p in probs], "device": str(self.device)}

    def sample_28x28(self) -> dict[str, Any]:
        import random

        if not self.trained:
            self.train(epochs=3)
        assert self.samples_x is not None and self.samples_y is not None
        idx = random.randrange(len(self.samples_x))
        pixels = (self.samples_x[idx].astype("float32") / 255.0).ravel().tolist()
        return {"pixels": [round(v, 4) for v in pixels], "label": int(self.samples_y[idx])}
