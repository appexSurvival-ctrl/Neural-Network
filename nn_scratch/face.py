"""Siamese CNN Face Embedding & Verification pipeline in nn_scratch."""

from __future__ import annotations

import io
import math
import random
from typing import Sequence

from PIL import Image

from .cnn import Conv2D, Flatten, MaxPool2D
from .losses import CosineContrastiveLoss
from .nn import Linear, Module, ReLU, Sequential
from .optim import AdamW
from .tensor import Tensor, no_grad


def cosine_similarity(a: Sequence[float], b: Sequence[float], eps: float = 1e-8) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a) + eps)
    nb = math.sqrt(sum(y * y for y in b) + eps)
    return dot / (na * nb)


def preprocess_face_bytes(
    raw_bytes: bytes, size: int = 24, box: tuple[int, int, int, int] | None = None
) -> list[list[list[float]]]:
    """Decode image bytes, optionally crop to (x, y, w, h), resize, and return (3, H, W)."""
    if len(raw_bytes) > 16 * 1024 * 1024:
        raise ValueError("Image payload exceeds 16 MB limit")
    Image.MAX_IMAGE_PIXELS = 25_000_000
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        img = opened.convert("RGB")
    if box is not None:
        x, y, w, h = box
        img = img.crop((x, y, x + w, y + h))
    else:
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))

    resized = img.resize((size, size), Image.Resampling.BILINEAR)
    px = resized.load()
    tensor_rgb = [[[0.0] * size for _ in range(size)] for _ in range(3)]
    for r in range(size):
        for c in range(size):
            rv, gv, bv = px[c, r]
            tensor_rgb[0][r][c] = rv / 255.0
            tensor_rgb[1][r][c] = gv / 255.0
            tensor_rgb[2][r][c] = bv / 255.0
    return tensor_rgb


_IDENTITY_SPECS = [
    {
        "name": "Alice", "skin": (0.92, 0.75, 0.65),
        "hair": (0.18, 0.12, 0.10), "glasses": False, "smile": 1.0, "eye_dx": 3.5,
    },
    {
        "name": "Bob", "skin": (0.76, 0.56, 0.44),
        "hair": (0.55, 0.25, 0.12), "glasses": True, "smile": 0.4, "eye_dx": 4.2,
    },
    {
        "name": "Clara", "skin": (0.48, 0.32, 0.24),
        "hair": (0.08, 0.08, 0.10), "glasses": False, "smile": 1.2, "eye_dx": 3.2,
    },
    {
        "name": "David", "skin": (0.88, 0.72, 0.56),
        "hair": (0.85, 0.70, 0.30), "glasses": True, "smile": -0.3, "eye_dx": 3.8,
    },
    {
        "name": "Elena", "skin": (0.64, 0.45, 0.36),
        "hair": (0.30, 0.14, 0.22), "glasses": False, "smile": 0.8, "eye_dx": 4.0,
    },
]


def make_synthetic_faces(
    samples_per_id: int = 8,
    size: int = 24,
    noise: float = 0.04,
    seed: int = 42,
) -> tuple[list[list[list[list[float]]]], list[int], list[str]]:
    """Generate distinct multi-identity 24x24 RGB synthetic face portraits."""
    rng = random.Random(seed)
    images: list[list[list[list[float]]]] = []
    labels: list[int] = []
    names = [str(sp["name"]) for sp in _IDENTITY_SPECS]

    for pid, spec in enumerate(_IDENTITY_SPECS):
        sr, sg, sb = spec["skin"]
        hr, hg, hb = spec["hair"]
        glasses = bool(spec["glasses"])
        smile = float(spec["smile"])
        eye_dx = float(spec["eye_dx"])

        for _ in range(samples_per_id):
            dx = rng.choice((-1, 0, 0, 1))
            dy = rng.choice((-1, 0, 0, 1))
            bright = rng.uniform(0.9, 1.08)
            img = [
                [[0.12 + rng.gauss(0.0, noise) for _ in range(size)] for _ in range(size)]
                for _ in range(3)
            ]
            cx0 = (size - 1) / 2.0 + dx
            cy0 = (size - 1) / 2.0 + dy

            for y in range(size):
                for x in range(size):
                    rx = x - cx0
                    ry = y - cy0
                    # Head ellipse
                    head_d = (rx / 7.5) ** 2 + (ry / 9.0) ** 2
                    if head_d > 1.0:
                        continue
                    r, g, b = sr, sg, sb
                    # Hair cap
                    if ry < -3.8 + 0.08 * rx * rx:
                        r, g, b = hr, hg, hb
                    # Eyes
                    left_eye = math.hypot(rx + eye_dx, ry + 1.5)
                    right_eye = math.hypot(rx - eye_dx, ry + 1.5)
                    if left_eye < 1.3 or right_eye < 1.3:
                        r, g, b = 0.08, 0.08, 0.1
                    # Glasses frame
                    if glasses and (1.5 <= left_eye <= 2.3 or 1.5 <= right_eye <= 2.3):
                        r, g, b = 0.12, 0.22, 0.35
                    # Mouth
                    mouth_y = 3.8 - smile * (1.0 - (rx / 3.2) ** 2)
                    if abs(rx) <= 3.0 and abs(ry - mouth_y) < 0.75:
                        r, g, b = 0.65, 0.22, 0.24

                    img[0][y][x] = min(1.0, max(0.0, r * bright + rng.gauss(0.0, noise)))
                    img[1][y][x] = min(1.0, max(0.0, g * bright + rng.gauss(0.0, noise)))
                    img[2][y][x] = min(1.0, max(0.0, b * bright + rng.gauss(0.0, noise)))
            images.append(img)
            labels.append(pid)
    return images, labels, names


class FaceEncoderScratch(Module):
    """Pure-Python CNN encoder mapping (B, 3, 24, 24) faces to L2-normalized embeddings."""

    def __init__(self, emb_dim: int = 16, seed: int = 42) -> None:
        super().__init__()
        self.backbone = Sequential(
            Conv2D(3, 6, kernel_size=3, stride=1, padding=1, seed=seed),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Conv2D(6, 10, kernel_size=3, stride=1, padding=1, seed=seed + 1),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Flatten(),
            Linear(10 * 6 * 6, emb_dim, init="xavier", seed=seed + 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.backbone(x).l2_normalize()


def train_face_encoder_scratch(epochs: int = 24, seed: int = 42) -> tuple[FaceEncoderScratch, dict]:
    """Train FaceEncoderScratch via Siamese CosineContrastiveLoss on synthetic portraits."""
    imgs, labels, names = make_synthetic_faces(samples_per_id=6, noise=0.04, seed=seed)
    by_id: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_id.setdefault(lbl, []).append(idx)

    rng = random.Random(seed)
    model = FaceEncoderScratch(emb_dim=16, seed=seed)
    opt = AdamW(model.parameters(), lr=0.015, weight_decay=1e-4)
    loss_fn = CosineContrastiveLoss(margin=0.2)

    losses: list[float] = []
    for _ in range(epochs):
        pa, pb, ys = [], [], []
        for pid in range(len(names)):
            pool = by_id[pid]
            i1, i2 = rng.sample(pool, 2)
            pa.append(imgs[i1])
            pb.append(imgs[i2])
            ys.append(1)

            other_id = rng.choice([k for k in range(len(names)) if k != pid])
            pa.append(imgs[rng.choice(pool)])
            pb.append(imgs[rng.choice(by_id[other_id])])
            ys.append(0)

        opt.zero_grad()
        ea = model(Tensor(pa))
        eb = model(Tensor(pb))
        loss = loss_fn(ea, eb, ys)
        loss.backward()
        opt.step()
        losses.append(round(loss.item(), 4))

    model.eval()
    # Evaluate same-vs-different separation
    with no_grad():
        embs = model(Tensor(imgs))
    dim = 16
    same_sims, diff_sims = [], []
    for i in range(len(imgs)):
        ei = embs.data[i * dim:(i + 1) * dim]
        for j in range(i + 1, len(imgs)):
            ej = embs.data[j * dim:(j + 1) * dim]
            sim = cosine_similarity(ei, ej)
            if labels[i] == labels[j]:
                same_sims.append(sim)
            else:
                diff_sims.append(sim)

    gallery = {
        name: embs.data[by_id[pid][0] * dim:(by_id[pid][0] + 1) * dim]
        for pid, name in enumerate(names)
    }
    return model, {
        "losses": losses,
        "mean_same_sim": round(sum(same_sims) / max(1, len(same_sims)), 4),
        "mean_diff_sim": round(sum(diff_sims) / max(1, len(diff_sims)), 4),
        "gallery": gallery,
        "names": names,
        "sample_images": {name: imgs[by_id[pid][0]] for pid, name in enumerate(names)},
    }
