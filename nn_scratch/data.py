"""Data loading, preprocessing, and built-in synthetic datasets."""

from __future__ import annotations

import math
import random
from typing import Iterator, Sequence

from .tensor import Tensor


class StandardScaler:
    """Zero-mean, unit-variance feature standardization."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean: list[float] = []
        self.std: list[float] = []

    def fit(self, x: Sequence[Sequence[float]]) -> StandardScaler:
        n = len(x)
        if n == 0:
            raise ValueError("Cannot fit StandardScaler on empty dataset")
        d = len(x[0])
        self.mean = [sum(row[j] for row in x) / n for j in range(d)]
        self.std = [
            math.sqrt(sum((row[j] - self.mean[j]) ** 2 for row in x) / n) + self.eps
            for j in range(d)
        ]
        return self

    def transform(self, x: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self.mean:
            raise RuntimeError("StandardScaler must be fitted before calling transform")
        return [
            [(row[j] - self.mean[j]) / self.std[j] for j in range(len(row))]
            for row in x
        ]

    def fit_transform(self, x: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(x).transform(x)


class DataLoader:
    """Mini-batch iterator yielding (Tensor batch_x, list batch_y)."""

    def __init__(
        self,
        x: Sequence[Sequence[float]],
        y: Sequence[int] | Sequence[float],
        batch_size: int = 32,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        if len(x) != len(y):
            raise ValueError(f"Mismatched lengths: {len(x)} vs {len(y)}")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.x = [list(map(float, row)) for row in x]
        self.y = list(y)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        n = len(self.x)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[Tensor, list]]:
        indices = list(range(len(self.x)))
        if self.shuffle:
            self._rng.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start:start + self.batch_size]
            if self.drop_last and len(batch_idx) < self.batch_size:
                break
            bx = Tensor([self.x[i] for i in batch_idx])
            by = [self.y[i] for i in batch_idx]
            yield bx, by


def train_val_split(
    x: Sequence[Sequence[float]],
    y: Sequence[int] | Sequence[float],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[list[float]], list, list[list[float]], list]:
    """Split samples into deterministic shuffled training and validation sets."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")
    indices = list(range(len(x)))
    random.Random(seed).shuffle(indices)
    split = max(1, int(len(indices) * (1.0 - val_ratio)))
    train_idx, val_idx = indices[:split], indices[split:]
    x_train = [list(x[i]) for i in train_idx]
    y_train = [y[i] for i in train_idx]
    x_val = [list(x[i]) for i in val_idx]
    y_val = [y[i] for i in val_idx]
    return x_train, y_train, x_val, y_val


def make_xor(
    n_samples: int = 200,
    noise: float = 0.15,
    seed: int = 42,
) -> tuple[list[list[float]], list[int]]:
    """Generate a 2D noisy XOR classification dataset."""
    rng = random.Random(seed)
    x: list[list[float]] = []
    y: list[int] = []
    centers = [(-1.0, -1.0, 0), (1.0, 1.0, 0), (-1.0, 1.0, 1), (1.0, -1.0, 1)]
    for i in range(n_samples):
        cx, cy, label = centers[i % 4]
        x.append([cx + rng.gauss(0.0, noise), cy + rng.gauss(0.0, noise)])
        y.append(label)
    return x, y


def make_moons(
    n_samples: int = 300,
    noise: float = 0.12,
    seed: int = 42,
) -> tuple[list[list[float]], list[int]]:
    """Generate two interleaving half-circles (non-linearly separable)."""
    rng = random.Random(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    x: list[list[float]] = []
    y: list[int] = []
    for i in range(n_out):
        angle = math.pi * i / max(1, n_out - 1)
        x.append([math.cos(angle) + rng.gauss(0.0, noise), math.sin(angle) + rng.gauss(0.0, noise)])
        y.append(0)
    for i in range(n_in):
        angle = math.pi * i / max(1, n_in - 1)
        x.append([
            1.0 - math.cos(angle) + rng.gauss(0.0, noise),
            1.0 - math.sin(angle) - 0.5 + rng.gauss(0.0, noise),
        ])
        y.append(1)
    return x, y


def make_spirals(
    n_samples_per_class: int = 100,
    n_classes: int = 3,
    noise: float = 0.2,
    seed: int = 42,
) -> tuple[list[list[float]], list[int]]:
    """Generate a multi-class 2D spiral dataset."""
    rng = random.Random(seed)
    x: list[list[float]] = []
    y: list[int] = []
    for c in range(n_classes):
        for i in range(n_samples_per_class):
            r = i / max(1, n_samples_per_class - 1)
            theta = c * (2.0 * math.pi / n_classes) + r * 4.2 + rng.gauss(0.0, noise)
            x.append([r * math.sin(theta), r * math.cos(theta)])
            y.append(c)
    return x, y


_DIGIT_TEMPLATES: dict[int, list[str]] = {
    0: [
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
    ],
    1: [
        "...##...",
        "..###...",
        ".####...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        ".######.",
    ],
    2: [
        ".#####..",
        "##...##.",
        ".....##.",
        "....##..",
        "...##...",
        "..##....",
        ".##.....",
        "#######.",
    ],
    3: [
        ".#####..",
        "##...##.",
        ".....##.",
        "..####..",
        ".....##.",
        ".....##.",
        "##...##.",
        ".#####..",
    ],
    4: [
        "....##..",
        "...###..",
        "..#.##..",
        ".#..##..",
        "##..##..",
        "#######.",
        "....##..",
        "....##..",
    ],
    5: [
        "#######.",
        "##......",
        "##......",
        "######..",
        ".....##.",
        ".....##.",
        "##...##.",
        ".#####..",
    ],
    6: [
        "..####..",
        ".##.....",
        "##......",
        "######..",
        "##...##.",
        "##...##.",
        "##...##.",
        ".#####..",
    ],
    7: [
        "#######.",
        ".....##.",
        "....##..",
        "...##...",
        "..##....",
        "..##....",
        "..##....",
        "..##....",
    ],
    8: [
        ".#####..",
        "##...##.",
        "##...##.",
        ".#####..",
        "##...##.",
        "##...##.",
        "##...##.",
        ".#####..",
    ],
    9: [
        ".#####..",
        "##...##.",
        "##...##.",
        ".######.",
        ".....##.",
        ".....##.",
        "....##..",
        ".####...",
    ],
}


def make_digits(
    n_samples_per_class: int = 35,
    noise: float = 0.18,
    seed: int = 42,
) -> tuple[list[list[float]], list[int]]:
    """Generate an 8x8 grayscale handwritten-style digit dataset (classes 0-9)."""
    rng = random.Random(seed)
    x: list[list[float]] = []
    y: list[int] = []
    for digit, grid in _DIGIT_TEMPLATES.items():
        base = [[1.0 if ch == "#" else 0.0 for ch in row] for row in grid]
        for _ in range(n_samples_per_class):
            dx = rng.choice((-1, 0, 0, 0, 1))
            dy = rng.choice((-1, 0, 0, 0, 1))
            contrast = rng.uniform(0.8, 1.0)
            sample: list[float] = []
            for r in range(8):
                for c in range(8):
                    sr, sc = r - dy, c - dx
                    val = base[sr][sc] if (0 <= sr < 8 and 0 <= sc < 8) else 0.0
                    val = val * contrast + rng.gauss(0.0, noise)
                    sample.append(min(1.0, max(0.0, val)))
            x.append(sample)
            y.append(digit)
    return x, y
