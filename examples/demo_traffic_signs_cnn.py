"""Demo 3: Traffic Sign Classification with a Pure-Python CNN (Conv2D + MaxPool2D)."""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_scratch import (  # noqa: E402
    AdamW,
    Conv2D,
    CosineAnnealingLR,
    CrossEntropyLoss,
    Flatten,
    Linear,
    MaxPool2D,
    ReLU,
    Sequential,
    Tensor,
    no_grad,
)
from nn_scratch.trainer import TrainHistory, sparkline  # noqa: E402
from nn_scratch.viz import save_loss_plot  # noqa: E402

SIGN_NAMES = ["STOP", "YIELD", "SPEED_LIMIT", "TURN_RIGHT"]


def _make_traffic_signs(
    n_per_class: int = 20, noise: float = 0.08, seed: int = 42
) -> tuple[list[list[list[list[float]]]], list[int]]:
    """Generate synthetic 16x16 RGB (3x16x16) traffic sign images across 4 classes."""
    rng = random.Random(seed)
    images: list[list[list[list[float]]]] = []
    labels: list[int] = []
    sz = 16
    for cls in range(4):
        for _ in range(n_per_class):
            dx = rng.choice((-1, 0, 0, 1))
            dy = rng.choice((-1, 0, 0, 1))
            img = [
                [[0.1 + rng.gauss(0.0, noise) for _ in range(sz)] for _ in range(sz)]
                for _ in range(3)
            ]
            for y in range(sz):
                for x in range(sz):
                    cx = (x - dx) - 7.5
                    cy = (y - dy) - 7.5
                    dist = math.hypot(cx, cy)
                    if cls == 0:  # STOP: red octagon-like badge with white bar
                        if abs(cx) + abs(cy) <= 7.5 and max(abs(cx), abs(cy)) <= 5.5:
                            r, g, b = (0.95, 0.95, 0.95) if abs(cy) < 1.2 else (0.9, 0.12, 0.12)
                        else:
                            continue
                    elif cls == 1:  # YIELD: yellow inverted triangle
                        if -4.5 <= cy <= 5.5 and abs(cx) <= (5.5 - cy) * 0.65:
                            r, g, b = (0.95, 0.78, 0.1)
                        else:
                            continue
                    elif cls == 2:  # SPEED_LIMIT: red ring + white center
                        if 3.8 <= dist <= 6.2:
                            r, g, b = (0.9, 0.15, 0.15)
                        elif dist < 3.8:
                            r, g, b = (0.95, 0.95, 0.95)
                        else:
                            continue
                    else:  # TURN_RIGHT: blue circle + white right-pointing chevron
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
            images.append(img)
            labels.append(cls)
    return images, labels


def main() -> None:
    imgs, y = _make_traffic_signs(n_per_class=20, noise=0.08, seed=7)
    idx = list(range(len(imgs)))
    random.Random(7).shuffle(idx)
    split = int(0.8 * len(idx))
    tr_idx, va_idx = idx[:split], idx[split:]

    x_tr = [imgs[i] for i in tr_idx]
    y_tr = [y[i] for i in tr_idx]
    x_va = Tensor([imgs[i] for i in va_idx])
    y_va = [y[i] for i in va_idx]

    # (B, 3, 16, 16) -> Conv(6, 3x3) (B, 6, 14, 14) -> Pool2 (B, 6, 7, 7) -> Flatten(294) -> 4
    model = Sequential(
        Conv2D(3, 6, kernel_size=3, stride=1, padding=0, seed=42),
        ReLU(),
        MaxPool2D(kernel_size=2, stride=2),
        Flatten(),
        Linear(6 * 7 * 7, 4, init="xavier", seed=42),
    )
    print(f"Traffic-Sign CNN parameters: {model.num_parameters():,}")

    epochs = 18
    opt = AdamW(model.parameters(), lr=0.02, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-3)
    loss_fn = CrossEntropyLoss()
    history = TrainHistory()

    batch_size = 16
    for epoch in range(1, epochs + 1):
        model.train(True)
        order = list(range(len(x_tr)))
        random.Random(epoch).shuffle(order)
        tr_loss = tr_ok = 0
        for start in range(0, len(order), batch_size):
            b_idx = order[start:start + batch_size]
            bx = Tensor([x_tr[i] for i in b_idx])
            by = [y_tr[i] for i in b_idx]
            opt.zero_grad()
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(by)
            tr_ok += sum(1 for p, t in zip(logits.argmax(axis=1), by) if p == t)

        sched.step()
        model.eval()
        with no_grad():
            v_logits = model(x_va)
            v_loss = loss_fn(v_logits, y_va).item()
            v_acc = sum(1 for p, t in zip(v_logits.argmax(axis=1), y_va) if p == t) / len(y_va)

        history.train_loss.append(tr_loss / len(x_tr))
        history.train_acc.append(tr_ok / len(x_tr))
        history.val_loss.append(v_loss)
        history.val_acc.append(v_acc)
        if epoch in (1, 6, 12, epochs):
            print(
                f"Epoch {epoch:2d}/{epochs} | loss={history.train_loss[-1]:.4f} "
                f"acc={history.train_acc[-1]:.3f} | val_acc={v_acc:.3f} | "
                f"{sparkline(history.train_loss)}"
            )

    out_path = save_loss_plot(history, ROOT / "outputs" / "traffic_cnn_metrics.png", "Traffic CNN")
    print(f"Saved CNN training curves to {out_path}")


if __name__ == "__main__":
    main()
