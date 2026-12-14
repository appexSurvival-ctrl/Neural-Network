"""High-level training loop with early stopping, checkpointing, and live sparklines."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Optional

from .data import DataLoader
from .nn import Module
from .optim import Optimizer, clip_grad_norm_
from .tensor import Tensor, no_grad

_SPARKS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], width: int = 24) -> str:
    """Render a sequence of floats as a compact Unicode sparkline."""
    if not values:
        return ""
    pts = values[-width:]
    lo, hi = min(pts), max(pts)
    span = hi - lo
    if span < 1e-12:
        return _SPARKS[3] * len(pts)
    return "".join(
        _SPARKS[min(len(_SPARKS) - 1, int((v - lo) / span * (len(_SPARKS) - 1)))]
        for v in pts
    )


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    grad_norm: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)


def accuracy_from_logits(logits: Tensor, targets: list[int]) -> float:
    preds = logits.argmax(axis=1)
    correct = sum(1 for p, t in zip(preds, targets) if p == t)
    return correct / max(1, len(targets))


class Trainer:
    """Clean training harness with gradient clipping, LR scheduling, and best-model restore."""

    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        loss_fn: Callable[[Tensor, list[int]], Tensor],
        scheduler: Optional[object] = None,
        max_grad_norm: float = 5.0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self.max_grad_norm = max_grad_norm
        self.best_state: dict | None = None
        self.best_val_loss: float = float("inf")

    def evaluate(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        with no_grad():
            for bx, by in loader:
                logits = self.model(bx)
                loss = self.loss_fn(logits, by)
                bs = len(by)
                total_loss += loss.item() * bs
                preds = logits.argmax(axis=1)
                total_correct += sum(1 for p, t in zip(preds, by) if p == t)
                total_samples += bs
        return total_loss / max(1, total_samples), total_correct / max(1, total_samples)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        patience: int = 0,
        log_every: int = 10,
        restore_best: bool = True,
    ) -> TrainHistory:
        history = TrainHistory()
        wait = 0

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            self.model.train(True)
            running_loss = 0.0
            running_correct = 0
            total_samples = 0
            grad_norms: list[float] = []

            for bx, by in train_loader:
                self.optimizer.zero_grad()
                logits = self.model(bx)
                loss = self.loss_fn(logits, by)
                loss.backward()
                gn = clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                grad_norms.append(gn)
                self.optimizer.step()

                bs = len(by)
                running_loss += loss.item() * bs
                preds = logits.argmax(axis=1)
                running_correct += sum(1 for p, t in zip(preds, by) if p == t)
                total_samples += bs

            train_loss = running_loss / max(1, total_samples)
            train_acc = running_correct / max(1, total_samples)
            avg_gn = sum(grad_norms) / max(1, len(grad_norms))
            current_lr = self.optimizer.lr

            if self.scheduler is not None:
                self.scheduler.step()

            history.train_loss.append(train_loss)
            history.train_acc.append(train_acc)
            history.lr.append(current_lr)
            history.grad_norm.append(avg_gn)

            if val_loader is not None:
                val_loss, val_acc = self.evaluate(val_loader)
                history.val_loss.append(val_loss)
                history.val_acc.append(val_acc)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_state = deepcopy(self.model.state_dict())
                    wait = 0
                else:
                    wait += 1
            else:
                val_loss, val_acc = train_loss, train_acc

            elapsed = time.perf_counter() - t0
            history.epoch_time.append(elapsed)

            if log_every > 0 and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
                msg = (
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"loss={train_loss:.4f} acc={train_acc:.3f}"
                )
                if val_loader is not None:
                    msg += f" | val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
                msg += f" | lr={current_lr:.2e} | {sparkline(history.train_loss)}"
                print(msg)

            if patience > 0 and val_loader is not None and wait >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(best val_loss={self.best_val_loss:.4f})"
                )
                break

        if restore_best and self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        return history


def analyze_gradient_health(model: Module) -> list[dict[str, Any]]:
    """Inspect per-parameter gradient norms and flag vanishing/exploding layers."""
    report: list[dict[str, Any]] = []
    for name, p in model.named_parameters().items():
        if p.grad is None:
            norm = 0.0
        else:
            norm = math.sqrt(sum(g * g for g in p.grad))
        if norm < 1e-5:
            status = "vanishing"
            advice = "Increase LR, switch ReLU->GELU/LeakyReLU, or enable LayerNorm"
        elif norm > 10.0:
            status = "exploding"
            advice = "Lower LR or tighten max_grad_norm clipping"
        else:
            status = "healthy"
            advice = "Gradients well-scaled"
        report.append(
            {
                "name": name,
                "norm": round(norm, 6),
                "status": status,
                "advice": advice,
            }
        )
    return report
