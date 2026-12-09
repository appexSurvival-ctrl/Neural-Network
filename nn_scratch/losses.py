"""Numerically stable loss functions with exact analytical gradients."""

from __future__ import annotations

import math
from typing import Sequence

from .tensor import Tensor, _GRAD_ENABLED


class MSELoss:
    """Mean Squared Error loss."""

    def __call__(self, pred: Tensor, target: Tensor) -> Tensor:
        diff = pred - target
        return (diff * diff).mean()


class BCEWithLogitsLoss:
    """Numerically stable binary cross-entropy combined with sigmoid."""

    def __call__(self, logits: Tensor, targets: Tensor | Sequence[float]) -> Tensor:
        tgt = targets if isinstance(targets, Tensor) else Tensor(list(targets))
        if tgt.shape != logits.shape:
            if tgt.size == logits.size:
                tgt = tgt.reshape(*logits.shape)
            else:
                raise ValueError(f"Shape mismatch: logits {logits.shape} vs targets {tgt.shape}")

        n = len(logits.data)
        total = 0.0
        probs = [0.0] * n
        for i, (z, y) in enumerate(zip(logits.data, tgt.data)):
            # Stable log(1 + exp(-|z|)) + max(z, 0) - z * y
            abs_z = abs(z)
            total += max(z, 0.0) - z * y + math.log1p(math.exp(-abs_z))
            probs[i] = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))

        req = logits.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            [total / n],
            (),
            requires_grad=req,
            _children=(logits,),
            _op="BCEWithLogits",
        )
        if req:

            def _backward() -> None:
                if logits.requires_grad and out.grad is not None:
                    scale = out.grad[0] / n
                    g = logits._ensure_grad()
                    for i, (p, y) in enumerate(zip(probs, tgt.data)):
                        g[i] += (p - y) * scale

            out._backward = _backward
        return out


class CrossEntropyLoss:
    """Fused LogSoftmax + NLL loss for multi-class classification with optional label smoothing."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        self.label_smoothing = label_smoothing

    def __call__(self, logits: Tensor, targets: Sequence[int]) -> Tensor:
        if len(logits.shape) != 2:
            raise ValueError(f"CrossEntropyLoss expects 2D logits (B, C), got {logits.shape}")
        batch_size, num_classes = logits.shape
        if len(targets) != batch_size:
            raise ValueError(f"Expected {batch_size} targets, got {len(targets)}")

        probs = [0.0] * (batch_size * num_classes)
        total_loss = 0.0
        eps = self.label_smoothing
        smooth_val = eps / num_classes
        target_weight = 1.0 - eps

        for r in range(batch_size):
            t = int(targets[r])
            if not 0 <= t < num_classes:
                raise ValueError(f"Target class {t} out of range [0, {num_classes})")
            start = r * num_classes
            row = logits.data[start:start + num_classes]
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            sum_exp = sum(exps)
            log_sum_exp = math.log(sum_exp)

            row_loss = 0.0
            for c in range(num_classes):
                probs[start + c] = exps[c] / sum_exp
                log_p = (row[c] - m) - log_sum_exp
                weight = smooth_val + (target_weight if c == t else 0.0)
                row_loss -= weight * log_p
            total_loss += row_loss

        req = logits.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            [total_loss / batch_size],
            (),
            requires_grad=req,
            _children=(logits,),
            _op="CrossEntropy",
        )
        if req:

            def _backward() -> None:
                if logits.requires_grad and out.grad is not None:
                    scale = out.grad[0] / batch_size
                    g = logits._ensure_grad()
                    for r in range(batch_size):
                        t = int(targets[r])
                        start = r * num_classes
                        for c in range(num_classes):
                            target_prob = smooth_val + (target_weight if c == t else 0.0)
                            g[start + c] += (probs[start + c] - target_prob) * scale

            out._backward = _backward
        return out


class CosineContrastiveLoss:
    """Metric learning loss pulling same-identity embeddings together and pushing others apart."""

    def __init__(self, margin: float = 0.2) -> None:
        self.margin = margin

    def __call__(self, emb_a: Tensor, emb_b: Tensor, same_identity: Sequence[int]) -> Tensor:
        a = emb_a.l2_normalize()
        b = emb_b.l2_normalize()
        sims = (a * b).sum(axis=1)  # (B,)
        pos_mask = Tensor([1.0 if s else 0.0 for s in same_identity])
        neg_mask = Tensor([0.0 if s else 1.0 for s in same_identity])

        pos_loss = ((1.0 - sims) ** 2) * pos_mask
        neg_hinge = (sims - self.margin).relu()
        neg_loss = (neg_hinge * neg_hinge) * neg_mask
        return (pos_loss + neg_loss).mean()


class TripletMarginLoss:
    """Triplet loss enforcing d(anchor, positive) + margin < d(anchor, negative)."""

    def __init__(self, margin: float = 0.25) -> None:
        self.margin = margin

    def __call__(self, anchor: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
        d_pos = ((anchor - positive) ** 2).sum(axis=1)
        d_neg = ((anchor - negative) ** 2).sum(axis=1)
        return (d_pos - d_neg + self.margin).relu().mean()
