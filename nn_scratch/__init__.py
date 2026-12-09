"""nn_scratch: From-scratch optimized neural network and autograd engine."""

from .data import (
    DataLoader,
    StandardScaler,
    make_digits,
    make_moons,
    make_spirals,
    make_xor,
    train_val_split,
)
from .losses import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from .nn import (
    GELU,
    MLP,
    Dropout,
    LayerNorm,
    LeakyReLU,
    Linear,
    Module,
    ReLU,
    ScalarLayer,
    ScalarMLP,
    ScalarNeuron,
    Sequential,
    Sigmoid,
    Tanh,
)
from .optim import SGD, AdamW, CosineAnnealingLR, StepLR, clip_grad_norm_
from .scalar import Value
from .tensor import Tensor, no_grad, stack_tensors
from .trainer import TrainHistory, Trainer, accuracy_from_logits, sparkline

__all__ = [
    "Value",
    "Tensor",
    "no_grad",
    "stack_tensors",
    "Module",
    "Linear",
    "Sequential",
    "MLP",
    "ReLU",
    "LeakyReLU",
    "GELU",
    "Tanh",
    "Sigmoid",
    "Dropout",
    "LayerNorm",
    "ScalarNeuron",
    "ScalarLayer",
    "ScalarMLP",
    "MSELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "SGD",
    "AdamW",
    "CosineAnnealingLR",
    "StepLR",
    "clip_grad_norm_",
    "StandardScaler",
    "DataLoader",
    "train_val_split",
    "make_xor",
    "make_moons",
    "make_spirals",
    "make_digits",
    "Trainer",
    "TrainHistory",
    "accuracy_from_logits",
    "sparkline",
]
