"""nn_scratch: From-scratch optimized neural network and autograd engine."""

from .cnn import Conv2D, Flatten, MaxPool2D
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
from .rnn import LSTM, LSTMCell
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
    "Conv2D",
    "MaxPool2D",
    "Flatten",
    "LSTMCell",
    "LSTM",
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
