"""nn_scratch: From-scratch optimized neural network and autograd engine."""

from .accel import backend_status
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
from .export import (
    analyze_gradient_health,
    dequantize_int8,
    export_mlp_code,
    quantize_int8,
    quantize_mlp_report,
)
from .face import (
    FaceEncoderScratch,
    cosine_similarity,
    make_synthetic_faces,
    preprocess_face_bytes,
    train_face_encoder_scratch,
)
from .losses import (
    BCEWithLogitsLoss,
    CosineContrastiveLoss,
    CrossEntropyLoss,
    MSELoss,
    TripletMarginLoss,
)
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
from .transformer import CausalSelfAttention, Embedding, MiniGPT, TransformerBlock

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
    "Embedding",
    "CausalSelfAttention",
    "TransformerBlock",
    "MiniGPT",
    "quantize_int8",
    "dequantize_int8",
    "quantize_mlp_report",
    "analyze_gradient_health",
    "export_mlp_code",
    "backend_status",
    "MSELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "CosineContrastiveLoss",
    "TripletMarginLoss",
    "FaceEncoderScratch",
    "cosine_similarity",
    "make_synthetic_faces",
    "preprocess_face_bytes",
    "train_face_encoder_scratch",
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
