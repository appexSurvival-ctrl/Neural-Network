"""Neural network modules, layers, initializers, and serialization."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Iterable, Sequence

from .scalar import Value
from .tensor import Tensor


class Module:
    """Base class for all neural network layers and models."""

    def __init__(self) -> None:
        self.training: bool = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def _submodules(self) -> Iterable[tuple[str, Module]]:
        for name, val in self.__dict__.items():
            if isinstance(val, Module):
                yield name, val
            elif isinstance(val, (list, tuple)):
                for idx, item in enumerate(val):
                    if isinstance(item, Module):
                        yield f"{name}.{idx}", item

    def named_parameters(self, prefix: str = "") -> dict[str, Tensor]:
        params: dict[str, Tensor] = {}
        for name, val in self.__dict__.items():
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(val, Tensor) and val.requires_grad:
                params[full] = val
            elif isinstance(val, Module):
                params.update(val.named_parameters(full))
            elif isinstance(val, (list, tuple)):
                for idx, item in enumerate(val):
                    if isinstance(item, Module):
                        params.update(item.named_parameters(f"{full}.{idx}"))
                    elif isinstance(item, Tensor) and item.requires_grad:
                        params[f"{full}.{idx}"] = item
        return params

    def parameters(self) -> list[Tensor]:
        return list(self.named_parameters().values())

    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> Module:
        self.training = mode
        for _, sub in self._submodules():
            sub.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)

    def state_dict(self) -> dict[str, dict[str, object]]:
        return {
            name: {"shape": list(param.shape), "data": list(param.data)}
            for name, param in self.named_parameters().items()
        }

    def load_state_dict(self, state: dict[str, dict[str, object]]) -> None:
        params = self.named_parameters()
        missing = set(params.keys()) - set(state.keys())
        if missing:
            raise KeyError(f"Missing keys in state_dict: {sorted(missing)}")
        for name, param in params.items():
            entry = state[name]
            shape = tuple(entry["shape"])
            data = [float(x) for x in entry["data"]]
            if shape != param.shape:
                raise ValueError(f"Shape mismatch for {name}: expected {param.shape}, got {shape}")
            param.data = data

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state_dict()), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        self.load_state_dict(state)


class Linear(Module):
    """Fully connected affine layer: y = x @ W + b."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init: str = "kaiming",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        if init == "kaiming":
            std = math.sqrt(2.0 / in_features)
        elif init == "xavier":
            std = math.sqrt(2.0 / (in_features + out_features))
        elif init == "lecun":
            std = math.sqrt(1.0 / in_features)
        else:
            raise ValueError(f"Unknown init scheme: {init}")

        rng = random.Random(seed)
        w_data = [rng.gauss(0.0, std) for _ in range(in_features * out_features)]
        self.weight = Tensor._from_raw(w_data, (in_features, out_features), requires_grad=True)
        self.bias = Tensor.zeros((out_features,), requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if len(x.shape) == 2:
            out = x @ self.weight
            return out + self.bias if self.bias is not None else out
        if len(x.shape) < 2 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected shape (*, {self.in_features}), got {x.shape}")
        leading = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        out = x2d @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*leading, self.out_features)

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class LeakyReLU(Module):
    def __init__(self, alpha: float = 0.01) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        return x.leaky_relu(self.alpha)


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.gelu()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Dropout(Module):
    """Inverted dropout regularization active only during training."""

    def __init__(self, p: float = 0.5, seed: int | None = None) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = p
        self._rng = random.Random(seed)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        scale = 1.0 / (1.0 - self.p)
        mask_data = [
            scale if self._rng.random() >= self.p else 0.0 for _ in range(len(x.data))
        ]
        mask = Tensor._from_raw(mask_data, x.shape, requires_grad=False)
        return x * mask


class LayerNorm(Module):
    """Layer normalization over the last dimension of a 2D batch tensor."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.gamma = Tensor.ones((normalized_shape,), requires_grad=True)
        self.beta = Tensor.zeros((normalized_shape,), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        if len(x.shape) < 2 or x.shape[-1] != self.normalized_shape:
            raise ValueError(
                f"LayerNorm expects shape (*, {self.normalized_shape}), got {x.shape}"
            )
        leading = x.shape[:-1]
        x2d = x if len(x.shape) == 2 else x.reshape(-1, self.normalized_shape)
        mean = x2d.mean(axis=1, keepdims=True)
        centered = x2d - mean
        var = (centered * centered).mean(axis=1, keepdims=True)
        inv_std = (var + self.eps) ** -0.5
        normed = centered * inv_std
        out = normed * self.gamma + self.beta
        return out if len(x.shape) == 2 else out.reshape(*leading, self.normalized_shape)


class Sequential(Module):
    """Ordered container of modules applied sequentially."""

    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self.layers: list[Module] = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def __iter__(self):
        return iter(self.layers)

    def __len__(self) -> int:
        return len(self.layers)


_ACTIVATIONS = {
    "relu": (ReLU, "kaiming"),
    "leaky_relu": (LeakyReLU, "kaiming"),
    "gelu": (GELU, "kaiming"),
    "tanh": (Tanh, "xavier"),
    "sigmoid": (Sigmoid, "xavier"),
}


class MLP(Module):
    """Configurable multi-layer perceptron with optional LayerNorm and Dropout."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int],
        out_features: int,
        activation: str = "gelu",
        dropout: float = 0.0,
        layer_norm: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        act_key = activation.lower()
        if act_key not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation {activation!r}")
        act_cls, init_scheme = _ACTIVATIONS[act_key]

        layers: list[Module] = []
        dims = [in_features, *hidden_dims]
        rng = random.Random(seed)
        for i in range(len(dims) - 1):
            layer_seed = rng.randint(0, 2**31 - 1)
            layers.append(Linear(dims[i], dims[i + 1], init=init_scheme, seed=layer_seed))
            if layer_norm:
                layers.append(LayerNorm(dims[i + 1]))
            layers.append(act_cls())
            if dropout > 0.0:
                layers.append(Dropout(dropout, seed=rng.randint(0, 2**31 - 1)))

        out_seed = rng.randint(0, 2**31 - 1)
        layers.append(Linear(dims[-1], out_features, init="xavier", seed=out_seed))
        self.net = Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


# --- Scalar Autograd MLP (educational micrograd-style using fused Value.dot) ---


class ScalarNeuron:
    """Single neuron built on scalar ``Value`` with fused ``Value.dot``."""

    def __init__(
        self,
        nin: int,
        activation: str = "tanh",
        seed: int | None = None,
    ) -> None:
        rng = random.Random(seed)
        std = math.sqrt(2.0 / nin) if activation == "relu" else math.sqrt(1.0 / nin)
        self.w = [Value(rng.gauss(0.0, std)) for _ in range(nin)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x: Sequence[Value | float]) -> Value:
        act = Value.dot(self.w, x, self.b)
        if self.activation == "relu":
            return act.relu()
        if self.activation == "tanh":
            return act.tanh()
        if self.activation == "linear":
            return act
        raise ValueError(f"Unknown scalar activation: {self.activation}")

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class ScalarLayer:
    def __init__(
        self,
        nin: int,
        nout: int,
        activation: str = "tanh",
        seed: int | None = None,
    ) -> None:
        rng = random.Random(seed)
        self.neurons = [
            ScalarNeuron(nin, activation=activation, seed=rng.randint(0, 2**31 - 1))
            for _ in range(nout)
        ]

    def __call__(self, x: Sequence[Value | float]) -> list[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class ScalarMLP:
    """Multi-layer perceptron built directly over the scalar ``Value`` autograd engine."""

    def __init__(
        self,
        nin: int,
        nouts: Sequence[int],
        activation: str = "tanh",
        seed: int | None = None,
    ) -> None:
        rng = random.Random(seed)
        sz = [nin, *nouts]
        self.layers = [
            ScalarLayer(
                sz[i],
                sz[i + 1],
                activation=activation if i < len(nouts) - 1 else "linear",
                seed=rng.randint(0, 2**31 - 1),
            )
            for i in range(len(nouts))
        ]

    def __call__(self, x: Sequence[Value | float]) -> list[Value] | Value:
        cur: Sequence[Value | float] = x
        for layer in self.layers:
            cur = layer(cur)
        return cur[0] if len(cur) == 1 else list(cur)

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0
