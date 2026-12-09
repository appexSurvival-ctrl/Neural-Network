"""Model quantization (INT8), gradient health diagnostics, and polyglot code export."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .nn import GELU, MLP, LayerNorm, LeakyReLU, Linear, Module, ReLU, Sigmoid, Tanh


def quantize_int8(values: Sequence[float]) -> tuple[list[int], float, float]:
    """Symmetric per-tensor INT8 quantization.

    Returns ``(quantized_ints, scale, max_abs_error)``.
    """
    if not values:
        return [], 1.0, 0.0
    max_abs = max(abs(v) for v in values)
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q_vals = [max(-127, min(127, int(round(v / scale)))) for v in values]
    max_err = max(abs(v - q * scale) for v, q in zip(values, q_vals))
    return q_vals, scale, max_err


def dequantize_int8(q_vals: Sequence[int], scale: float) -> list[float]:
    return [q * scale for q in q_vals]


def quantize_mlp_report(model: MLP) -> dict[str, Any]:
    """Quantize an MLP's Linear weights to INT8 and report size savings & error."""
    total_params = 0
    fp32_bytes = 0
    int8_bytes = 0
    worst_err = 0.0
    layers_q: list[dict[str, Any]] = []

    for idx, mod in enumerate(model.net):
        if isinstance(mod, Linear):
            qw, scale, err = quantize_int8(mod.weight.data)
            worst_err = max(worst_err, err)
            n_w = len(mod.weight.data)
            n_b = len(mod.bias.data) if mod.bias is not None else 0
            total_params += n_w + n_b
            fp32_bytes += (n_w + n_b) * 4
            # Weights in 1 byte each + FP32 biases + 4-byte scale
            int8_bytes += n_w + n_b * 4 + 4
            layers_q.append(
                {
                    "layer": idx,
                    "shape": [mod.in_features, mod.out_features],
                    "scale": round(scale, 8),
                    "max_err": round(err, 6),
                    "qw": qw,
                }
            )

    ratio = fp32_bytes / max(1, int8_bytes)
    return {
        "total_params": total_params,
        "fp32_bytes": fp32_bytes,
        "int8_bytes": int8_bytes,
        "compression_ratio": round(ratio, 2),
        "max_weight_err": round(worst_err, 6),
        "layers": layers_q,
    }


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


def _extract_mlp_spec(model: MLP) -> list[dict[str, Any]]:
    spec: list[dict[str, Any]] = []
    for mod in model.net:
        if isinstance(mod, Linear):
            spec.append(
                {
                    "type": "linear",
                    "in": mod.in_features,
                    "out": mod.out_features,
                    "w": [round(v, 6) for v in mod.weight.data],
                    "b": [round(v, 6) for v in mod.bias.data]
                    if mod.bias is not None
                    else [0.0] * mod.out_features,
                }
            )
        elif isinstance(mod, LayerNorm):
            spec.append(
                {
                    "type": "layernorm",
                    "dim": mod.normalized_shape,
                    "eps": mod.eps,
                    "gamma": [round(v, 6) for v in mod.gamma.data],
                    "beta": [round(v, 6) for v in mod.beta.data],
                }
            )
        elif isinstance(mod, ReLU):
            spec.append({"type": "relu"})
        elif isinstance(mod, LeakyReLU):
            spec.append({"type": "leaky_relu", "alpha": mod.alpha})
        elif isinstance(mod, GELU):
            spec.append({"type": "gelu"})
        elif isinstance(mod, Tanh):
            spec.append({"type": "tanh"})
        elif isinstance(mod, Sigmoid):
            spec.append({"type": "sigmoid"})
    return spec


def export_mlp_code(
    model: MLP,
    lang: str,
    scaler_mean: Sequence[float] | None = None,
    scaler_std: Sequence[float] | None = None,
) -> str:
    """Compile a trained MLP into standalone zero-dependency inference source code."""
    spec = _extract_mlp_spec(model)
    lang_key = lang.lower()
    has_scaler = scaler_mean is not None and scaler_std is not None
    mean_list = [round(v, 6) for v in (scaler_mean or [])]
    std_list = [round(v, 6) for v in (scaler_std or [])]

    if lang_key == "python":
        return (
            "import json, math\n\n"
            f"SPEC = json.loads({repr(__import__('json').dumps(spec))})\n"
            f"MEAN = {mean_list if has_scaler else None}\n"
            f"STD = {std_list if has_scaler else None}\n\n"
            "def predict(x):\n"
            "    cur = [(x[i] - MEAN[i]) / STD[i] for i in range(len(x))] if MEAN else list(x)\n"
            "    for op in SPEC:\n"
            "        t = op['type']\n"
            "        if t == 'linear':\n"
            "            in_d, out_d, w, b = op['in'], op['out'], op['w'], op['b']\n"
            "            cur = [b[o] + sum(cur[i] * w[i * out_d + o] for i in range(in_d)) "
            "for o in range(out_d)]\n"
            "        elif t == 'layernorm':\n"
            "            m = sum(cur) / len(cur)\n"
            "            var = sum((v - m) ** 2 for v in cur) / len(cur)\n"
            "            inv = 1.0 / math.sqrt(var + op['eps'])\n"
            "            cur = [\n"
            "                (v - m) * inv * g + b\n"
            "                for v, g, b in zip(cur, op['gamma'], op['beta'])\n"
            "            ]\n"
            "        elif t == 'relu':\n"
            "            cur = [v if v > 0 else 0.0 for v in cur]\n"
            "        elif t == 'leaky_relu':\n"
            "            cur = [v if v > 0 else op['alpha'] * v for v in cur]\n"
            "        elif t == 'gelu':\n"
            "            cur = [0.5 * v * (1.0 + math.erf(v / 1.41421356237)) for v in cur]\n"
            "        elif t == 'tanh':\n"
            "            cur = [math.tanh(v) for v in cur]\n"
            "        elif t == 'sigmoid':\n"
            "            cur = [1.0 / (1.0 + math.exp(-v)) for v in cur]\n"
            "    mv = max(cur)\n"
            "    ex = [math.exp(v - mv) for v in cur]\n"
            "    s = sum(ex)\n"
            "    return [e / s for e in ex]\n"
        )

    if lang_key == "javascript":
        import json as _json

        return (
            f"const SPEC = {_json.dumps(spec)};\n"
            f"const MEAN = {_json.dumps(mean_list if has_scaler else None)};\n"
            f"const STD = {_json.dumps(std_list if has_scaler else None)};\n\n"
            "function erfApprox(x) {\n"
            "  const s = x >= 0 ? 1 : -1, ax = Math.abs(x), t = 1 / (1 + 0.3275911 * ax);\n"
            "  const poly = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t\n"
            "    - 0.284496736)*t + 0.254829592)*t;\n"
            "  return s * (1 - poly * Math.exp(-ax * ax));\n"
            "}\n\n"
            "function predict(x) {\n"
            "  let cur = MEAN ? x.map((v, i) => (v - MEAN[i]) / STD[i]) : x.slice();\n"
            "  for (const op of SPEC) {\n"
            "    if (op.type === 'linear') {\n"
            "      const next = new Array(op.out).fill(0);\n"
            "      for (let o = 0; o < op.out; o++) {\n"
            "        let sum = op.b[o];\n"
            "        for (let i = 0; i < op.in; i++) sum += cur[i] * op.w[i * op.out + o];\n"
            "        next[o] = sum;\n"
            "      }\n"
            "      cur = next;\n"
            "    } else if (op.type === 'layernorm') {\n"
            "      const m = cur.reduce((a, b) => a + b, 0) / cur.length;\n"
            "      const v = cur.reduce((a, x) => a + (x - m) * (x - m), 0) / cur.length;\n"
            "      const inv = 1 / Math.sqrt(v + op.eps);\n"
            "      cur = cur.map((x, i) => (x - m) * inv * op.gamma[i] + op.beta[i]);\n"
            "    } else if (op.type === 'relu') cur = cur.map((v) => (v > 0 ? v : 0));\n"
            "    else if (op.type === 'leaky_relu') {\n"
            "      cur = cur.map((v) => (v > 0 ? v : op.alpha * v));\n"
            "    } else if (op.type === 'gelu') {\n"
            "      cur = cur.map((v) => 0.5 * v * (1 + erfApprox(v / Math.SQRT2)));\n"
            "    } else if (op.type === 'tanh') cur = cur.map(Math.tanh);\n"
            "    else if (op.type === 'sigmoid') cur = cur.map((v) => 1 / (1 + Math.exp(-v)));\n"
            "  }\n"
            "  const mv = Math.max(...cur);\n"
            "  const ex = cur.map((v) => Math.exp(v - mv));\n"
            "  const sum = ex.reduce((a, b) => a + b, 0);\n"
            "  return ex.map((e) => e / sum);\n"
            "}\n"
        )

    if lang_key in ("csharp", "rust"):
        linear_ops = [op for op in spec if op["type"] == "linear"]
        lines = [
            f"// Exported zero-dependency {lang_key.upper()} weights "
            f"({len(linear_ops)} Linear layers)"
        ]
        for idx, op in enumerate(linear_ops):
            w_str = ", ".join(str(v) for v in op["w"])
            b_str = ", ".join(str(v) for v in op["b"])
            if lang_key == "csharp":
                lines.append(f"double[] W{idx} = {{ {w_str} }}; // {op['in']}x{op['out']}")
                lines.append(f"double[] B{idx} = {{ {b_str} }};")
            else:
                n_w = len(op["w"])
                lines.append(
                    f"const W{idx}: [f64; {n_w}] = [{w_str}]; // {op['in']}x{op['out']}"
                )
                lines.append(f"const B{idx}: [f64; {len(op['b'])}] = [{b_str}];")
        return "\n".join(lines) + "\n"

    raise ValueError(f"Unsupported export language: {lang!r}")
