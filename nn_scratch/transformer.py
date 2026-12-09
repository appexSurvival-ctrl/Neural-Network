"""Pure-Python Transformer modules: Embedding, CausalSelfAttention, TransformerBlock, MiniGPT."""

from __future__ import annotations

import math
import random
from typing import Sequence

from .nn import GELU, LayerNorm, Linear, Module, Sequential
from .tensor import Tensor, _GRAD_ENABLED


class Embedding(Module):
    """Lookup table mapping integer token IDs (B, T) to dense vectors (B, T, D)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, seed: int | None = None) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        rng = random.Random(seed)
        std = 0.02
        w_data = [rng.gauss(0.0, std) for _ in range(num_embeddings * embedding_dim)]
        self.weight = Tensor._from_raw(w_data, (num_embeddings, embedding_dim), requires_grad=True)

    def forward(self, indices: Sequence[Sequence[int]]) -> Tensor:
        if not indices:
            raise ValueError("Empty token batch")
        b = len(indices)
        t = len(indices[0])
        d = self.embedding_dim
        w_data = self.weight.data
        out_data: list[float] = []
        flat_idx: list[int] = []
        for row in indices:
            if len(row) != t:
                raise ValueError("Ragged token batch in Embedding")
            for tok in row:
                if not 0 <= tok < self.num_embeddings:
                    raise ValueError(f"Token {tok} out of range [0, {self.num_embeddings})")
                flat_idx.append(tok)
                off = tok * d
                out_data.extend(w_data[off:off + d])

        req = self.weight.requires_grad and _GRAD_ENABLED
        out = Tensor._from_raw(
            out_data,
            (b, t, d),
            requires_grad=req,
            _children=(self.weight,),
            _op="Embedding",
        )
        if req:

            def _backward() -> None:
                if self.weight.requires_grad and out.grad is not None:
                    gw = self.weight._ensure_grad()
                    og = out.grad
                    for pos, tok in enumerate(flat_idx):
                        src = pos * d
                        dst = tok * d
                        for j in range(d):
                            gw[dst + j] += og[src + j]

            out._backward = _backward
        return out


def causal_multi_head_attention(
    qkv: Tensor, num_heads: int
) -> tuple[Tensor, list[list[list[float]]]]:
    """Compute causal scaled dot-product attention from packed (B, T, 3*D) QKV tensor.

    Returns ``(output, last_batch_attn_matrices)`` where ``output`` has shape ``(B, T, D)``
    and ``last_batch_attn_matrices`` contains per-head ``T x T`` attention maps for batch 0.
    """
    if len(qkv.shape) != 3:
        raise ValueError(f"Expected 3D QKV tensor (B, T, 3D), got {qkv.shape}")
    b, t, three_d = qkv.shape
    if three_d % 3 != 0:
        raise ValueError(f"Last dim must be divisible by 3, got {three_d}")
    d_model = three_d // 3
    if d_model % num_heads != 0:
        raise ValueError(f"d_model={d_model} not divisible by num_heads={num_heads}")
    hd = d_model // num_heads
    scale = 1.0 / math.sqrt(hd)

    qkv_data = qkv.data
    out_data = [0.0] * (b * t * d_model)
    # Cache attention matrices for backward pass: [b][h][i][j] (j <= i)
    attn_cache: list[list[list[list[float]]]] = []

    for bi in range(b):
        b_attn: list[list[list[float]]] = []
        b_qkv_off = bi * t * three_d
        b_out_off = bi * t * d_model
        for h in range(num_heads):
            h_off = h * hd
            h_attn: list[list[float]] = []
            for i in range(t):
                qi_off = b_qkv_off + i * three_d + h_off
                scores = [0.0] * (i + 1)
                max_s = -math.inf
                for j in range(i + 1):
                    kj_off = b_qkv_off + j * three_d + d_model + h_off
                    dot = 0.0
                    for d in range(hd):
                        dot += qkv_data[qi_off + d] * qkv_data[kj_off + d]
                    s = dot * scale
                    scores[j] = s
                    if s > max_s:
                        max_s = s

                exps = [math.exp(s - max_s) for s in scores]
                sum_e = sum(exps)
                probs = [e / sum_e for e in exps]
                h_attn.append(probs)

                oi_off = b_out_off + i * d_model + h_off
                for j, p in enumerate(probs):
                    vj_off = b_qkv_off + j * three_d + 2 * d_model + h_off
                    for d in range(hd):
                        out_data[oi_off + d] += p * qkv_data[vj_off + d]
            b_attn.append(h_attn)
        attn_cache.append(b_attn)

    # Pad lower-triangular rows to full T x T for visualization of batch 0
    vis_maps: list[list[list[float]]] = []
    for h in range(num_heads):
        mat = []
        for i in range(t):
            row = attn_cache[0][h][i] + [0.0] * (t - 1 - i)
            mat.append([round(v, 4) for v in row])
        vis_maps.append(mat)

    req = qkv.requires_grad and _GRAD_ENABLED
    out = Tensor._from_raw(
        out_data,
        (b, t, d_model),
        requires_grad=req,
        _children=(qkv,),
        _op="CausalAttn",
    )

    if req:

        def _backward() -> None:
            if not qkv.requires_grad or out.grad is None:
                return
            og = out.grad
            gqkv = qkv._ensure_grad()

            for bi in range(b):
                b_qkv_off = bi * t * three_d
                b_out_off = bi * t * d_model
                for h in range(num_heads):
                    h_off = h * hd
                    h_attn = attn_cache[bi][h]
                    for i in range(t):
                        probs = h_attn[i]
                        oi_off = b_out_off + i * d_model + h_off
                        qi_off = b_qkv_off + i * three_d + h_off

                        # dAttn[j] = dot(dOut[i], V[j]) and scatter dV[j] += probs[j] * dOut[i]
                        d_attn = [0.0] * (i + 1)
                        dot_p_da = 0.0
                        for j, p in enumerate(probs):
                            vj_off = b_qkv_off + j * three_d + 2 * d_model + h_off
                            da = 0.0
                            for d in range(hd):
                                g_out = og[oi_off + d]
                                da += g_out * qkv_data[vj_off + d]
                                gqkv[vj_off + d] += p * g_out
                            d_attn[j] = da
                            dot_p_da += p * da

                        # Softmax backward -> dScores[j] = p * (dAttn[j] - sum(p * dAttn))
                        for j, p in enumerate(probs):
                            d_score = p * (d_attn[j] - dot_p_da) * scale
                            kj_off = b_qkv_off + j * three_d + d_model + h_off
                            for d in range(hd):
                                gqkv[qi_off + d] += d_score * qkv_data[kj_off + d]
                                gqkv[kj_off + d] += d_score * qkv_data[qi_off + d]

        out._backward = _backward
    return out, vis_maps


class CausalSelfAttention(Module):
    """Multi-head masked self-attention layer."""

    def __init__(self, d_model: int, num_heads: int = 2, seed: int | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        rng = random.Random(seed)
        self.qkv_proj = Linear(
            d_model, 3 * d_model, init="xavier", seed=rng.randint(0, 2**31 - 1)
        )
        self.out_proj = Linear(
            d_model, d_model, init="xavier", seed=rng.randint(0, 2**31 - 1)
        )
        self.last_attn_maps: list[list[list[float]]] = []

    def forward(self, x: Tensor) -> Tensor:
        qkv = self.qkv_proj(x)
        attn_out, vis = causal_multi_head_attention(qkv, self.num_heads)
        self.last_attn_maps = vis
        return self.out_proj(attn_out)


class TransformerBlock(Module):
    """Pre-LayerNorm Transformer block with causal self-attention and GELU MLP."""

    def __init__(
        self, d_model: int, num_heads: int = 2, ff_mult: int = 4, seed: int | None = None
    ) -> None:
        super().__init__()
        rng = random.Random(seed)
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model, num_heads=num_heads, seed=rng.randint(0, 2**31 - 1)
        )
        self.ln2 = LayerNorm(d_model)
        self.ffn = Sequential(
            Linear(d_model, d_model * ff_mult, init="kaiming", seed=rng.randint(0, 2**31 - 1)),
            GELU(),
            Linear(d_model * ff_mult, d_model, init="xavier", seed=rng.randint(0, 2**31 - 1)),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(Module):
    """Minimal autoregressive character/token Transformer language model."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 24,
        d_model: int = 24,
        num_heads: int = 2,
        num_layers: int = 2,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        rng = random.Random(seed)
        self.tok_emb = Embedding(vocab_size, d_model, seed=rng.randint(0, 2**31 - 1))
        self.pos_emb = Embedding(block_size, d_model, seed=rng.randint(0, 2**31 - 1))
        self.blocks = [
            TransformerBlock(d_model, num_heads=num_heads, seed=rng.randint(0, 2**31 - 1))
            for _ in range(num_layers)
        ]
        self.ln_f = LayerNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size, bias=False, init="xavier", seed=seed)

    def forward(self, tokens: Sequence[Sequence[int]]) -> Tensor:
        b = len(tokens)
        t = len(tokens[0])
        if t > self.block_size:
            raise ValueError(f"Sequence length {t} exceeds block_size {self.block_size}")
        pos_ids = [list(range(t)) for _ in range(b)]
        x = self.tok_emb(tokens) + self.pos_emb(pos_ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def attention_maps(self) -> list[list[list[float]]]:
        """Return the last-layer attention matrices from batch element 0."""
        return self.blocks[-1].attn.last_attn_maps if self.blocks else []
