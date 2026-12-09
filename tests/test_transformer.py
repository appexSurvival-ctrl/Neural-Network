"""Unit tests and finite-difference gradient verification for Transformer layers."""

from __future__ import annotations

import unittest

from nn_scratch.losses import CrossEntropyLoss
from nn_scratch.optim import AdamW
from nn_scratch.tensor import Tensor, no_grad
from nn_scratch.transformer import CausalSelfAttention, Embedding, MiniGPT, TransformerBlock


def _check_grad(test: unittest.TestCase, fn, params: list[Tensor], eps: float = 1e-5) -> None:
    for p in params:
        p.zero_grad()
    loss = fn()
    loss.backward()
    for p in params:
        test.assertIsNotNone(p.grad)
        analytical = list(p.grad)
        for i in range(len(p.data)):
            orig = p.data[i]
            p.data[i] = orig + eps
            with no_grad():
                fp = fn().item()
            p.data[i] = orig - eps
            with no_grad():
                fm = fn().item()
            p.data[i] = orig
            num = (fp - fm) / (2.0 * eps)
            test.assertAlmostEqual(analytical[i], num, places=4)


class TestTransformer(unittest.TestCase):
    def test_embedding_and_causal_attention_gradients(self) -> None:
        emb = Embedding(5, 4, seed=1)
        attn = CausalSelfAttention(4, num_heads=2, seed=2)
        tokens = [[0, 2, 1], [3, 1, 4]]

        def fn() -> Tensor:
            x = emb(tokens)
            y = attn(x)
            return (y ** 2).sum()

        _check_grad(
            self,
            fn,
            [emb.weight, attn.qkv_proj.weight, attn.qkv_proj.bias, attn.out_proj.weight],
        )

    def test_transformer_block_gradients(self) -> None:
        x = Tensor(
            [[[0.2, -0.4, 0.5, 0.1], [-0.3, 0.8, 0.2, -0.6], [0.7, 0.1, -0.5, 0.3]]],
            requires_grad=True,
        )
        blk = TransformerBlock(4, num_heads=2, ff_mult=2, seed=7)

        def fn() -> Tensor:
            return (blk(x) ** 2).sum()

        _check_grad(self, fn, [x] + blk.parameters()[:4])

    def test_minigpt_memorizes_short_sequence(self) -> None:
        text = "hello world! "
        chars = sorted(set(text))
        stoi = {c: i for i, c in enumerate(chars)}
        ids = [stoi[c] for c in text]
        x_seq = [ids[:-1]]
        y_seq = ids[1:]

        model = MiniGPT(
            vocab_size=len(chars),
            block_size=16,
            d_model=16,
            num_heads=2,
            num_layers=1,
            seed=42,
        )
        opt = AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
        loss_fn = CrossEntropyLoss()

        for _ in range(60):
            opt.zero_grad()
            logits = model(x_seq)  # (1, T, V)
            loss = loss_fn(logits.reshape(-1, len(chars)), y_seq)
            loss.backward()
            opt.step()

        with no_grad():
            final_logits = model(x_seq).reshape(-1, len(chars))
            preds = final_logits.argmax(axis=1)
        acc = sum(1 for p, t in zip(preds, y_seq) if p == t) / len(y_seq)
        self.assertGreaterEqual(acc, 0.90)
        maps = model.attention_maps()
        self.assertEqual(len(maps), 2)
        self.assertEqual(len(maps[0]), len(y_seq))


if __name__ == "__main__":
    unittest.main()
