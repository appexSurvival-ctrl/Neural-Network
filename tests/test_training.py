"""End-to-end training, DataLoader, checkpointing, and optimizer tests."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from nn_scratch import (
    MLP,
    SGD,
    AdamW,
    CosineAnnealingLR,
    CrossEntropyLoss,
    DataLoader,
    StandardScaler,
    Tensor,
    Trainer,
    clip_grad_norm_,
    make_moons,
    make_xor,
    no_grad,
    train_val_split,
)


class TestTrainingPipeline(unittest.TestCase):
    def test_dataloader_batching_and_drop_last(self) -> None:
        x = [[float(i), float(i + 1)] for i in range(10)]
        y = list(range(10))
        loader = DataLoader(x, y, batch_size=4, shuffle=False, drop_last=False)
        self.assertEqual(len(loader), 3)
        batches = list(loader)
        self.assertEqual([len(by) for _, by in batches], [4, 4, 2])

        loader_drop = DataLoader(x, y, batch_size=4, shuffle=False, drop_last=True)
        self.assertEqual(len(loader_drop), 2)
        self.assertEqual([len(by) for _, by in loader_drop], [4, 4])

    def test_mlp_converges_on_xor_and_moons(self) -> None:
        x, y = make_xor(n_samples=160, noise=0.1, seed=1)
        x_tr, y_tr, x_va, y_va = train_val_split(x, y, val_ratio=0.25, seed=1)
        train_loader = DataLoader(x_tr, y_tr, batch_size=32, shuffle=True, seed=1)
        val_loader = DataLoader(x_va, y_va, batch_size=40, shuffle=False)

        model = MLP(2, [16, 16], 2, activation="gelu", seed=1)
        opt = AdamW(model.parameters(), lr=0.04, weight_decay=1e-4)
        sched = CosineAnnealingLR(opt, T_max=40, eta_min=1e-3)
        trainer = Trainer(model, opt, CrossEntropyLoss(), scheduler=sched)
        trainer.fit(train_loader, val_loader, epochs=40, log_every=0)
        _, val_acc = trainer.evaluate(val_loader)
        self.assertGreaterEqual(val_acc, 0.95)

        xm, ym = make_moons(n_samples=200, noise=0.1, seed=3)
        xm_tr, ym_tr, xm_va, ym_va = train_val_split(xm, ym, val_ratio=0.2, seed=3)
        scaler = StandardScaler()
        xm_tr = scaler.fit_transform(xm_tr)
        xm_va = scaler.transform(xm_va)
        m_model = MLP(2, [24, 24], 2, activation="relu", seed=3)
        m_opt = SGD(m_model.parameters(), lr=0.15, momentum=0.9, nesterov=True)
        m_trainer = Trainer(m_model, m_opt, CrossEntropyLoss())
        m_trainer.fit(
            DataLoader(xm_tr, ym_tr, batch_size=32, shuffle=True, seed=3),
            DataLoader(xm_va, ym_va, batch_size=40, shuffle=False),
            epochs=45,
            log_every=0,
        )
        _, m_acc = m_trainer.evaluate(DataLoader(xm_va, ym_va, batch_size=40, shuffle=False))
        self.assertGreaterEqual(m_acc, 0.92)

    def test_save_and_load_checkpoint(self) -> None:
        m1 = MLP(4, [8], 3, activation="tanh", seed=9)
        m2 = MLP(4, [8], 3, activation="tanh", seed=99)
        sample = Tensor([[0.2, -0.5, 1.1, 0.3]])

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.json"
            m1.save(ckpt)
            m2.load(ckpt)

        with no_grad():
            p1 = m1(sample).data
            p2 = m2(sample).data
        for a, b in zip(p1, p2):
            self.assertAlmostEqual(a, b, places=10)

    def test_clip_grad_norm(self) -> None:
        t = Tensor([3.0, 4.0], requires_grad=True)
        loss = (t * t).sum()
        loss.backward()  # grad = [6.0, 8.0], norm = 10.0
        orig_norm = clip_grad_norm_([t], max_norm=2.5)
        self.assertAlmostEqual(orig_norm, 10.0, places=6)
        clipped_norm = sum(g * g for g in t.grad) ** 0.5
        self.assertAlmostEqual(clipped_norm, 2.5, places=6)


if __name__ == "__main__":
    unittest.main()
