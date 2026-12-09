"""Demo 1: Multi-class 2D Spiral classification with GELU, LayerNorm, AdamW, and visualizations."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_scratch import (  # noqa: E402
    MLP,
    AdamW,
    CosineAnnealingLR,
    CrossEntropyLoss,
    DataLoader,
    StandardScaler,
    Trainer,
    make_spirals,
    train_val_split,
)
from nn_scratch.viz import (  # noqa: E402
    save_decision_boundary,
    save_html_report,
    save_loss_plot,
)


def main() -> None:
    x_raw, y_raw = make_spirals(n_samples_per_class=100, n_classes=3, noise=0.18, seed=7)
    x_tr_raw, y_tr, x_va_raw, y_va = train_val_split(x_raw, y_raw, val_ratio=0.2, seed=7)

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr_raw)
    x_va = scaler.transform(x_va_raw)
    x_all = scaler.transform(x_raw)

    train_loader = DataLoader(x_tr, y_tr, batch_size=32, shuffle=True, seed=7)
    val_loader = DataLoader(x_va, y_va, batch_size=64, shuffle=False)

    model = MLP(
        in_features=2,
        hidden_dims=[32, 32],
        out_features=3,
        activation="gelu",
        layer_norm=True,
        seed=42,
    )
    print(f"Spiral MLP parameters: {model.num_parameters():,}")

    epochs = 90
    optimizer = AdamW(model.parameters(), lr=0.03, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-3)
    loss_fn = CrossEntropyLoss(label_smoothing=0.02)

    trainer = Trainer(model, optimizer, loss_fn, scheduler=scheduler, max_grad_norm=5.0)
    history = trainer.fit(train_loader, val_loader, epochs=epochs, log_every=15)

    val_loss, val_acc = trainer.evaluate(val_loader)
    print(f"\nBest model -> val_loss={val_loss:.4f}, val_acc={val_acc*100:.2f}%")

    out_dir = ROOT / "outputs"
    metrics_img = save_loss_plot(history, out_dir / "spiral_metrics.png", "3-Class Spiral Training")
    bound_img = save_decision_boundary(
        model, x_all, y_raw, out_dir / "spiral_boundary.png", resolution=120,
        title="3-Class Spiral Decision Boundary",
    )
    report_path = save_html_report(
        title="Neural Network Report: 3-Class Spiral Classification",
        history=history,
        model=model,
        summary_metrics={
            "Architecture": "2 -> 32(LN+GELU) -> 32(LN+GELU) -> 3",
            "Optimizer": "AdamW + CosineAnnealingLR",
            "Best Val Acc": f"{val_acc*100:.1f}%",
        },
        image_paths=[
            ("Decision Boundary", bound_img),
            ("Loss & Accuracy Curves", metrics_img),
        ],
        path=out_dir / "spiral_report.html",
    )
    print(f"Saved visualizations to {out_dir}")
    print(f"Open interactive report: {report_path}")


if __name__ == "__main__":
    main()
