"""Demo 2: 8x8 Handwritten-Style Digit Recognition (OCR) with MLP + AdamW."""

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
    Tensor,
    Trainer,
    make_digits,
    no_grad,
    train_val_split,
)
from nn_scratch.viz import (  # noqa: E402
    save_confusion_matrix,
    save_digit_predictions,
    save_html_report,
    save_loss_plot,
)


def main() -> None:
    x_raw, y_raw = make_digits(n_samples_per_class=40, noise=0.18, seed=12)
    x_tr, y_tr, x_va, y_va = train_val_split(x_raw, y_raw, val_ratio=0.2, seed=12)

    train_loader = DataLoader(x_tr, y_tr, batch_size=32, shuffle=True, seed=12)
    val_loader = DataLoader(x_va, y_va, batch_size=64, shuffle=False)

    model = MLP(
        in_features=64,
        hidden_dims=[48, 24],
        out_features=10,
        activation="gelu",
        dropout=0.1,
        seed=42,
    )
    print(f"Digits MLP parameters: {model.num_parameters():,}")

    epochs = 60
    optimizer = AdamW(model.parameters(), lr=0.015, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-4)
    loss_fn = CrossEntropyLoss(label_smoothing=0.02)

    trainer = Trainer(model, optimizer, loss_fn, scheduler=scheduler, max_grad_norm=5.0)
    history = trainer.fit(train_loader, val_loader, epochs=epochs, log_every=10)

    val_loss, val_acc = trainer.evaluate(val_loader)
    print(f"\nBest model -> val_loss={val_loss:.4f}, val_acc={val_acc*100:.2f}%")

    model.eval()
    with no_grad():
        probs = model(Tensor(x_va)).softmax()

    preds = probs.argmax(axis=1)
    confs = [
        max(probs.data[r * 10:(r + 1) * 10])
        for r in range(len(x_va))
    ]

    out_dir = ROOT / "outputs"
    metrics_img = save_loss_plot(history, out_dir / "digits_metrics.png", "8x8 Digits Training")
    cm_img = save_confusion_matrix(
        preds, y_va, num_classes=10, path=out_dir / "digits_confusion.png",
        title="8x8 Digits Confusion Matrix",
    )
    samples_img = save_digit_predictions(
        x_va[:15], y_va[:15], preds[:15], confs[:15],
        path=out_dir / "digits_samples.png", cols=5,
        title="Sample Validation Predictions (P: pred, T: true)",
    )
    report_path = save_html_report(
        title="Neural Network Report: 8x8 Digit OCR Classifier",
        history=history,
        model=model,
        summary_metrics={
            "Architecture": "64 -> 48(GELU+Drop) -> 24(GELU+Drop) -> 10",
            "Optimizer": "AdamW + CosineAnnealingLR",
            "Val Accuracy": f"{val_acc*100:.1f}%",
        },
        image_paths=[
            ("Sample Digit Predictions", samples_img),
            ("Confusion Matrix", cm_img),
            ("Loss & Accuracy Curves", metrics_img),
        ],
        path=out_dir / "digits_report.html",
    )
    model.save(out_dir / "digits_checkpoint.json")
    print(f"Saved checkpoint & visualizations to {out_dir}")
    print(f"Open interactive report: {report_path}")


if __name__ == "__main__":
    main()
