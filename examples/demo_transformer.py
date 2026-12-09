"""Demo 5: MiniGPT Character-Level Causal Self-Attention Transformer in Pure Python."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_scratch import (  # noqa: E402
    AdamW,
    CosineAnnealingLR,
    CrossEntropyLoss,
    MiniGPT,
    clip_grad_norm_,
    no_grad,
)
from nn_scratch.trainer import sparkline  # noqa: E402


def main() -> None:
    text = "to be or not to be, that is the question! "
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    ids = [stoi[c] for c in text]
    x_seq = [ids[:-1]]
    y_seq = ids[1:]

    model = MiniGPT(
        vocab_size=len(chars),
        block_size=len(text),
        d_model=16,
        num_heads=2,
        num_layers=1,
        seed=42,
    )
    print(f"MiniGPT Transformer parameters: {model.num_parameters():,}")

    steps = 60
    opt = AdamW(model.parameters(), lr=0.04, weight_decay=0.0)
    sched = CosineAnnealingLR(opt, T_max=steps, eta_min=0.003)
    loss_fn = CrossEntropyLoss()
    losses: list[float] = []

    for step in range(1, steps + 1):
        opt.zero_grad()
        logits = model(x_seq)
        loss = loss_fn(logits.reshape(-1, len(chars)), y_seq)
        loss.backward()
        clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step in (1, 15, 30, 45, steps):
            acc = sum(
                1 for p, t in zip(logits.reshape(-1, len(chars)).argmax(axis=1), y_seq) if p == t
            ) / len(y_seq)
            print(
                f"Step {step:2d}/{steps} | loss={loss.item():.4f} "
                f"acc={acc:.3f} | {sparkline(losses)}"
            )

    prompt = "to be "
    gen_ids = [stoi[c] for c in prompt]
    model.eval()
    with no_grad():
        for _ in range(len(text) - len(prompt)):
            logits = model([gen_ids])
            next_id = logits.reshape(-1, len(chars)).argmax(axis=1)[-1]
            gen_ids.append(next_id)

    print("Prompt:   ", repr(prompt))
    print("Generated:", repr("".join(itos[i] for i in gen_ids)))


if __name__ == "__main__":
    main()
