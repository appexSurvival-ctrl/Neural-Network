"""Demo 4: Symbolic Music Sequence Generation with Pure-Python LSTM + WAV Export."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_scratch import (  # noqa: E402
    LSTM,
    AdamW,
    CrossEntropyLoss,
    Linear,
    Module,
    Tensor,
    clip_grad_norm_,
    no_grad,
)
from nn_scratch.trainer import sparkline  # noqa: E402

NOTES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
FREQS = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]


class MusicLSTM(Module):
    def __init__(self, vocab_size: int, hidden_size: int = 16, seed: int = 42) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.lstm = LSTM(vocab_size, hidden_size, seed=seed)
        self.head = Linear(hidden_size, vocab_size, init="xavier", seed=seed)

    def forward(self, x: Tensor, state: tuple[Tensor, Tensor] | None = None):
        h_last, new_state = self.lstm(x, state=state, return_sequences=False)
        return self.head(h_last), new_state


def _one_hot_seq(indices: list[int], vocab: int) -> list[list[float]]:
    rows: list[list[float]] = []
    for idx in indices:
        row = [0.0] * vocab
        row[idx] = 1.0
        rows.append(row)
    return rows


def _save_wav(note_indices: list[int], path: Path, note_dur: float = 0.22) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    samples_per_note = int(sr * note_dur)
    frames = bytearray()
    for idx in note_indices:
        freq = FREQS[idx]
        for i in range(samples_per_note):
            t = i / sr
            env = min(1.0, i / 400.0) * min(1.0, (samples_per_note - i) / 600.0)
            val = 0.45 * env * (
                math.sin(2.0 * math.pi * freq * t)
                + 0.3 * math.sin(4.0 * math.pi * freq * t)
            )
            frames.extend(struct.pack("<h", int(val * 32767)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def main() -> None:
    # Repeating melodic motifs: C-E-G-C5-G-E-C-D-F-A-F-D
    melody = [0, 2, 4, 7, 4, 2, 0, 1, 3, 5, 3, 1] * 3
    seq_len = 4
    vocab = len(NOTES)

    xs: list[list[list[float]]] = []
    ys: list[int] = []
    for i in range(len(melody) - seq_len):
        xs.append(_one_hot_seq(melody[i:i + seq_len], vocab))
        ys.append(melody[i + seq_len])

    bx = Tensor(xs)
    model = MusicLSTM(vocab, hidden_size=16, seed=42)
    print(f"Music LSTM parameters: {model.num_parameters():,}")

    opt = AdamW(model.parameters(), lr=0.06, weight_decay=1e-4)
    loss_fn = CrossEntropyLoss()
    losses: list[float] = []

    for epoch in range(1, 41):
        opt.zero_grad()
        logits, _ = model(bx)
        loss = loss_fn(logits, ys)
        loss.backward()
        clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        losses.append(loss.item())
        if epoch in (1, 10, 20, 30, 40):
            acc = sum(1 for p, t in zip(logits.argmax(axis=1), ys) if p == t) / len(ys)
            print(
                f"Epoch {epoch:2d}/40 | loss={loss.item():.4f} "
                f"acc={acc:.3f} | {sparkline(losses)}"
            )

    # Autoregressively generate 16 new notes from seed [0, 2, 4, 7]
    seed_seq = [0, 2, 4, 7]
    generated = list(seed_seq)
    model.eval()
    with no_grad():
        for _ in range(16):
            ctx = Tensor([_one_hot_seq(generated[-seq_len:], vocab)])
            logits, _ = model(ctx)
            next_note = logits.argmax(axis=1)[0]
            generated.append(next_note)

    out_wav = ROOT / "outputs" / "lstm_melody.wav"
    _save_wav(generated, out_wav)
    print("Generated melody:", " -> ".join(NOTES[i] for i in generated))
    print(f"Saved synthesized audio to {out_wav}")


if __name__ == "__main__":
    main()
