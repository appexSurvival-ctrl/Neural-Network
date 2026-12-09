"""Demo: Train a 28x28 CNN on all 60,000 real MNIST handwritten digits using NVIDIA RTX CUDA."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu_pipeline import RealMnistCUDA, get_gpu_status  # noqa: E402


def main() -> None:
    print("GPU:", get_gpu_status())
    mnist = RealMnistCUDA()
    stats = mnist.train(epochs=3, batch_size=256)
    print(
        f"Real MNIST (60k train / 10k test) on {stats['device']} | "
        f"{stats['params']:,} params | {stats['train_sec']}s | "
        f"test_acc={stats['test_acc'] * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
