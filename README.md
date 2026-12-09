# Build Your Own Neural Network (`nn_scratch`)

A zero-ML-dependency, optimized **pure-Python Neural Network & Autograd Engine** built from scratch.

## Architecture & Optimizations

- **Dual Autograd Engines**:
  - `nn_scratch.scalar.Value`: Micrograd-style scalar reverse-mode autograd optimized with `__slots__`, iterative post-order DFS (no recursion limit), and fused `Value.dot` nodes.
  - `nn_scratch.tensor.Tensor`: N-dimensional tensor engine with flat buffers, C-level `map(mul, ...)` transposed matrix multiplication, broadcasting, `no_grad()` inference mode, and iterative backprop.
- **Neural Network Building Blocks** (`nn_scratch.nn`):
  - `Linear` (Kaiming, Xavier, and LeCun initialization), `Sequential`, `MLP`
  - Activations: `ReLU`, `LeakyReLU`, `GELU` (exact `erf`), `Tanh`, `Sigmoid`
  - Regularization & Normalization: `Dropout` (inverted), `LayerNorm`
  - JSON checkpoint serialization (`model.save()` / `model.load()`)
- **Losses & Optimizers** (`nn_scratch.losses`, `nn_scratch.optim`):
  - Numerically stable `CrossEntropyLoss` (with optional `label_smoothing`), `BCEWithLogitsLoss`, `MSELoss`
  - `AdamW` (decoupled weight decay), `SGD` (momentum & Nesterov), `CosineAnnealingLR`, `StepLR`, `clip_grad_norm_`
- **Data, Training & Visualizations** (`nn_scratch.data`, `nn_scratch.trainer`, `nn_scratch.viz`):
  - `StandardScaler`, `DataLoader`, `train_val_split`, built-in `make_xor`, `make_moons`, `make_spirals`, `make_digits`
  - `Trainer` with early stopping, best-checkpoint restoration, and terminal loss sparklines
  - PNG plots (`Pillow`) and self-contained interactive HTML reports

## Quick Start

```powershell
# Run the full test suite (includes finite-difference gradient verification)
python -m unittest discover -s tests -v

# Run the Scalar vs Tensor autograd benchmark
python examples/benchmark.py

# Train 3-class Spiral classifier & generate PNG + HTML visualizations
python examples/demo_spiral.py

# Train 8x8 Handwritten-Style Digit (OCR) classifier & generate visualizations
python examples/demo_digits.py
```
