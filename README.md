# nn-scratch

From-scratch neural network engine in pure Python (`nn_scratch`), paired with optional PyTorch CUDA and TensorFlow vision/digit backends, an interactive local web workbench, and reference implementations across seven additional programming languages.

## Repository Layout

```text
.
├── app.py                     # CLI entry point for the local HTTP workbench
├── nn_scratch/                # Core scalar/tensor autograd, layers, optimizers, export, web server
│   └── gui_static/            # Frontend assets (index.html, styles.css, app.js)
├── gpu_pipeline/              # PyTorch CUDA benchmarks, 28x28 MNIST CNN, and 160x160 VGGFace2 MTCNN
├── tensorflow_pipeline/       # TensorFlow 2 Siamese CNN + OpenCV Haar cascade helper
├── examples/                  # Standalone CLI training scripts and CPU/GPU benchmarks
├── languages/                 # Reference implementations in C#, F#, Go, Haskell, Java, JS, and Rust
└── tests/                     # Unit and HTTP API integration tests
```

## Core Modules & Workbench

Running `python app.py` starts a local HTTP server (`http://127.0.0.1:8765`) exposing seven interactive modules backed by `nn_scratch`, `gpu_pipeline`, and `tensorflow_pipeline`:

- **Classifier (`nn_scratch.nn`, `nn_scratch.optim`)**: Interactive 2D Spirals/Moons/XOR training with selectable activations (GELU, ReLU, Tanh), AdamW or Nesterov SGD, LayerNorm, custom point placement, weight graphs, and per-layer gradient norm inspection.
- **Digit OCR (`gpu_pipeline.mnist_gpu` + `nn_scratch`)**: 28x28 CNN trained on the 60,000-sample MNIST dataset on CUDA/CPU (`98.89%` test accuracy in 3 epochs on RTX 5050), alongside an 8x8 Python vs. browser JavaScript parity mode using shared weights.
- **Conv2D Inspector (`nn_scratch.cnn`)**: Perturb traffic sign inputs (`STOP`, `YIELD`, `SPEED_LIMIT`, `TURN_RIGHT`) or upload real images to inspect 14x14 `Conv2D + ReLU` feature maps computed via pure-Python `im2col` GEMM.
- **LSTM & Benchmarks (`nn_scratch.rnn`, `nn_scratch.accel`)**: Character/motif sequence generation synthesized with the browser Web Audio API, plus live latency measurements comparing Scalar `Value`, Tensor GEMM (`map(mul)` / NumPy / Rust FFI), and CUDA `1024x1024` FP32 matmul.
- **MiniGPT (`nn_scratch.transformer`)**: Small causal self-attention Transformer (`Embedding`, `LayerNorm`, `GELU`, residual blocks) with autoregressive text completion and causal attention matrix inspection.
- **Tabular & Export (`nn_scratch.export`)**: Upload CSV datasets, fit and evaluate an MLP, quantize weights to INT8, and export standalone inference snippets in Python, JavaScript, C#, or Rust.
- **Face Recognition (`gpu_pipeline.facenet_vgg`, `nn_scratch.face`, `tensorflow_pipeline`)**: Live webcam capture and image-pair verification using 160x160 MTCNN face detection with 5-point landmarks and 512-D VGGFace2 embeddings saved to a local disk gallery, with fallback support for custom scratch, TensorFlow 2, and PyTorch CNNs.

## Setup & Usage

Core autograd (`nn_scratch`) uses only the Python standard library. Install runtime dependencies for image I/O, TensorFlow, OpenCV, and optional CUDA GPU acceleration as needed:

```powershell
# Core vision + TensorFlow + OpenCV dependencies
pip install -r requirements.txt

# Optional CUDA / VGGFace2 dependencies (install matching PyTorch CUDA wheel first if on NVIDIA GPU)
pip install -r requirements-gpu.txt

# Start the local web workbench
python app.py
```

Or run via Docker (CPU):

```powershell
docker build -t nn-scratch .
docker run -p 8765:8765 nn-scratch
```

## CLI Examples

```powershell
python examples/benchmark.py
python examples/benchmark_gpu.py
python examples/demo_mnist_gpu.py
python examples/demo_face_recognition.py
python examples/demo_transformer.py
python examples/demo_traffic_signs_cnn.py
python examples/demo_music_lstm.py
python examples/demo_spiral.py
python examples/demo_digits.py
```

## Multi-Language Implementations

| Language | Scope | Location | Command |
| --- | --- | --- | --- |
| C# (.NET 10) | Backpropagation OCR | [`languages/csharp/`](languages/csharp/) | `dotnet run --project languages/csharp/NeuralNetworkOcr.csproj` |
| F# (.NET 10) | Functional MLP training & evaluation | [`languages/fsharp/`](languages/fsharp/) | `dotnet run --project languages/fsharp/NeuralNetworkFSharp.fsproj` |
| Go | Flat-slice MLP & Momentum SGD | [`languages/go/`](languages/go/) | `cd languages/go && go test ./... && go run .` |
| Haskell | Dependent-type neural networks (`DataKinds` + `GADTs`) | [`languages/haskell/`](languages/haskell/) | `cd languages/haskell && cabal run` |
| Java | Matrix MLP | [`languages/java/`](languages/java/) | `javac languages/java/*.java && java -cp languages/java Main` |
| JavaScript | Perceptron & `Float64Array` MLP | [`languages/javascript/`](languages/javascript/) | `node --test languages/javascript/nn.test.js` |
| Rust | Tensor network & optional C-ABI FFI `cdylib` | [`languages/rust/`](languages/rust/) | `cd languages/rust && cargo test && cargo run` |

## Testing & Linting

```powershell
flake8 app.py nn_scratch tensorflow_pipeline gpu_pipeline examples tests --max-line-length=100
python -m unittest discover -s tests -v
```
