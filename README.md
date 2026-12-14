# nn-scratch (Custom HTTP Engine Branch)

From-scratch neural network engine in pure Python (`nn_scratch`), optional PyTorch CUDA and TensorFlow vision/digit backends, reference implementations across seven additional languages, and the `http_engine` raw-socket HTTP/1.1 + WebSocket server.

## Repository Layout

```text
.
├── app.py                     # Standard library ThreadingHTTPServer workbench launcher
├── mega_app.py                # Workbench served over the custom raw-socket HTTP/1.1 engine
├── http_engine/               # Raw-socket HTTP/1.1 server, selector/threadpool loops, WebSocket & TLS
├── nn_scratch/                # Core scalar/tensor autograd, layers, optimizers, export, web server
│   └── gui_static/            # Frontend assets (index.html, styles.css, app.js)
├── gpu_pipeline/              # PyTorch CUDA benchmarks, 28x28 MNIST CNN, and 160x160 VGGFace2 MTCNN
├── tensorflow_pipeline/       # TensorFlow 2 Siamese CNN + OpenCV Haar cascade helper
├── examples/                  # Standalone CLI training scripts and CPU/GPU benchmarks
├── languages/                 # Reference implementations in C#, F#, Go, Haskell, Java, JS, and Rust
└── tests/                     # Unit and HTTP API integration tests
```

## Custom HTTP Server Integration (`mega_app.py`)

This branch routes the workbench frontend and JSON endpoints through `http_engine.HttpServer` (supporting both `threadpool` and `selector` event loops, persistent Keep-Alive connections, gzip compression, bearer token auth, per-IP rate limiting, TLS, and `/dashboard` telemetry):

```powershell
python mega_app.py --mode selector --port 8765 --rate-limit 60

# Optional bearer authentication & TLS
python mega_app.py --auth-token <token> --tls-cert cert.pem --tls-key key.pem
```

- Workbench UI: `http://127.0.0.1:8765/`
- HTTP Inspector & Telemetry: `http://127.0.0.1:8765/dashboard` (`ws://127.0.0.1:8765/ws`)

## Core Modules & Workbench

Running `python mega_app.py` (or `python app.py`) serves six interactive modules backed by `nn_scratch`, `gpu_pipeline`, and `tensorflow_pipeline`:

- **Classifier (`nn_scratch.nn`, `nn_scratch.optim`)**: Interactive 2D Spirals/Moons/XOR training with selectable activations (GELU, ReLU, Tanh), AdamW or Nesterov SGD, LayerNorm, custom point placement, weight graphs, and per-layer gradient norm inspection.
- **Digit Recognition (`gpu_pipeline.mnist_gpu` + `nn_scratch`)**: 28x28 CNN trained on the 60,000-sample MNIST dataset on CUDA/CPU (`98.93%` test accuracy in 3 epochs on RTX 5050), live `Conv2d` activation maps, photographed digit preprocessing, 10k test-split evaluation gallery, and 8x8 Python vs. browser JS parity mode.
- **LSTM & Benchmarks (`nn_scratch.rnn`, `nn_scratch.accel`)**: Character/motif sequence generation synthesized with the browser Web Audio API, plus live latency measurements comparing Scalar `Value`, Tensor GEMM (`map(mul)` / NumPy / Rust FFI), and CUDA `1024x1024` FP32 matmul.
- **MiniGPT (`nn_scratch.transformer`)**: Small causal self-attention Transformer (`Embedding`, `LayerNorm`, `GELU`, residual blocks) with autoregressive text completion and causal attention matrix inspection.
- **Model Export (`nn_scratch.export`)**: Quantize trained MLPs to INT8 and export standalone inference snippets in Python, JavaScript, C#, or Rust.
- **Face Recognition (`gpu_pipeline.facenet_vgg`, `nn_scratch.face`, `tensorflow_pipeline`)**: Live webcam capture and image-pair verification using 160x160 MTCNN face detection with 5-point landmarks and 512-D VGGFace2 embeddings saved to a local disk gallery, with fallback support for custom scratch, TensorFlow 2, and PyTorch CNNs.

## Setup & Tests

```powershell
pip install -r requirements.txt
# Optional GPU/FaceNet dependencies:
pip install -r requirements-gpu.txt

# Test the custom HTTP server integration & HTTP engine
python -m unittest tests/test_mega_server.py -v
python -m unittest discover -s http_engine -t http_engine -p "test_*.py" -v

# Run full core & workbench test suite
python -m unittest discover -s tests -v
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
flake8 app.py mega_app.py nn_scratch tensorflow_pipeline gpu_pipeline examples tests --max-line-length=100
python -m unittest discover -s tests -v
```
