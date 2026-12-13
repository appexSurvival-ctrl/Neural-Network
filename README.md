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

- **Classifier (`nn_scratch.nn`, `nn_scratch.optim`)**: Interactive 2D Spirals/Moons/XOR training with selectable activations (GELU, ReLU, Tanh), AdamW or Nesterov SGD, LayerNorm, custom point placement, weight graphs, and per-layer gradient norm inspection.
- **Digit OCR (`gpu_pipeline.mnist_gpu` + `nn_scratch`)**: 28x28 CNN trained on the 60,000-sample MNIST dataset on CUDA/CPU (`98.89%` test accuracy in 3 epochs on RTX 5050), alongside an 8x8 Python vs. browser JavaScript parity mode using shared weights.
- **Conv2D Inspector (`nn_scratch.cnn`)**: Perturb traffic sign inputs (`STOP`, `YIELD`, `SPEED_LIMIT`, `TURN_RIGHT`) or upload real images to inspect 14x14 `Conv2D + ReLU` feature maps computed via pure-Python `im2col` GEMM.
- **LSTM & Benchmarks (`nn_scratch.rnn`, `nn_scratch.accel`)**: Sequence generation synthesized with the Web Audio API, plus live latency measurements comparing Scalar `Value`, Tensor GEMM (`map(mul)` / NumPy / Rust FFI), and CUDA `1024x1024` FP32 matmul.
- **MiniGPT (`nn_scratch.transformer`)**: Small causal self-attention Transformer (`Embedding`, `LayerNorm`, `GELU`, residual blocks) with autoregressive text completion and causal attention matrix inspection.
- **Tabular & Export (`nn_scratch.export`)**: Upload CSV datasets, fit and evaluate an MLP, quantize weights to INT8, and export standalone inference snippets in Python, JavaScript, C#, or Rust.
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
