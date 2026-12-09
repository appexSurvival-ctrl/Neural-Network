# GlassBox NN — Zero-Dependency Deep Learning Studio (Polyglot Edition)

A complete, from-scratch neural network engine & interactive studio covering **Scalar/Tensor Autograd, MLPs, CNNs, LSTMs, Self-Attention Transformers, INT8 Quantization, Edge Code-Gen, and 7 Language Implementations**.

## Startup-Ready Capabilities

- **CUDA GPU Acceleration (NVIDIA RTX 5050 / PyTorch CUDA 12.8)** ([`gpu_pipeline/`](gpu_pipeline/), [`examples/benchmark_gpu.py`](examples/benchmark_gpu.py)): Native Windows CUDA training (`RealMnistCUDA` on 60,000 real MNIST digits at 98.89% acc, `FaceNetVGGFace2` 160×160 MTCNN 512-D embeddings) + live FP32 GFLOP/s GPU vs CPU benchmarking and VRAM telemetry in the Studio UI.
- **Autograd & Modern Layers**: Scalar `Value` (`__slots__` + iterative DFS) and `Tensor` (`map(mul)` GEMM + optional Rust `cdylib` FFI acceleration via [`nn_scratch/accel.py`](nn_scratch/accel.py)), `Linear`, `LayerNorm`, `Dropout`, `GELU`, `Conv2D`, `MaxPool2D`, `LSTM`, `Embedding`, `CausalSelfAttention`, and `MiniGPT`.
- **7-Tab Interactive Studio** ([`app.py`](app.py)):
  1. **Boundary Lab**: Live 2D Spirals/Moons/XOR training, click-to-add custom points, live Weight X-Ray, and **per-layer gradient health diagnostics** (vanishing/exploding alerts).
  2. **Draw Digit OCR (`Python ↔ JS`)**: Draw `0–9` and watch Python `nn_scratch` and pure Browser JS run side-by-side inference on the exact exported JSON weights.
  3. **CNN Filter X-Ray**: Distort traffic signs (`STOP`, `YIELD`, `SPEED_LIMIT`, `TURN_RIGHT`) and inspect all 6 real `14×14` `Conv2D + ReLU` feature maps.
  4. **LSTM Music Studio & Benchmark**: Pick 4 seed notes, synthesize generated melodies via Web Audio API, and run the Scalar vs Tensor throughput race.
  5. **Mini-Transformer (`MiniGPT`)**: Train an autoregressive Transformer on custom text and visualize the causal multi-head attention heatmaps.
  6. **Custom CSV & Edge Export**: Upload/paste any CSV dataset, train & quantize to **INT8**, and compile standalone zero-dependency inference code in **Python**, **JavaScript**, **C#**, or **Rust**.
  7. **Facial Recognition Pipeline (`nn_scratch` + `TensorFlow 2` + `OpenCV`)**: Compare two portraits or upload photos (auto-cropped via OpenCV Haar Cascade), compute 16-D Siamese embeddings, and benchmark `FaceEncoderScratch` vs `TensorFlow 2 Keras`.
- **Container & CI Ready**: [`Dockerfile`](Dockerfile), [`pyproject.toml`](pyproject.toml), and [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Curriculum & Polyglot Implementations

| Language | Track / Topic | Implementation |
| --- | --- | --- |
| **Python** | Scalar & Tensor Autograd, CNN, LSTM, MiniGPT, FaceNet, Studio GUI | [`nn_scratch/`](nn_scratch/), [`tensorflow_pipeline/`](tensorflow_pipeline/), [`app.py`](app.py) |
| **C#** | Neural Network OCR (.NET 10) | [`languages/csharp/`](languages/csharp/) |
| **F#** | Functional Neural Networks: Training & Evaluation (.NET 10) | [`languages/fsharp/`](languages/fsharp/) |
| **JavaScript** | Perceptron & `Float64Array` MLP (*The Nature of Code*) | [`languages/javascript/`](languages/javascript/) |
| **Java** | Matrix-based Neural Network (*The Nature of Code*) | [`languages/java/`](languages/java/) |
| **Go** | Flat-slice MLP & Momentum SGD from Scratch | [`languages/go/`](languages/go/) |
| **Haskell** | Type-Safe Neural Networks (`DataKinds` + `GADTs`) | [`languages/haskell/`](languages/haskell/) |
| **Rust** | Deep Learning from First Principles + C-ABI `cdylib` FFI | [`languages/rust/`](languages/rust/) |

## Running Locally

### Launch Mega-Project (Neural Network Studio over Raw-Socket HTTP/1.1 Server)
```powershell
python mega_app.py --mode selector --port 8765 --rate-limit 60
# Optional auth & HTTPS:
python mega_app.py --auth-token mysecret --tls-cert cert.pem --tls-key key.pem
```
- **7-Tab Neural Network + Live Webcam Studio**: `http://127.0.0.1:8765/`
- **Raw-Socket HTTP/1.1 Inspector & WebSocket Telemetry**: `http://127.0.0.1:8765/dashboard` (`ws://.../ws`)

### Launch Interactive 7-Tab Studio (Standard)
```powershell
python app.py
# Or via Docker:
docker build -t glassbox-nn . && docker run -p 8765:8765 glassbox-nn
```

### Run Tests & Demos
```powershell
python -m unittest discover -s tests -v
python examples/benchmark_gpu.py
python examples/demo_mnist_gpu.py
python examples/demo_face_recognition.py
python examples/demo_transformer.py
python examples/demo_traffic_signs_cnn.py
python examples/demo_music_lstm.py
python examples/demo_spiral.py
python examples/demo_digits.py
python examples/benchmark.py
```

### C#, F#, JavaScript & Java
```powershell
dotnet run --project languages/csharp/NeuralNetworkOcr.csproj
dotnet run --project languages/fsharp/NeuralNetworkFSharp.fsproj
node --test languages/javascript/nn.test.js
node languages/javascript/demo.js
javac languages/java/Matrix.java languages/java/NeuralNetwork.java languages/java/Main.java && java -cp languages/java Main
```
