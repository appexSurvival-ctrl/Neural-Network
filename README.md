# Build Your Own Neural Network (Polyglot Edition)

A complete, from-scratch neural network repository covering every language and architecture track from the **Build your own Neural Network** curriculum—anchored by an optimized pure-Python deep learning & autograd engine (`nn_scratch`) alongside standalone implementations in **C#**, **F#**, **Go**, **Haskell**, **JavaScript**, **Java**, and **Rust**.

## Curriculum Coverage

| Language | Track / Topic | Implementation |
| --- | --- | --- |
| **Python** | Scalar Autograd (*Zero to Hero*) | [`nn_scratch/scalar.py`](nn_scratch/scalar.py) |
| **Python** | Tensor Autograd & PyTorch Internals (*SlowTorch*, *Build DL From Scratch*) | [`nn_scratch/tensor.py`](nn_scratch/tensor.py), [`nn_scratch/nn.py`](nn_scratch/nn.py), [`nn_scratch/optim.py`](nn_scratch/optim.py), [`nn_scratch/losses.py`](nn_scratch/losses.py) |
| **Python** | Neural Network in 11 Lines | [`examples/minimal_11_lines.py`](examples/minimal_11_lines.py) |
| **Python** | Optical Character Recognition (8×8 Digits) | [`examples/demo_digits.py`](examples/demo_digits.py) |
| **Python** | Convolutional Neural Network (Traffic Signs) | [`nn_scratch/cnn.py`](nn_scratch/cnn.py), [`examples/demo_traffic_signs_cnn.py`](examples/demo_traffic_signs_cnn.py) |
| **Python** | Music Generation with LSTM (+ WAV Synth) | [`nn_scratch/rnn.py`](nn_scratch/rnn.py), [`examples/demo_music_lstm.py`](examples/demo_music_lstm.py) |
| **Python** | 2D Spiral Classification + Visualizations | [`examples/demo_spiral.py`](examples/demo_spiral.py), [`nn_scratch/viz.py`](nn_scratch/viz.py) |
| **C#** | Neural Network OCR (.NET 10) | [`languages/csharp/`](languages/csharp/) |
| **F#** | Functional Neural Networks: Training & Evaluation (.NET 10) | [`languages/fsharp/`](languages/fsharp/) |
| **JavaScript** | Perceptron & `Float64Array` MLP (*The Nature of Code*) | [`languages/javascript/`](languages/javascript/) |
| **Java** | Matrix-based Neural Network (*The Nature of Code*) | [`languages/java/`](languages/java/) |
| **Go** | Flat-slice MLP & Momentum SGD from Scratch | [`languages/go/`](languages/go/) |
| **Haskell** | Type-Safe Neural Networks (`DataKinds` + `GADTs`) | [`languages/haskell/`](languages/haskell/) |
| **Rust** | Deep Learning from First Principles (`AdamW` + MLP) | [`languages/rust/`](languages/rust/) |

## Running Locally

### Launch Interactive Live GUI Demo (Recommended for Presentations)
```powershell
python app.py
```
Opens the 4-tab **GlassBox NN Playground** at `http://127.0.0.1:8765`:
1. **Boundary Lab** — Live training on Spirals/Moons/XOR, click-to-add points, real-time Weight X-Ray
2. **Draw Digit OCR** — Draw 0–9 with your mouse and compare Python vs Browser JS inference live
3. **CNN Filter X-Ray** — Inspect `Conv2D` + `ReLU` feature maps on noisy/shifted traffic signs
4. **LSTM Music Studio & Benchmark** — Pick seed notes, play generated melodies via Web Audio, and run the Scalar vs Tensor speed race

### Python CLI Demos & Tests (Pure Python + Pillow)
```powershell
python -m unittest discover -s tests -v
python examples/benchmark.py
python examples/minimal_11_lines.py
python examples/demo_spiral.py
python examples/demo_digits.py
python examples/demo_traffic_signs_cnn.py
python examples/demo_music_lstm.py
```

### C# & F# (.NET 10)
```powershell
dotnet run --project languages/csharp/NeuralNetworkOcr.csproj
dotnet run --project languages/fsharp/NeuralNetworkFSharp.fsproj
```

### JavaScript (Node.js) & Java (JDK 17+)
```powershell
node --test languages/javascript/nn.test.js
node languages/javascript/demo.js

javac languages/java/Matrix.java languages/java/NeuralNetwork.java languages/java/Main.java
java -cp languages/java Main
```

### Go, Haskell & Rust (when those toolchains are installed)
```powershell
cd languages/go && go test ./... && go run .
cd languages/haskell && cabal run
cd languages/rust && cargo test && cargo run
```
