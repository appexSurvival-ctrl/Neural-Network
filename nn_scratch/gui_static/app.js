"use strict";

const PALETTE = [
  [59, 130, 246],
  [244, 63, 94],
  [16, 185, 129],
];

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

// --- Navigation Tabs ---
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel-grid").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "ocr" && !ocrInitialized) initOcr();
    if (btn.dataset.tab === "cnn" && !cnnLoaded) refreshCnn();
    if (btn.dataset.tab === "face" && !faceLoaded) initFaceTab();
  });
});

// ================= TAB 1: BOUNDARY LAB =================
let labRunning = false;
let labInFlight = false;
let labState = null;
let labHistory = [];

const labCanvas = document.getElementById("lab-canvas");
const labCtx = labCanvas.getContext("2d");

function labConfig() {
  return {
    dataset: document.getElementById("lab-dataset").value,
    activation: document.getElementById("lab-activation").value,
    optimizer: document.getElementById("lab-optimizer").value,
    hidden: Number(document.getElementById("lab-hidden").value),
    lr: Number(document.getElementById("lab-lr").value),
    layer_norm: document.getElementById("lab-ln").checked,
  };
}

document.getElementById("lab-hidden").addEventListener("input", (e) => {
  document.getElementById("lab-hidden-val").textContent = e.target.value;
});
document.getElementById("lab-lr").addEventListener("input", (e) => {
  document.getElementById("lab-lr-val").textContent = e.target.value;
});

function renderLab(snap) {
  labState = snap;
  document.getElementById("m-epoch").textContent = snap.epoch;
  document.getElementById("m-loss").textContent = snap.train_loss.toFixed(3);
  document.getElementById("m-acc").textContent = `${(snap.val_acc * 100).toFixed(1)}%`;
  document.getElementById("m-gn").textContent = snap.grad_norm.toFixed(2);
  document.getElementById("m-params").textContent = snap.params;

  const res = snap.res;
  const nc = snap.n_classes;
  const off = document.createElement("canvas");
  off.width = res;
  off.height = res;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(res, res);
  for (let i = 0; i < res * res; i++) {
    let r = 0, g = 0, b = 0;
    for (let c = 0; c < nc; c++) {
      const p = snap.grid_probs[i * nc + c];
      r += PALETTE[c][0] * p;
      g += PALETTE[c][1] * p;
      b += PALETTE[c][2] * p;
    }
    const idx = i * 4;
    imgData.data[idx] = Math.round(r * 0.55 + 14);
    imgData.data[idx + 1] = Math.round(g * 0.55 + 20);
    imgData.data[idx + 2] = Math.round(b * 0.55 + 32);
    imgData.data[idx + 3] = 255;
  }
  octx.putImageData(imgData, 0, 0);

  const W = labCanvas.width;
  const H = labCanvas.height;
  labCtx.imageSmoothingEnabled = true;
  labCtx.drawImage(off, 0, 0, W, H);

  const [xmin, xmax, ymin, ymax] = snap.bounds;
  for (const [wx, wy, cls] of snap.points) {
    const px = ((wx - xmin) / (xmax - xmin)) * W;
    const py = ((ymax - wy) / (ymax - ymin)) * H;
    const col = PALETTE[cls % PALETTE.length];
    labCtx.beginPath();
    labCtx.arc(px, py, 5, 0, Math.PI * 2);
    labCtx.fillStyle = `rgb(${col[0]}, ${col[1]}, ${col[2]})`;
    labCtx.fill();
    labCtx.lineWidth = 1.6;
    labCtx.strokeStyle = "#ffffff";
    labCtx.stroke();
  }

  drawLabChart();
  drawWeightXray(snap.layer_weights);
  renderGradHealth(snap.grad_health || []);
}

function renderGradHealth(health) {
  const box = document.getElementById("lab-health");
  if (!health.length) {
    box.innerHTML = '<div class="health-item"><span>Step model to inspect gradients</span></div>';
    return;
  }
  box.innerHTML = health
    .filter((h) => h.name.includes("weight"))
    .map(
      (h) => `<div class="health-item ${h.status}" title="${h.advice}">
        <span>${h.name.replace("net.layers.", "L")}</span>
        <strong>${h.status.toUpperCase()} (${h.norm.toFixed(3)})</strong>
      </div>`
    )
    .join("");
}

function drawLabChart() {
  const c = document.getElementById("lab-chart");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (labHistory.length < 2) return;
  const losses = labHistory.map((h) => h.train_loss);
  const accs = labHistory.map((h) => h.val_acc);
  const maxL = Math.max(1.0, ...losses);

  const drawLine = (vals, minV, maxV, color) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    vals.forEach((v, i) => {
      const x = 12 + (i / (vals.length - 1)) * (c.width - 24);
      const y = c.height - 14 - ((v - minV) / Math.max(1e-6, maxV - minV)) * (c.height - 32);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawLine(losses, 0, maxL, "#38bdf8");
  drawLine(accs, 0, 1.05, "#10b981");
  ctx.fillStyle = "#38bdf8";
  ctx.font = "11px sans-serif";
  ctx.fillText("Train Loss", 14, 15);
  ctx.fillStyle = "#10b981";
  ctx.fillText("Val Acc", 90, 15);
}

function drawWeightXray(layers) {
  const c = document.getElementById("lab-xray");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!layers || layers.length === 0) return;

  const cols = layers.length + 1;
  const colX = (i) => 28 + (i / (cols - 1)) * (c.width - 56);
  const counts = [layers[0].sample.length, ...layers.map((l) => l.sample[0].length)];

  const nodePos = counts.map((n, li) => {
    const arr = [];
    for (let j = 0; j < n; j++) {
      const y = 20 + ((j + 0.5) / n) * (c.height - 40);
      arr.push([colX(li), y]);
    }
    return arr;
  });

  layers.forEach((l, li) => {
    const mat = l.sample;
    for (let r = 0; r < mat.length; r++) {
      for (let k = 0; k < mat[r].length; k++) {
        const w = mat[r][k];
        const mag = Math.min(1.0, Math.abs(w));
        ctx.beginPath();
        ctx.moveTo(nodePos[li][r][0], nodePos[li][r][1]);
        ctx.lineTo(nodePos[li + 1][k][0], nodePos[li + 1][k][1]);
        ctx.strokeStyle =
          w >= 0 ? `rgba(56,189,248,${0.15 + 0.75 * mag})` : `rgba(244,63,94,${0.15 + 0.75 * mag})`;
        ctx.lineWidth = 0.7 + 2.2 * mag;
        ctx.stroke();
      }
    }
  });

  nodePos.forEach((col) => {
    col.forEach(([nx, ny]) => {
      ctx.beginPath();
      ctx.arc(nx, ny, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "#e2e8f0";
      ctx.fill();
    });
  });
}

async function resetLab() {
  labRunning = false;
  document.getElementById("lab-toggle").textContent = "Train Live";
  const snap = await apiPost("/api/lab/init", labConfig());
  labHistory = [snap];
  renderLab(snap);
}

async function labLoop() {
  if (!labRunning || labInFlight) return;
  labInFlight = true;
  try {
    const snap = await apiPost("/api/lab/step", { epochs: 3 });
    labHistory.push(snap);
    renderLab(snap);
  } finally {
    labInFlight = false;
  }
  if (labRunning) requestAnimationFrame(() => setTimeout(labLoop, 15));
}

document.getElementById("lab-toggle").addEventListener("click", () => {
  labRunning = !labRunning;
  document.getElementById("lab-toggle").textContent = labRunning ? "Pause" : "Train Live";
  if (labRunning) labLoop();
});
document.getElementById("lab-step").addEventListener("click", async () => {
  const snap = await apiPost("/api/lab/step", { epochs: 3 });
  labHistory.push(snap);
  renderLab(snap);
});
document.getElementById("lab-reset").addEventListener("click", resetLab);
["lab-dataset", "lab-activation", "lab-optimizer", "lab-ln", "lab-hidden", "lab-lr"].forEach((id) => {
  document.getElementById(id).addEventListener("change", resetLab);
});

labCanvas.addEventListener("click", async (e) => {
  if (!labState) return;
  const rect = labCanvas.getBoundingClientRect();
  const nx = (e.clientX - rect.left) / rect.width;
  const ny = (e.clientY - rect.top) / rect.height;
  const [xmin, xmax, ymin, ymax] = labState.bounds;
  const wx = xmin + nx * (xmax - xmin);
  const wy = ymax - ny * (ymax - ymin);
  const label = Number(document.getElementById("lab-click-class").value);
  const snap = await apiPost("/api/lab/point", { x: wx, y: wy, label });
  renderLab(snap);
});

// ================= TAB 2: OCR CANVAS (REAL 28x28 MNIST RTX 5050 + 8x8 PY<->JS) =================
const ocrCanvas = document.getElementById("ocr-canvas");
const ocrCtx = ocrCanvas.getContext("2d");
let ocrMode = "mnist28";
let ocrGrid28 = new Array(784).fill(0);
let ocrGrid8 = new Array(64).fill(0);
let ocrDrawing = false;
let ocrWeights = null;
let ocrInitialized = false;

function erfApprox(x) {
  const sign = x >= 0 ? 1 : -1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

function jsForwardOcr(pixels) {
  let cur = pixels.slice();
  const layers = ocrWeights.layers;
  for (let l = 0; l < layers.length; l++) {
    const { in: inD, out: outD, w, b } = layers[l];
    const next = new Array(outD).fill(0);
    for (let o = 0; o < outD; o++) {
      let s = b[o];
      for (let i = 0; i < inD; i++) s += cur[i] * w[i * outD + o];
      next[o] = l < layers.length - 1 ? 0.5 * s * (1.0 + erfApprox(s / Math.SQRT2)) : s;
    }
    cur = next;
  }
  const maxV = Math.max(...cur);
  const exps = cur.map((v) => Math.exp(v - maxV));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function renderOcrGrid() {
  const dim = ocrMode === "mnist28" ? 28 : 8;
  const grid = ocrMode === "mnist28" ? ocrGrid28 : ocrGrid8;
  const cell = ocrCanvas.width / dim;
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) {
      const v = Math.round(grid[r * dim + c] * 255);
      ocrCtx.fillStyle = `rgb(${v},${v},${v})`;
      ocrCtx.fillRect(c * cell, r * cell, cell, cell);
      if (dim === 8) {
        ocrCtx.strokeStyle = "#1e293b";
        ocrCtx.strokeRect(c * cell, r * cell, cell, cell);
      }
    }
  }
}

function renderOcrBars(probs) {
  document.getElementById("ocr-bars").innerHTML = probs
    .map(
      (p, d) => `<div class="bar-row">
        <span>Digit ${d}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
        <span>${(p * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

async function runOcrPredict() {
  if (ocrMode === "mnist28") {
    const res = await apiPost("/api/mnist/predict", { pixels: ocrGrid28 });
    document.getElementById("ocr-py-pred").textContent = res.pred;
    document.getElementById("ocr-right-label").textContent = "Device";
    document.getElementById("ocr-js-pred").textContent = res.device.toUpperCase();
    document.getElementById("ocr-delta").textContent = `Conf: ${(Math.max(...res.probs) * 100).toFixed(1)}%`;
    renderOcrBars(res.probs);
    return;
  }
  if (!ocrWeights) {
    const wRes = await fetch("/api/ocr/weights");
    ocrWeights = await wRes.json();
  }
  const pyRes = await apiPost("/api/ocr/predict", { pixels: ocrGrid8 });
  const jsProbs = jsForwardOcr(ocrGrid8);
  const jsPred = jsProbs.indexOf(Math.max(...jsProbs));
  const maxDiff = Math.max(...pyRes.probs.map((p, i) => Math.abs(p - jsProbs[i])));
  document.getElementById("ocr-py-pred").textContent = pyRes.pred;
  document.getElementById("ocr-right-label").textContent = "Browser JS Prediction";
  document.getElementById("ocr-js-pred").textContent = jsPred;
  document.getElementById("ocr-delta").textContent = `Max Δ: ${maxDiff.toExponential(2)}`;
  renderOcrBars(pyRes.probs);
}

async function loadOcrSample() {
  if (ocrMode === "mnist28") {
    document.getElementById("ocr-mnist-status").textContent = "Loading real MNIST test sample...";
    const s = await (await fetch("/api/mnist/sample")).json();
    ocrGrid28 = s.pixels.slice();
    renderOcrGrid();
    await runOcrPredict();
    document.getElementById("ocr-mnist-status").textContent = `Loaded real MNIST digit (True Label: ${s.label})`;
    return;
  }
  const wRes = await fetch("/api/ocr/weights");
  ocrWeights = await wRes.json();
  ocrGrid8 = ocrWeights.sample_x.slice();
  renderOcrGrid();
  await runOcrPredict();
}

async function initOcr() {
  ocrInitialized = true;
  await loadOcrSample();
}

function paintOcr(e) {
  const dim = ocrMode === "mnist28" ? 28 : 8;
  const grid = ocrMode === "mnist28" ? ocrGrid28 : ocrGrid8;
  const radius = ocrMode === "mnist28" ? 1.85 : 1.05;
  const rect = ocrCanvas.getBoundingClientRect();
  const cx = ((e.clientX - rect.left) / rect.width) * dim;
  const cy = ((e.clientY - rect.top) / rect.height) * dim;
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) {
      const d = Math.hypot(c + 0.5 - cx, r + 0.5 - cy);
      if (d < radius) {
        const val = Math.max(0, 1.0 - (d / radius) * 0.75);
        grid[r * dim + c] = Math.min(1.0, Math.max(grid[r * dim + c], val));
      }
    }
  }
  renderOcrGrid();
}

ocrCanvas.addEventListener("mousedown", (e) => { ocrDrawing = true; paintOcr(e); });
ocrCanvas.addEventListener("mousemove", (e) => { if (ocrDrawing) paintOcr(e); });
window.addEventListener("mouseup", () => { if (ocrDrawing) { ocrDrawing = false; runOcrPredict(); } });

document.getElementById("ocr-mode").addEventListener("change", (e) => {
  ocrMode = e.target.value;
  document.getElementById("ocr-subtitle").textContent =
    ocrMode === "mnist28"
      ? "RTX 5050 CNN trained on 60,000 real human handwritten digits"
      : "Python Backend vs Browser JS (Zero-Dependency Portability)";
  loadOcrSample();
});
document.getElementById("ocr-train-mnist").addEventListener("click", async () => {
  const st = document.getElementById("ocr-mnist-status");
  st.textContent = "Training on 60,000 real MNIST digits on RTX 5050 GPU...";
  const res = await apiPost("/api/mnist/train", { epochs: 3 });
  st.textContent = `Trained 60k MNIST on ${res.device} in ${res.train_sec}s -> Test Acc: ${(res.test_acc * 100).toFixed(2)}%`;
  await loadOcrSample();
});
document.getElementById("ocr-predict").addEventListener("click", runOcrPredict);
document.getElementById("ocr-sample").addEventListener("click", loadOcrSample);
document.getElementById("ocr-clear").addEventListener("click", () => {
  if (ocrMode === "mnist28") ocrGrid28.fill(0);
  else ocrGrid8.fill(0);
  renderOcrGrid();
  runOcrPredict();
});

// ================= TAB 3: CNN FILTER X-RAY =================
let cnnLoaded = false;

function renderCnnResponse(res) {
  const c = document.getElementById("cnn-input");
  const ctx = c.getContext("2d");
  const off = document.createElement("canvas");
  off.width = 16;
  off.height = 16;
  const octx = off.getContext("2d");
  const img = octx.createImageData(16, 16);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const idx = (y * 16 + x) * 4;
      img.data[idx] = Math.round(res.image_rgb[0][y][x] * 255);
      img.data[idx + 1] = Math.round(res.image_rgb[1][y][x] * 255);
      img.data[idx + 2] = Math.round(res.image_rgb[2][y][x] * 255);
      img.data[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, c.width, c.height);

  document.getElementById("cnn-probs").innerHTML = res.probs
    .map(
      (p, i) => `<div class="bar-row">
        <span>${res.names[i]}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
        <span>${(p * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");

  const grid = document.getElementById("cnn-fmaps");
  grid.innerHTML = "";
  res.feature_maps.forEach((fm, idx) => {
    const card = document.createElement("div");
    card.className = "fmap-card";
    const fc = document.createElement("canvas");
    fc.width = 98;
    fc.height = 98;
    const fctx = fc.getContext("2d");
    const mOff = document.createElement("canvas");
    mOff.width = 14;
    mOff.height = 14;
    const moctx = mOff.getContext("2d");
    const mImg = moctx.createImageData(14, 14);
    for (let i = 0; i < 196; i++) {
      const v = fm[i];
      mImg.data[i * 4] = Math.round(20 + 220 * v * v);
      mImg.data[i * 4 + 1] = Math.round(30 + 210 * v);
      mImg.data[i * 4 + 2] = Math.round(70 + 185 * Math.sqrt(v));
      mImg.data[i * 4 + 3] = 255;
    }
    moctx.putImageData(mImg, 0, 0);
    fctx.imageSmoothingEnabled = false;
    fctx.drawImage(mOff, 0, 0, 98, 98);
    const label = document.createElement("span");
    label.textContent = `Filter #${idx + 1}`;
    card.appendChild(fc);
    card.appendChild(label);
    grid.appendChild(card);
  });
}

async function refreshCnn() {
  cnnLoaded = true;
  const cls = Number(document.getElementById("cnn-cls").value);
  const noise = Number(document.getElementById("cnn-noise").value);
  const dx = Number(document.getElementById("cnn-dx").value);
  const dy = Number(document.getElementById("cnn-dy").value);
  document.getElementById("cnn-noise-val").textContent = noise.toFixed(2);
  document.getElementById("cnn-dx-val").textContent = dx;
  document.getElementById("cnn-dy-val").textContent = dy;

  const res = await apiPost("/api/cnn/inspect", { cls, noise, dx, dy });
  renderCnnResponse(res);
}

document.getElementById("cnn-upload").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    const res = await apiPost("/api/cnn/inspect_image", { b64: reader.result });
    renderCnnResponse(res);
  };
  reader.readAsDataURL(file);
});

["cnn-cls", "cnn-noise", "cnn-dx", "cnn-dy"].forEach((id) => {
  document.getElementById(id).addEventListener("input", refreshCnn);
});

// ================= TAB 4: LSTM MUSIC & BENCHMARK =================
const NOTE_NAMES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"];
const NOTE_FREQS = [261.63, 293.66, 329.63, 349.23, 392.0, 440.0, 493.88, 523.25];
let seedNotes = [0, 2, 4, 7];
let lastGen = null;
let audioCtx = null;

function playTone(freq, dur = 0.2) {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "triangle";
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.001, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.22, audioCtx.currentTime + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + dur);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + dur + 0.02);
}

const piano = document.getElementById("lstm-piano");
NOTE_NAMES.forEach((name, idx) => {
  const k = document.createElement("div");
  k.className = "key";
  k.textContent = name;
  k.addEventListener("click", () => {
    playTone(NOTE_FREQS[idx], 0.22);
    seedNotes.push(idx);
    if (seedNotes.length > 4) seedNotes.shift();
    document.getElementById("lstm-seed-text").textContent = seedNotes.map((i) => NOTE_NAMES[i]).join(" → ");
    k.classList.add("active");
    setTimeout(() => k.classList.remove("active"), 180);
  });
  piano.appendChild(k);
});

document.getElementById("lstm-reset-seed").addEventListener("click", () => {
  seedNotes = [0, 2, 4, 7];
  document.getElementById("lstm-seed-text").textContent = seedNotes.map((i) => NOTE_NAMES[i]).join(" → ");
});

function playGeneratedSequence(data) {
  const roll = document.getElementById("lstm-roll");
  roll.innerHTML = "";
  const pills = data.notes.map((n) => {
    const el = document.createElement("span");
    el.className = "note-pill";
    el.textContent = n;
    roll.appendChild(el);
    return el;
  });

  data.freqs.forEach((f, idx) => {
    setTimeout(() => {
      pills.forEach((p) => p.classList.remove("playing"));
      pills[idx].classList.add("playing");
      playTone(f, 0.2);
    }, idx * 210);
  });
}

document.getElementById("lstm-gen").addEventListener("click", async () => {
  lastGen = await apiPost("/api/lstm/generate", { seed: seedNotes, length: 16 });
  playGeneratedSequence(lastGen);
});
document.getElementById("lstm-replay").addEventListener("click", () => {
  if (lastGen) playGeneratedSequence(lastGen);
});

document.getElementById("bench-run").addEventListener("click", async () => {
  const box = document.getElementById("bench-results");
  box.textContent = "Running ScalarMLP vs Tensor MLP vs RTX CUDA GPU benchmark...";
  const b = await apiPost("/api/benchmark", {});
  const gb = b.gpu_bench;
  const gpuLine = gb && gb.cuda_available
    ? `<div><strong>${gb.gpu_name} CUDA</strong> (1024×1024 FP32): ${gb.gpu_sec}s (<strong>${gb.gpu_gflops} GFLOP/s</strong>, ${gb.gpu_speedup}× vs PyTorch CPU)</div>`
    : `<div><strong>PyTorch CPU</strong> (1024×1024 FP32): ${gb ? gb.cpu_sec : "—"}s (${gb ? gb.cpu_gflops : "—"} GFLOP/s)</div>`;
  box.innerHTML = `
    <div><strong>Active Pure-Python Backend:</strong> <code>${b.backend.backend}</code></div>
    <div><strong>ScalarMLP</strong> (<code>__slots__</code> + fused dot): ${b.scalar_sec}s (${b.scalar_sps} steps/s)</div>
    <div><strong>Tensor MLP</strong> (<code>map(mul)</code> GEMM): ${b.tensor_sec}s (${b.tensor_sps} steps/s) — <span style="color:#10b981;font-weight:700">${b.speedup}× vs Scalar</span></div>
    ${gpuLine}
  `;
});

// ================= TAB 5: MINI-TRANSFORMER & ATTENTION X-RAY =================
function drawAttentionHeatmap(canvasId, mat, tokens) {
  const c = document.getElementById(canvasId);
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!mat || !mat.length) return;

  const n = Math.min(mat.length, 14);
  const pad = 24;
  const size = c.width - pad - 8;
  const cell = size / n;

  for (let i = 0; i < n; i++) {
    const tok = tokens[i] === " " ? "␣" : tokens[i];
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText(tok, 6, pad + i * cell + cell * 0.65);
    ctx.fillText(tok, pad + i * cell + cell * 0.35, 16);

    for (let j = 0; j < n; j++) {
      const v = mat[i][j] || 0;
      if (j > i) {
        ctx.fillStyle = "#0b1120";
      } else {
        ctx.fillStyle = `rgba(56, 189, 248, ${Math.min(1, 0.08 + v * 1.15)})`;
      }
      ctx.fillRect(pad + j * cell, pad + i * cell, cell - 1, cell - 1);
    }
  }
}

document.getElementById("gpt-train").addEventListener("click", async () => {
  const text = document.getElementById("gpt-corpus").value;
  const stats = document.getElementById("gpt-stats");
  stats.textContent = "Training MiniGPT...";
  try {
    const res = await apiPost("/api/transformer/train", { text, steps: 45 });
    stats.innerHTML = `Vocab: <strong>${res.vocab_size}</strong> &bull; Params: <strong>${res.params}</strong> &bull; Loss: <strong>${res.final_loss}</strong> &bull; Next-Token Acc: <strong style="color:#10b981">${(res.acc * 100).toFixed(1)}%</strong>`;
    if (res.attn_maps.length >= 2) {
      drawAttentionHeatmap("gpt-attn-0", res.attn_maps[0], res.tokens);
      drawAttentionHeatmap("gpt-attn-1", res.attn_maps[1], res.tokens);
    }
  } catch (err) {
    stats.textContent = `Error: ${err.message}`;
  }
});

document.getElementById("gpt-gen").addEventListener("click", async () => {
  const prompt = document.getElementById("gpt-prompt").value;
  const res = await apiPost("/api/transformer/generate", { prompt, max_new: 24 });
  document.getElementById("gpt-out").textContent = res.generated;
  if (res.attn_maps.length >= 2) {
    drawAttentionHeatmap("gpt-attn-0", res.attn_maps[0], res.tokens);
    drawAttentionHeatmap("gpt-attn-1", res.attn_maps[1], res.tokens);
  }
});

// ================= TAB 6: CUSTOM CSV & EDGE EXPORT =================
const SAMPLE_CSV = [
  "sepal_len,sepal_wid,petal_len,species",
  "5.1,3.5,1.4,setosa", "4.9,3.0,1.4,setosa", "5.4,3.9,1.7,setosa", "4.6,3.4,1.4,setosa",
  "5.0,3.6,1.4,setosa", "4.8,3.1,1.6,setosa", "5.2,3.5,1.5,setosa", "4.7,3.2,1.3,setosa",
  "7.0,3.2,4.7,versicolor", "6.4,3.2,4.5,versicolor", "6.9,3.1,4.9,versicolor", "5.5,2.3,4.0,versicolor",
  "6.5,2.8,4.6,versicolor", "5.7,2.8,4.5,versicolor", "6.3,3.3,4.7,versicolor", "5.8,2.7,4.1,versicolor",
  "6.3,3.3,6.0,virginica", "5.8,2.7,5.1,virginica", "7.1,3.0,5.9,virginica", "6.5,3.0,5.8,virginica",
  "7.6,3.0,6.6,virginica", "6.7,2.5,5.8,virginica", "7.2,3.6,6.1,virginica", "6.4,2.8,5.6,virginica",
].join("\n");

document.getElementById("csv-sample").addEventListener("click", () => {
  document.getElementById("csv-text").value = SAMPLE_CSV;
});
document.getElementById("csv-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => { document.getElementById("csv-text").value = reader.result; };
  reader.readAsText(file);
});

function renderQuantExport(data) {
  const q = data.quantization;
  document.getElementById("exp-ratio").textContent = `INT8: ${q.compression_ratio}× (${q.fp32_bytes}B → ${q.int8_bytes}B)`;
  document.getElementById("exp-code").textContent = data.exported_code;
}

document.getElementById("csv-train").addEventListener("click", async () => {
  const csv = document.getElementById("csv-text").value;
  const lang = document.getElementById("exp-lang").value;
  const box = document.getElementById("csv-metrics");
  try {
    const res = await apiPost("/api/csv/train", { csv, hidden: 24, epochs: 45, lang });
    box.innerHTML = `Samples: <strong>${res.samples}</strong> &bull; Features: <code>${res.features.join(", ")}</code> &bull; Classes: <code>${res.classes.join(", ")}</code><br/>Train Acc: <strong>${(res.train_acc * 100).toFixed(1)}%</strong> &bull; Val Acc: <strong style="color:#10b981">${(res.val_acc * 100).toFixed(1)}%</strong>`;
    document.getElementById("exp-source").value = "csv";
    renderQuantExport(res);
  } catch (err) {
    box.textContent = `Error: ${err.message}`;
  }
});

document.getElementById("exp-btn").addEventListener("click", async () => {
  const source = document.getElementById("exp-source").value;
  const lang = document.getElementById("exp-lang").value;
  const res = await apiPost("/api/export", { source, lang });
  renderQuantExport(res);
});

document.getElementById("exp-copy").addEventListener("click", async () => {
  const text = document.getElementById("exp-code").textContent;
  await navigator.clipboard.writeText(text);
  document.getElementById("exp-copy").textContent = "Copied!";
  setTimeout(() => { document.getElementById("exp-copy").textContent = "Copy Code"; }, 1200);
});

// ================= TAB 7: FACE RECOGNITION (VGGFace2 160x160 + LIVE CAM) =================
let faceLoaded = false;
let faceUploadA = null;
let faceUploadB = null;

function drawEmbComparison(ea, eb) {
  const c = document.getElementById("face-emb-chart");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const mid = c.height / 2;
  ctx.strokeStyle = "#25334d";
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(c.width, mid);
  ctx.stroke();

  const bw = c.width / ea.length;
  for (let i = 0; i < ea.length; i++) {
    const x = i * bw + 2;
    const w = Math.max(2, (bw - 6) / 2);
    const ha = ea[i] * (mid - 6) * 2.2;
    const hb = eb[i] * (mid - 6) * 2.2;
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(x, ha >= 0 ? mid - ha : mid, w, Math.min(mid - 2, Math.abs(ha)));
    ctx.fillStyle = "#f43f5e";
    ctx.fillRect(x + w + 1, hb >= 0 ? mid - hb : mid, w, Math.min(mid - 2, Math.abs(hb)));
  }
}

function renderEnrolledGallery(items) {
  const row = document.getElementById("face-gallery");
  if (!items || !items.length) {
    row.innerHTML = '<span class="muted">No enrolled people yet. Enable Camera → Enroll Live Face!</span>';
    return;
  }
  row.innerHTML = "";
  items.forEach((item) => {
    const chip = document.createElement("div");
    chip.className = "gal-chip";
    chip.innerHTML = `<img src="${item.preview}" alt="${item.name}"/><strong>${item.name}</strong>`;
    const btnA = document.createElement("button");
    btnA.textContent = "→A";
    btnA.onclick = () => { faceUploadA = item.preview; document.getElementById("face-img-a").src = item.preview; if (faceUploadB) verifyFaces(); };
    const btnB = document.createElement("button");
    btnB.textContent = "→B";
    btnB.onclick = () => { faceUploadB = item.preview; document.getElementById("face-img-b").src = item.preview; if (faceUploadA) verifyFaces(); };
    const del = document.createElement("button");
    del.textContent = "×";
    del.onclick = async () => {
      const res = await apiPost("/api/face/gallery/remove", { name: item.name });
      renderEnrolledGallery(res.enrolled);
    };
    chip.append(btnA, btnB, del);
    row.appendChild(chip);
  });
}

async function initFaceTab() {
  faceLoaded = true;
  const res = await (await fetch("/api/face/gallery")).json();
  renderEnrolledGallery(res.enrolled);
  toggleSyntheticSelectors();
}

function toggleSyntheticSelectors() {
  const isVgg = document.getElementById("face-engine").value === "vggface2";
  document.getElementById("face-id-a").style.display = isVgg ? "none" : "block";
  document.getElementById("face-id-b").style.display = isVgg ? "none" : "block";
}

async function verifyFaces() {
  faceLoaded = true;
  const engine = document.getElementById("face-engine").value;
  if (engine === "vggface2" && (!faceUploadA || !faceUploadB)) {
    document.getElementById("face-matches").textContent =
      "Snap or upload BOTH Face A & Face B (real photos) to compare with VGGFace2.";
    return;
  }
  const specA = faceUploadA ? { b64: faceUploadA } : { id: Number(document.getElementById("face-id-a").value), variant: 0 };
  const specB = faceUploadB ? { b64: faceUploadB } : { id: Number(document.getElementById("face-id-b").value), variant: 2 };
  try {
    const res = await apiPost("/api/face/verify", { engine, a: specA, b: specB });
    document.getElementById("face-img-a").src = res.preview_a;
    document.getElementById("face-img-b").src = res.preview_b;
    document.getElementById("face-src-a").textContent = res.src_a;
    document.getElementById("face-src-b").textContent = res.src_b;
    document.getElementById("face-sim").textContent = res.similarity.toFixed(3);
    document.getElementById("face-dist").textContent = res.distance.toFixed(3);

    const verdict = document.getElementById("face-verdict");
    verdict.textContent = res.same_person ? "SAME PERSON" : "DIFFERENT PERSON";
    verdict.style.borderColor = res.same_person ? "#10b981" : "#f43f5e";
    verdict.style.color = res.same_person ? "#10b981" : "#f43f5e";
    document.getElementById("face-matches").innerHTML =
      `Match A: <strong>${res.match_a.name}</strong> (${res.match_a.sim}) &bull; ` +
      `Match B: <strong>${res.match_b.name}</strong> (${res.match_b.sim})`;
    drawEmbComparison(res.emb_a, res.emb_b);
  } catch (err) {
    document.getElementById("face-matches").textContent = err.message;
  }
}

function wireFaceUpload(inputId, imgId, setter) {
  document.getElementById(inputId).addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      setter(reader.result);
      document.getElementById(imgId).src = reader.result;
      if (faceUploadA && faceUploadB) verifyFaces();
    };
    reader.readAsDataURL(file);
  });
}

wireFaceUpload("face-upload-a", "face-img-a", (v) => { faceUploadA = v; });
wireFaceUpload("face-upload-b", "face-img-b", (v) => { faceUploadB = v; });

// --- Live Browser Camera (320x240 High-Res getUserMedia + MTCNN Landmark Overlay) ---
let camStream = null;
let camLiveDetect = false;
let camInFlight = false;
const camVideo = document.getElementById("cam-video");
const camOverlay = document.getElementById("cam-overlay");
const camCtx = camOverlay.getContext("2d");
const camCapture = document.createElement("canvas");
camCapture.width = 320;
camCapture.height = 240;
const camCapCtx = camCapture.getContext("2d");

function grabCameraDataUrl() {
  if (!camStream || camVideo.readyState < 2) return null;
  camCapCtx.drawImage(camVideo, 0, 0, camCapture.width, camCapture.height);
  return camCapture.toDataURL("image/jpeg", 0.88);
}

document.getElementById("cam-enable").addEventListener("click", async () => {
  const st = document.getElementById("cam-status");
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
    camLiveDetect = false;
    document.getElementById("cam-enable").textContent = "Enable Camera";
    document.getElementById("cam-live").textContent = "Live Detect: OFF";
    camCtx.clearRect(0, 0, camOverlay.width, camOverlay.height);
    st.textContent = "Camera stopped.";
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    st.textContent = "Camera API requires localhost or HTTPS in a modern browser.";
    return;
  }
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    camVideo.srcObject = camStream;
    document.getElementById("cam-enable").textContent = "Stop Camera";
    st.textContent = "Camera active! Click 'Enroll Live Face' or 'Live Detect'.";
  } catch (err) {
    st.textContent = `Camera permission error: ${err.message}`;
  }
});

async function camDetectLoop() {
  if (!camLiveDetect || !camStream || camInFlight) return;
  const b64 = grabCameraDataUrl();
  if (!b64) {
    if (camLiveDetect) setTimeout(camDetectLoop, 100);
    return;
  }
  camInFlight = true;
  try {
    const engine = document.getElementById("face-engine").value;
    const res = await apiPost("/api/face/detect_live", { b64, engine });
    camCtx.clearRect(0, 0, camOverlay.width, camOverlay.height);
    if (res.frame_w > 0 && res.frame_h > 0) {
      const sx = camOverlay.width / res.frame_w;
      const sy = camOverlay.height / res.frame_h;
      res.faces.forEach((f) => {
        const [bx, by, bw, bh] = f.box;
        const rx = bx * sx, ry = by * sy, rw = bw * sx, rh = bh * sy;
        const col = f.known ? "#10b981" : "#38bdf8";
        camCtx.strokeStyle = col;
        camCtx.lineWidth = 2.5;
        camCtx.strokeRect(rx, ry, rw, rh);
        if (f.landmarks && f.landmarks.length) {
          camCtx.fillStyle = "#facc15";
          f.landmarks.forEach(([lx, ly]) => {
            camCtx.beginPath();
            camCtx.arc(lx * sx, ly * sy, 2.5, 0, Math.PI * 2);
            camCtx.fill();
          });
        }
        const tag = `${f.match} (${(f.sim * 100).toFixed(0)}%)`;
        camCtx.fillStyle = "rgba(15, 23, 42, 0.85)";
        camCtx.fillRect(rx, Math.max(0, ry - 20), Math.max(125, tag.length * 7.5), 18);
        camCtx.fillStyle = col;
        camCtx.font = "bold 12px sans-serif";
        camCtx.fillText(tag, rx + 4, Math.max(13, ry - 6));
      });
    }
    document.getElementById("cam-status").textContent =
      `Faces: ${res.faces.length} | Latency: ${res.latency_ms} ms (${engine})`;
  } catch (err) {
    document.getElementById("cam-status").textContent = `Detect error: ${err.message}`;
  } finally {
    camInFlight = false;
  }
  if (camLiveDetect) setTimeout(camDetectLoop, 55);
}

document.getElementById("cam-live").addEventListener("click", () => {
  if (!camStream) {
    document.getElementById("cam-status").textContent = "Enable Camera first!";
    return;
  }
  camLiveDetect = !camLiveDetect;
  document.getElementById("cam-live").textContent = camLiveDetect ? "Live Detect: ON" : "Live Detect: OFF";
  if (!camLiveDetect) camCtx.clearRect(0, 0, camOverlay.width, camOverlay.height);
  else camDetectLoop();
});

document.getElementById("cam-enroll").addEventListener("click", async () => {
  const b64 = grabCameraDataUrl();
  if (!b64) {
    document.getElementById("cam-status").textContent = "Enable Camera before enrolling!";
    return;
  }
  const name = document.getElementById("cam-enroll-name").value || "You";
  const res = await apiPost("/api/face/enroll", { name, b64 });
  renderEnrolledGallery(res.gallery);
  document.getElementById("cam-status").textContent =
    `Enrolled '${res.enrolled}' (${res.detected_face_box ? "MTCNN Face Aligned 160×160" : "Center Crop"})!`;
});

document.getElementById("cam-snap-a").addEventListener("click", () => {
  const b64 = grabCameraDataUrl();
  if (b64) { faceUploadA = b64; document.getElementById("face-img-a").src = b64; if (faceUploadB) verifyFaces(); }
});
document.getElementById("cam-snap-b").addEventListener("click", () => {
  const b64 = grabCameraDataUrl();
  if (b64) { faceUploadB = b64; document.getElementById("face-img-b").src = b64; if (faceUploadA) verifyFaces(); }
});

document.getElementById("face-verify").addEventListener("click", verifyFaces);
document.getElementById("face-engine").addEventListener("change", () => { toggleSyntheticSelectors(); verifyFaces(); });
["face-id-a", "face-id-b"].forEach((id) => {
  document.getElementById(id).addEventListener("change", verifyFaces);
});
document.getElementById("face-clear-uploads").addEventListener("click", () => {
  faceUploadA = null;
  faceUploadB = null;
  document.getElementById("face-upload-a").value = "";
  document.getElementById("face-upload-b").value = "";
  document.getElementById("face-img-a").removeAttribute("src");
  document.getElementById("face-img-b").removeAttribute("src");
  verifyFaces();
});

document.getElementById("face-train-both").addEventListener("click", async () => {
  const box = document.getElementById("face-bench");
  box.textContent = "Training nn_scratch, TensorFlow 2, and RTX CUDA encoders...";
  const res = await apiPost("/api/face/train", {});
  box.innerHTML =
    `<div><strong>nn_scratch</strong> (${res.scratch.params} params, ${res.scratch.sec}s): ` +
    `same_sim=${res.scratch.mean_same_sim} vs diff_sim=${res.scratch.mean_diff_sim}</div>` +
    `<div><strong>TensorFlow ${res.tensorflow.version}</strong> (${res.tensorflow.params} params, ${res.tensorflow.sec}s): ` +
    `same_sim=${res.tensorflow.mean_same_sim} vs diff_sim=${res.tensorflow.mean_diff_sim}</div>` +
    `<div><strong>PyTorch (${res.cuda.device} — ${res.cuda.gpu_name})</strong> (${res.cuda.params} params, ${res.cuda.sec}s): ` +
    `same_sim=${res.cuda.mean_same_sim} vs diff_sim=${res.cuda.mean_diff_sim}</div>`;
});

async function refreshGpuPill() {
  const pill = document.getElementById("gpu-pill");
  try {
    const res = await fetch("/api/gpu");
    const g = await res.json();
    if (g.available) {
      pill.textContent = `CUDA Ready: ${g.name} (${g.total_vram_mb} MB)`;
    } else {
      pill.textContent = "CPU Mode";
    }
  } catch {
    pill.textContent = "CPU Mode";
  }
}

// Boot Tab 1 on load
refreshGpuPill();
resetLab();
