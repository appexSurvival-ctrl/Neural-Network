"use strict";

const PALETTE = [
  [27, 107, 99],
  [189, 93, 56],
  [47, 75, 124],
];

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function safeImgSrc(src) {
  const s = String(src || "");
  if (
    s.startsWith("data:image/jpeg;base64,") ||
    s.startsWith("data:image/png;base64,") ||
    s.startsWith("data:image/webp;base64,") ||
    s.startsWith("blob:")
  ) {
    return s;
  }
  return "";
}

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

async function withBusy(btn, busyText, fn, statusEl) {
  const orig = btn.textContent;
  btn.disabled = true;
  if (busyText) btn.textContent = busyText;
  if (statusEl) statusEl.classList.remove("error");
  try {
    return await fn();
  } catch (err) {
    if (statusEl) {
      statusEl.textContent = `Error: ${err.message}`;
      statusEl.classList.add("error");
    }
    return null;
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

// --- Theme Switcher ---
const themeBtn = document.getElementById("theme-toggle");
let lastGptAttn = null;
let lastFaceEmb = null;

function applyTheme(theme) {
  if (theme === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
    themeBtn.textContent = "Light mode";
  } else {
    document.documentElement.removeAttribute("data-theme");
    themeBtn.textContent = "Dark mode";
  }
  localStorage.setItem("nn_workbench_theme", theme);
  if (labState) renderLab(labState);
  if (ocrInitialized) renderOcrGrid();
  if (lastGptAttn) {
    drawAttentionHeatmap("gpt-attn-0", lastGptAttn.maps[0], lastGptAttn.tokens);
    drawAttentionHeatmap("gpt-attn-1", lastGptAttn.maps[1], lastGptAttn.tokens);
  } else {
    drawAttentionHeatmap("gpt-attn-0", null, []);
    drawAttentionHeatmap("gpt-attn-1", null, []);
  }
  if (lastFaceEmb) drawEmbComparison(lastFaceEmb.ea, lastFaceEmb.eb);
  else drawEmbComparison([], []);
}

themeBtn.addEventListener("click", () => {
  const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
  applyTheme(next);
});

// --- Navigation Tabs ---
const tabButtons = Array.from(document.querySelectorAll(".tab"));
function activateTab(tabName) {
  const targetBtn = tabButtons.find((b) => b.dataset.tab === tabName);
  if (!targetBtn) return;
  tabButtons.forEach((b) => {
    const active = b === targetBtn;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".panel-grid").forEach((p) => p.classList.remove("active"));
  document.getElementById(`tab-${tabName}`).classList.add("active");
  if (tabName === "ocr" && !ocrInitialized) initOcr();
  if (tabName === "face" && !faceLoaded) initFaceTab();
}

tabButtons.forEach((btn, idx) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  btn.addEventListener("keydown", (e) => {
    let nextIdx = -1;
    if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabButtons.length;
    else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = tabButtons.length - 1;
    if (nextIdx >= 0) {
      e.preventDefault();
      tabButtons[nextIdx].focus();
      activateTab(tabButtons[nextIdx].dataset.tab);
    }
  });
});

// ================= TAB 1: CLASSIFIER =================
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

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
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
    if (isDark) {
      imgData.data[idx] = Math.round(r * 0.45 + 19);
      imgData.data[idx + 1] = Math.round(g * 0.45 + 21);
      imgData.data[idx + 2] = Math.round(b * 0.45 + 25);
    } else {
      imgData.data[idx] = Math.round(255 - (255 - r) * 0.28);
      imgData.data[idx + 1] = Math.round(255 - (255 - g) * 0.28);
      imgData.data[idx + 2] = Math.round(255 - (255 - b) * 0.28);
    }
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
    labCtx.arc(px, py, 4.8, 0, Math.PI * 2);
    labCtx.fillStyle = `rgb(${col[0]}, ${col[1]}, ${col[2]})`;
    labCtx.fill();
    labCtx.lineWidth = 1.5;
    labCtx.strokeStyle = isDark ? "#eceef2" : "#ffffff";
    labCtx.stroke();
  }

  drawLabChart();
  drawWeightGraph(snap.layer_weights);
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
      (h) => `<div class="health-item ${escapeHtml(h.status)}" title="${escapeHtml(h.advice)}">
        <span>${escapeHtml(h.name.replace("net.layers.", "L"))}</span>
        <strong>${escapeHtml(h.status.toUpperCase())} (${h.norm.toFixed(3)})</strong>
      </div>`
    )
    .join("");
}

function drawLabChart() {
  const c = document.getElementById("lab-chart");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const gridCol = cssVar("--border", "#dfe4ec");
  const mutedCol = cssVar("--muted", "#5b6576");
  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  [0.2, 0.5, 0.8].forEach((f) => {
    const gy = 14 + f * (c.height - 28);
    ctx.beginPath();
    ctx.moveTo(10, gy);
    ctx.lineTo(c.width - 10, gy);
    ctx.stroke();
  });
  ctx.setLineDash([]);

  if (labHistory.length < 2) {
    ctx.fillStyle = mutedCol;
    ctx.font = "12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Click 'Step +3' or 'Run training' to plot curves", c.width / 2, c.height / 2 + 4);
    ctx.textAlign = "left";
    return;
  }
  const losses = labHistory.map((h) => h.train_loss);
  const accs = labHistory.map((h) => h.val_acc);
  const maxL = Math.max(1.0, ...losses);
  const colLoss = cssVar("--accent-2", "#bd5d38");
  const colAcc = cssVar("--accent", "#1b6b63");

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
  drawLine(losses, 0, maxL, colLoss);
  drawLine(accs, 0, 1.05, colAcc);
  ctx.font = "600 11px ui-monospace, monospace";
  ctx.fillStyle = colLoss;
  ctx.fillText(`Loss ${losses[losses.length - 1].toFixed(2)}`, 14, 15);
  ctx.fillStyle = colAcc;
  ctx.fillText(`Acc ${(accs[accs.length - 1] * 100).toFixed(0)}%`, 105, 15);
}

function drawWeightGraph(layers) {
  const c = document.getElementById("lab-xray");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!layers || layers.length === 0) return;

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const nodeColor = cssVar("--text", "#111827");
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
        const alpha = 0.16 + 0.72 * mag;
        if (isDark) {
          ctx.strokeStyle = w >= 0 ? `rgba(62,168,156,${alpha})` : `rgba(224,123,85,${alpha})`;
        } else {
          ctx.strokeStyle = w >= 0 ? `rgba(27,107,99,${alpha})` : `rgba(189,93,56,${alpha})`;
        }
        ctx.lineWidth = 0.7 + 2.0 * mag;
        ctx.stroke();
      }
    }
  });

  nodePos.forEach((col, li) => {
    col.forEach(([nx, ny]) => {
      ctx.beginPath();
      ctx.arc(nx, ny, 4, 0, Math.PI * 2);
      ctx.fillStyle = nodeColor;
      ctx.fill();
    });
    const label = li === 0 ? "In" : li === nodePos.length - 1 ? "Out" : `H${li}`;
    ctx.fillStyle = cssVar("--muted", "#5b6576");
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(label, col[0][0], c.height - 4);
  });
  ctx.textAlign = "left";
}

async function resetLab() {
  labRunning = false;
  const toggleBtn = document.getElementById("lab-toggle");
  toggleBtn.textContent = "Run training";
  toggleBtn.classList.remove("running");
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

document.getElementById("lab-toggle").addEventListener("click", (e) => {
  labRunning = !labRunning;
  e.currentTarget.textContent = labRunning ? "Pause" : "Run training";
  e.currentTarget.classList.toggle("running", labRunning);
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

// ================= TAB 2: DIGIT RECOGNITION =================
const ocrCanvas = document.getElementById("ocr-canvas");
const ocrCtx = ocrCanvas.getContext("2d");
let ocrMode = "mnist28";
let ocrGrid28 = new Array(784).fill(0);
let ocrGrid8 = new Array(64).fill(0);
let ocrUndoStack = [];
let ocrDrawing = false;
let ocrEraser = false;
let ocrPrevPt = null;
let ocrWeights = null;
let ocrInitialized = false;
let ocrLiveTimer = null;
let ocrPredictSeq = 0;

function cancelOcrLiveTimer() {
  if (ocrLiveTimer) {
    clearTimeout(ocrLiveTimer);
    ocrLiveTimer = null;
  }
}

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
  const gridStroke = cssVar("--border", "#272b33");
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) {
      const v = Math.round(grid[r * dim + c] * 255);
      ocrCtx.fillStyle = `rgb(${v},${v},${v})`;
      ocrCtx.fillRect(c * cell, r * cell, cell, cell);
      if (dim === 8) {
        ocrCtx.strokeStyle = gridStroke;
        ocrCtx.strokeRect(c * cell, r * cell, cell, cell);
      } else {
        ocrCtx.strokeStyle = "rgba(255,255,255,0.045)";
        ocrCtx.strokeRect(c * cell, r * cell, cell, cell);
      }
    }
  }
  if (dim === 28) {
    ocrCtx.save();
    ocrCtx.strokeStyle = "rgba(62, 168, 156, 0.30)";
    ocrCtx.setLineDash([4, 4]);
    ocrCtx.strokeRect(4 * cell, 4 * cell, 20 * cell, 20 * cell);
    ocrCtx.restore();
  }
}

function renderOcrBars(probs, activePred = null) {
  const topVal = probs.length ? Math.max(...probs) : 0;
  document.getElementById("ocr-bars").innerHTML = probs
    .map(
      (p, d) => `<div class="bar-row${activePred === d && topVal > 0 ? " winner" : ""}">
        <span>Digit ${d}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
        <span>${(p * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

function renderOcrTop3(top3) {
  const box = document.getElementById("ocr-top3");
  if (!top3 || !top3.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = top3
    .map((item, idx) => `<span class="top3-chip">#${idx + 1}: Digit ${item.digit} (${(item.prob * 100).toFixed(1)}%)</span>`)
    .join("");
}

function renderMnistFeatureMaps(fmaps, filterIndices) {
  const sec = document.getElementById("ocr-conv-section");
  const grid = document.getElementById("ocr-fmaps");
  if (!fmaps || !fmaps.length) {
    sec.style.display = "none";
    return;
  }
  sec.style.display = "block";
  grid.innerHTML = "";
  fmaps.forEach((fm, idx) => {
    const card = document.createElement("div");
    card.className = "fmap-card";
    card.style.setProperty("--d", `${idx * 24}ms`);
    const fc = document.createElement("canvas");
    fc.width = 56;
    fc.height = 56;
    const fctx = fc.getContext("2d");
    const mOff = document.createElement("canvas");
    mOff.width = 28;
    mOff.height = 28;
    const moctx = mOff.getContext("2d");
    const mImg = moctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = fm[i];
      mImg.data[i * 4] = Math.round(16 + 216 * Math.pow(v, 1.35));
      mImg.data[i * 4 + 1] = Math.round(24 + 190 * Math.pow(v, 0.8));
      mImg.data[i * 4 + 2] = Math.round(24 + 148 * v * (1 - 0.35 * v));
      mImg.data[i * 4 + 3] = 255;
    }
    moctx.putImageData(mImg, 0, 0);
    fctx.imageSmoothingEnabled = false;
    fctx.drawImage(mOff, 0, 0, 56, 56);
    const label = document.createElement("span");
    const fIdx = filterIndices && filterIndices[idx] !== undefined ? filterIndices[idx] : idx;
    label.textContent = `Conv1 #${fIdx}`;
    card.appendChild(fc);
    card.appendChild(label);
    grid.appendChild(card);
  });
}

function applyMnistResponse(res) {
  document.getElementById("ocr-py-pred").textContent = res.pred;
  document.getElementById("ocr-hero-pred").classList.add("is-active");
  document.getElementById("ocr-right-label").textContent = "Compute Device";
  document.getElementById("ocr-js-pred").textContent = String(res.device || "cpu").toUpperCase();
  const lat = res.latency_ms !== undefined ? ` · ${res.latency_ms} ms` : "";
  document.getElementById("ocr-delta").textContent = `Conf ${(Math.max(...res.probs) * 100).toFixed(1)}%${lat}`;
  renderOcrTop3(res.top3 || []);
  renderOcrBars(res.probs, res.pred);
  renderMnistFeatureMaps(res.feature_maps || [], res.filter_indices || []);
}

async function runOcrPredict() {
  const seq = ++ocrPredictSeq;
  const activeGrid = ocrMode === "mnist28" ? ocrGrid28 : ocrGrid8;
  if (!activeGrid.some((v) => v > 0.02)) {
    document.getElementById("ocr-py-pred").textContent = "-";
    document.getElementById("ocr-hero-pred").classList.remove("is-active");
    document.getElementById("ocr-right-label").textContent =
      ocrMode === "mnist28" ? "Compute Device" : "Browser JS";
    document.getElementById("ocr-js-pred").textContent = "-";
    document.getElementById("ocr-delta").textContent =
      ocrMode === "mnist28" ? "Draw a digit" : "8x8 mode";
    renderOcrTop3([]);
    renderOcrBars(new Array(10).fill(0));
    document.getElementById("ocr-conv-section").style.display = "none";
    return;
  }
  if (ocrMode === "mnist28") {
    const res = await apiPost("/api/mnist/predict", { pixels: ocrGrid28 });
    if (seq !== ocrPredictSeq) return;
    applyMnistResponse(res);
    return;
  }
  if (!ocrWeights) {
    const wRes = await fetch("/api/ocr/weights");
    ocrWeights = await wRes.json();
    if (seq !== ocrPredictSeq) return;
  }
  const pyRes = await apiPost("/api/ocr/predict", { pixels: ocrGrid8 });
  if (seq !== ocrPredictSeq) return;
  const jsProbs = jsForwardOcr(ocrGrid8);
  const jsPred = jsProbs.indexOf(Math.max(...jsProbs));
  const maxDiff = Math.max(...pyRes.probs.map((p, i) => Math.abs(p - jsProbs[i])));
  document.getElementById("ocr-py-pred").textContent = pyRes.pred;
  document.getElementById("ocr-hero-pred").classList.add("is-active");
  document.getElementById("ocr-right-label").textContent = "Browser JS";
  document.getElementById("ocr-js-pred").textContent = jsPred;
  document.getElementById("ocr-delta").textContent = `max delta ${maxDiff.toExponential(2)}`;
  renderOcrTop3([]);
  renderOcrBars(pyRes.probs, pyRes.pred);
  document.getElementById("ocr-conv-section").style.display = "none";
}

async function loadOcrSample() {
  cancelOcrLiveTimer();
  const st = document.getElementById("ocr-mnist-status");
  try {
    if (ocrMode === "mnist28") {
      st.textContent = "Fetching test digit...";
      const s = await (await fetch("/api/mnist/sample")).json();
      cancelOcrLiveTimer();
      ++ocrPredictSeq;
      ocrUndoStack.push(ocrGrid28.slice());
      ocrGrid28 = s.pixels.slice();
      renderOcrGrid();
      await runOcrPredict();
      st.textContent = `Loaded MNIST test sample (label: ${s.label})`;
      return;
    }
    const wRes = await fetch("/api/ocr/weights");
    ocrWeights = await wRes.json();
    ocrUndoStack.push(ocrGrid8.slice());
    ocrGrid8 = ocrWeights.sample_x.slice();
    renderOcrGrid();
    await runOcrPredict();
    st.textContent = "Loaded 8x8 test digit for Python/JS parity check.";
  } catch (err) {
    st.textContent = `Error: ${err.message}`;
  }
}

async function initOcr() {
  ocrInitialized = true;
  await loadOcrSample();
}

function getOcrGridPos(clientX, clientY) {
  const dim = ocrMode === "mnist28" ? 28 : 8;
  const rect = ocrCanvas.getBoundingClientRect();
  return [
    Math.max(0, Math.min(dim, ((clientX - rect.left) / rect.width) * dim)),
    Math.max(0, Math.min(dim, ((clientY - rect.top) / rect.height) * dim)),
  ];
}

function stampOcrBrush(cx, cy) {
  const dim = ocrMode === "mnist28" ? 28 : 8;
  const grid = ocrMode === "mnist28" ? ocrGrid28 : ocrGrid8;
  const baseRadius = Number(document.getElementById("ocr-brush").value) || 1.8;
  const radius = ocrMode === "mnist28" ? baseRadius : Math.max(0.9, baseRadius * 0.6);
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) {
      const d = Math.hypot(c + 0.5 - cx, r + 0.5 - cy);
      if (d < radius) {
        if (ocrEraser) {
          grid[r * dim + c] = 0;
        } else {
          const core = radius * 0.45;
          const val = d <= core ? 1.0 : Math.max(0, 1.0 - (d - core) / Math.max(1e-4, radius - core));
          grid[r * dim + c] = Math.min(1.0, Math.max(grid[r * dim + c], val));
        }
      }
    }
  }
}

function paintOcrLine(p0, p1) {
  const dist = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
  const steps = Math.max(1, Math.ceil(dist * 3));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    stampOcrBrush(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t);
  }
  renderOcrGrid();
  if (document.getElementById("ocr-autopred").checked && !ocrLiveTimer) {
    ocrLiveTimer = setTimeout(() => {
      ocrLiveTimer = null;
      runOcrPredict();
    }, 90);
  }
}

ocrCanvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  cancelOcrLiveTimer();
  ocrDrawing = true;
  if (ocrCanvas.setPointerCapture) {
    try { ocrCanvas.setPointerCapture(e.pointerId); } catch (_) {}
  }
  if (ocrMode === "mnist28") {
    document.getElementById("ocr-mnist-status").textContent = "Drawing on 28x28 canvas (auto-centered for inference).";
  }
  ocrUndoStack.push((ocrMode === "mnist28" ? ocrGrid28 : ocrGrid8).slice());
  if (ocrUndoStack.length > 20) ocrUndoStack.shift();
  const pt = getOcrGridPos(e.clientX, e.clientY);
  ocrPrevPt = pt;
  paintOcrLine(pt, pt);
});
ocrCanvas.addEventListener("pointermove", (e) => {
  if (!ocrDrawing) return;
  const pt = getOcrGridPos(e.clientX, e.clientY);
  paintOcrLine(ocrPrevPt || pt, pt);
  ocrPrevPt = pt;
});
function finishOcrStroke() {
  if (!ocrDrawing) return;
  ocrDrawing = false;
  ocrPrevPt = null;
  cancelOcrLiveTimer();
  if (document.getElementById("ocr-autopred").checked) runOcrPredict();
}
window.addEventListener("pointerup", finishOcrStroke);
window.addEventListener("pointercancel", finishOcrStroke);

document.getElementById("ocr-brush").addEventListener("input", (e) => {
  document.getElementById("ocr-brush-val").textContent = e.target.value;
});
document.getElementById("ocr-eraser").addEventListener("click", (e) => {
  ocrEraser = !ocrEraser;
  e.currentTarget.textContent = ocrEraser ? "Mode: Erase" : "Mode: Draw";
});
document.getElementById("ocr-undo").addEventListener("click", () => {
  if (!ocrUndoStack.length) return;
  cancelOcrLiveTimer();
  const prev = ocrUndoStack.pop();
  if (ocrMode === "mnist28" && prev.length === 784) ocrGrid28 = prev;
  else if (ocrMode === "scratch8" && prev.length === 64) ocrGrid8 = prev;
  renderOcrGrid();
  runOcrPredict();
});

document.getElementById("ocr-mode").addEventListener("change", (e) => {
  ocrMode = e.target.value;
  document.getElementById("ocr-subtitle").textContent =
    ocrMode === "mnist28"
      ? "28x28 PyTorch CNN trained on 60,000 MNIST digits"
      : "Shared 8x8 MLP weights evaluated in Python and browser JS";
  document.getElementById("ocr-eval-section").style.display = ocrMode === "mnist28" ? "block" : "none";
  loadOcrSample();
});
document.getElementById("ocr-train-mnist").addEventListener("click", (e) => {
  const st = document.getElementById("ocr-mnist-status");
  withBusy(e.currentTarget, "Training...", async () => {
    st.textContent = "Training 28x28 CNN on 60,000 MNIST samples (5 epochs)...";
    const res = await apiPost("/api/mnist/train", { epochs: 5 });
    st.textContent = `Trained on ${res.device} in ${res.train_sec}s | test_acc ${(res.test_acc * 100).toFixed(2)}%`;
    await loadOcrSample();
  }, st);
});
document.getElementById("ocr-predict").addEventListener("click", runOcrPredict);
document.getElementById("ocr-sample").addEventListener("click", loadOcrSample);
document.getElementById("ocr-clear").addEventListener("click", () => {
  cancelOcrLiveTimer();
  ocrUndoStack.push((ocrMode === "mnist28" ? ocrGrid28 : ocrGrid8).slice());
  if (ocrMode === "mnist28") ocrGrid28.fill(0);
  else ocrGrid8.fill(0);
  document.getElementById("ocr-mnist-status").textContent =
    ocrMode === "mnist28"
      ? "Canvas cleared. Draw a digit, upload a photo, or load a sample from MNIST."
      : "Canvas cleared. Draw an 8x8 digit to compare Python vs. Browser JS.";
  renderOcrGrid();
  runOcrPredict();
});

function handleOcrImageFile(file) {
  if (!file) return;
  document.getElementById("ocr-file-name").textContent = file.name || "Uploaded image";
  const st = document.getElementById("ocr-mnist-status");
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      st.textContent = "Preprocessing digit photo and running CNN...";
      const res = await apiPost("/api/mnist/predict_image", { b64: reader.result });
      if (ocrMode !== "mnist28") {
        ocrMode = "mnist28";
        document.getElementById("ocr-mode").value = "mnist28";
      }
      cancelOcrLiveTimer();
      ++ocrPredictSeq;
      ocrUndoStack.push(ocrGrid28.slice());
      ocrGrid28 = res.pixels.slice();
      renderOcrGrid();
      applyMnistResponse(res);
      st.textContent = `Uploaded digit -> Pred: ${res.pred} (${(Math.max(...res.probs) * 100).toFixed(1)}%${res.inverted ? ", auto-inverted" : ""})`;
    } catch (err) {
      st.textContent = `Upload error: ${err.message}`;
    }
  };
  reader.readAsDataURL(file);
}

document.getElementById("ocr-upload").addEventListener("change", (e) => {
  handleOcrImageFile(e.target.files[0]);
});
const ocrDropZone = document.getElementById("ocr-upload-zone");
ocrDropZone.addEventListener("dragover", (e) => { e.preventDefault(); ocrDropZone.classList.add("dragover"); });
ocrDropZone.addEventListener("dragleave", () => ocrDropZone.classList.remove("dragover"));
ocrDropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  ocrDropZone.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files[0]) handleOcrImageFile(e.dataTransfer.files[0]);
});

document.getElementById("ocr-eval-btn").addEventListener("click", (e) => {
  const box = document.getElementById("ocr-eval-summary");
  const grid = document.getElementById("ocr-eval-grid");
  withBusy(e.currentTarget, "Evaluating...", async () => {
    box.textContent = "Running inference across 10,000 unseen MNIST test digits...";
    const res = await (await fetch("/api/mnist/eval")).json();
    box.innerHTML =
      `Tested <strong>${res.total_tested.toLocaleString()}</strong> real digits on <code>${escapeHtml(res.device)}</code> in <strong>${res.eval_ms} ms</strong> &middot; ` +
      `Test Accuracy: <strong>${(res.test_acc * 100).toFixed(2)}%</strong>`;
    grid.innerHTML = "";
    (res.samples || []).forEach((s, idx) => {
      const card = document.createElement("div");
      card.className = s.correct ? "eval-card" : "eval-card miss";
      card.style.setProperty("--d", `${idx * 18}ms`);
      const cv = document.createElement("canvas");
      cv.width = 28;
      cv.height = 28;
      const ctx = cv.getContext("2d");
      const img = ctx.createImageData(28, 28);
      for (let i = 0; i < 784; i++) {
        const v = Math.round((s.pixels[i] || 0) * 255);
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v;
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      const lbl = document.createElement("span");
      lbl.textContent = s.correct ? `P:${s.pred} (${(s.conf * 100).toFixed(0)}%)` : `P:${s.pred} / T:${s.true_label}`;
      card.append(cv, lbl);
      card.onclick = () => {
        ocrMode = "mnist28";
        document.getElementById("ocr-mode").value = "mnist28";
        cancelOcrLiveTimer();
      ++ocrPredictSeq;
      ocrUndoStack.push(ocrGrid28.slice());
        ocrGrid28 = s.pixels.slice();
        renderOcrGrid();
        runOcrPredict();
        document.getElementById("ocr-mnist-status").textContent = `Loaded evaluated test digit (true label: ${s.true_label})`;
      };
      grid.appendChild(card);
    });
  }, box);
});

// ================= TAB 3: LSTM & BENCHMARKS =================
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
  gain.gain.exponentialRampToValueAtTime(0.2, audioCtx.currentTime + 0.02);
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
    document.getElementById("lstm-seed-text").textContent = seedNotes.map((i) => NOTE_NAMES[i]).join(" -> ");
    k.classList.add("active");
    setTimeout(() => k.classList.remove("active"), 180);
  });
  piano.appendChild(k);
});

document.getElementById("lstm-reset-seed").addEventListener("click", () => {
  seedNotes = [0, 2, 4, 7];
  document.getElementById("lstm-seed-text").textContent = seedNotes.map((i) => NOTE_NAMES[i]).join(" -> ");
});

function playGeneratedSequence(data) {
  const roll = document.getElementById("lstm-roll");
  roll.classList.remove("empty");
  roll.innerHTML = "";
  const pills = data.notes.map((n, idx) => {
    const el = document.createElement("span");
    el.className = "note-pill";
    el.style.setProperty("--d", `${idx * 22}ms`);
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

document.getElementById("lstm-gen").addEventListener("click", (e) => {
  withBusy(e.currentTarget, "Generating...", async () => {
    lastGen = await apiPost("/api/lstm/generate", { seed: seedNotes, length: 16 });
    playGeneratedSequence(lastGen);
  });
});
document.getElementById("lstm-replay").addEventListener("click", () => {
  if (lastGen) playGeneratedSequence(lastGen);
});

document.getElementById("bench-run").addEventListener("click", (e) => {
  const box = document.getElementById("bench-results");
  withBusy(e.currentTarget, "Running...", async () => {
    box.textContent = "Measuring step throughput and FP32 GEMM performance...";
    const b = await apiPost("/api/benchmark", {});
    const gb = b.gpu_bench;
    const gpuLine = gb && gb.cuda_available
      ? `<div><strong>${escapeHtml(gb.gpu_name)} CUDA</strong> (1024x1024 FP32): ${gb.gpu_sec}s (<strong>${gb.gpu_gflops} GFLOP/s</strong>, ${gb.gpu_speedup}x vs CPU)</div>`
      : `<div><strong>PyTorch CPU</strong> (1024x1024 FP32): ${gb ? gb.cpu_sec : "-"}s (${gb ? gb.cpu_gflops : "-"} GFLOP/s)</div>`;
    const maxSps = Math.max(b.scalar_sps || 1, b.tensor_sps || 1);
    const scalarPct = Math.max(2, Math.round(((b.scalar_sps || 0) / maxSps) * 100));
    const tensorPct = Math.max(2, Math.round(((b.tensor_sps || 0) / maxSps) * 100));
    box.innerHTML = `
      <div><strong>Active pure-Python backend:</strong> <code>${escapeHtml(b.backend.backend)}</code></div>
      <div><strong>ScalarMLP</strong>: ${b.scalar_sec}s (${b.scalar_sps} steps/s)</div>
      <div><strong>Tensor MLP</strong>: ${b.tensor_sec}s (${b.tensor_sps} steps/s) — <strong>${b.speedup}x vs Scalar</strong></div>
      ${gpuLine}
      <div class="bench-bars">
        <div class="bench-bar-row"><span>ScalarMLP</span><div class="bench-bar-track"><div class="bench-bar-fill" style="width:${scalarPct}%"></div></div><span>${b.scalar_sps}/s</span></div>
        <div class="bench-bar-row"><span>Tensor MLP</span><div class="bench-bar-track"><div class="bench-bar-fill fast" style="width:${tensorPct}%"></div></div><span>${b.tensor_sps}/s</span></div>
      </div>
    `;
  }, box);
});

// ================= TAB 4: MINIGPT =================
function drawAttentionHeatmap(canvasId, mat, tokens) {
  const c = document.getElementById(canvasId);
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!mat || !mat.length) {
    ctx.strokeStyle = cssVar("--border", "#dfe4ec");
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(18, 18, c.width - 36, c.height - 36);
    ctx.setLineDash([]);
    ctx.fillStyle = cssVar("--muted", "#5b6576");
    ctx.font = "12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Train or generate to inspect weights", c.width / 2, c.height / 2 + 4);
    ctx.textAlign = "left";
    return;
  }

  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const labelCol = cssVar("--muted", "#5b6576");
  const maskedCol = cssVar("--surface-sub", "#f6f8fb");
  const n = Math.min(mat.length, 14);
  const pad = 24;
  const size = c.width - pad - 8;
  const cell = size / n;

  for (let i = 0; i < n; i++) {
    const tok = tokens[i] === " " ? "_" : tokens[i];
    ctx.fillStyle = labelCol;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(tok, 6, pad + i * cell + cell * 0.65);
    ctx.fillText(tok, pad + i * cell + cell * 0.35, 16);

    for (let j = 0; j < n; j++) {
      const v = mat[i][j] || 0;
      if (j > i) {
        ctx.fillStyle = maskedCol;
      } else {
        const a = Math.min(1, 0.08 + v * 0.92);
        ctx.fillStyle = isDark ? `rgba(62, 168, 156, ${a})` : `rgba(27, 107, 99, ${a})`;
      }
      ctx.fillRect(pad + j * cell, pad + i * cell, cell - 1, cell - 1);
    }
  }
}

document.querySelectorAll(".preset-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("gpt-corpus").value = chip.dataset.corpus || "";
    document.getElementById("gpt-prompt").value = chip.dataset.prompt || "";
  });
});

document.getElementById("gpt-train").addEventListener("click", (e) => {
  const text = document.getElementById("gpt-corpus").value;
  const stats = document.getElementById("gpt-stats");
  withBusy(e.currentTarget, "Training...", async () => {
    stats.textContent = "Fitting MiniGPT...";
    const res = await apiPost("/api/transformer/train", { text, steps: 45 });
    stats.innerHTML = `Vocab: <strong>${res.vocab_size}</strong> &middot; Params: <strong>${res.params}</strong> &middot; Loss: <strong>${res.final_loss}</strong> &middot; Next-token acc: <strong>${(res.acc * 100).toFixed(1)}%</strong>`;
    if (res.attn_maps.length >= 2) {
      lastGptAttn = { maps: res.attn_maps, tokens: res.tokens };
      drawAttentionHeatmap("gpt-attn-0", res.attn_maps[0], res.tokens);
      drawAttentionHeatmap("gpt-attn-1", res.attn_maps[1], res.tokens);
    }
  }, stats);
});

document.getElementById("gpt-gen").addEventListener("click", (e) => {
  const prompt = document.getElementById("gpt-prompt").value;
  const out = document.getElementById("gpt-out");
  withBusy(e.currentTarget, "Generating...", async () => {
    const res = await apiPost("/api/transformer/generate", { prompt, max_new: 24 });
    out.textContent = res.generated;
    if (res.attn_maps.length >= 2) {
      lastGptAttn = { maps: res.attn_maps, tokens: res.tokens };
      drawAttentionHeatmap("gpt-attn-0", res.attn_maps[0], res.tokens);
      drawAttentionHeatmap("gpt-attn-1", res.attn_maps[1], res.tokens);
    }
  }, out);
});

// ================= TAB 5: FACE RECOGNITION =================
let faceLoaded = false;
let faceUploadA = null;
let faceUploadB = null;

function drawEmbComparison(ea, eb) {
  const c = document.getElementById("face-emb-chart");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  const mid = c.height / 2;
  ctx.strokeStyle = cssVar("--border", "#dfe4ec");
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(c.width, mid);
  ctx.stroke();

  if (!ea || !ea.length || !eb || !eb.length) {
    ctx.fillStyle = cssVar("--muted", "#5b6576");
    ctx.font = "12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Verify a face pair to compare embeddings", c.width / 2, mid - 8);
    ctx.textAlign = "left";
    return;
  }

  const colA = cssVar("--accent", "#1b6b63");
  const colB = cssVar("--accent-2", "#bd5d38");
  const bw = c.width / ea.length;
  for (let i = 0; i < ea.length; i++) {
    const x = i * bw + 2;
    const w = Math.max(2, (bw - 6) / 2);
    const ha = ea[i] * (mid - 6) * 2.2;
    const hb = eb[i] * (mid - 6) * 2.2;
    ctx.fillStyle = colA;
    ctx.fillRect(x, ha >= 0 ? mid - ha : mid, w, Math.min(mid - 2, Math.abs(ha)));
    ctx.fillStyle = colB;
    ctx.fillRect(x + w + 1, hb >= 0 ? mid - hb : mid, w, Math.min(mid - 2, Math.abs(hb)));
  }
}

function renderEnrolledGallery(items) {
  const row = document.getElementById("face-gallery");
  if (!items || !items.length) {
    row.innerHTML = '<span class="muted">No enrolled identities yet.</span>';
    return;
  }
  row.innerHTML = "";
  items.forEach((item) => {
    const safePrev = safeImgSrc(item.preview);
    const chip = document.createElement("div");
    chip.className = "gal-chip";
    const img = document.createElement("img");
    if (safePrev) img.src = safePrev;
    img.alt = item.name;
    const lbl = document.createElement("strong");
    lbl.textContent = item.name;
    const btnA = document.createElement("button");
    btnA.type = "button";
    btnA.textContent = "A";
    btnA.title = "Assign to Face A";
    btnA.onclick = () => { if (!safePrev) return; faceUploadA = safePrev; document.getElementById("face-img-a").src = safePrev; if (faceUploadB) verifyFaces(); };
    const btnB = document.createElement("button");
    btnB.type = "button";
    btnB.textContent = "B";
    btnB.title = "Assign to Face B";
    btnB.onclick = () => { if (!safePrev) return; faceUploadB = safePrev; document.getElementById("face-img-b").src = safePrev; if (faceUploadA) verifyFaces(); };
    const del = document.createElement("button");
    del.type = "button";
    del.textContent = "Remove";
    del.onclick = async () => {
      const res = await apiPost("/api/face/gallery/remove", { name: item.name });
      renderEnrolledGallery(res.enrolled);
    };
    chip.append(img, lbl, btnA, btnB, del);
    row.appendChild(chip);
  });
}

async function initFaceTab() {
  faceLoaded = true;
  try {
    const res = await (await fetch("/api/face/gallery")).json();
    renderEnrolledGallery(res.enrolled);
  } catch {
    renderEnrolledGallery([]);
  }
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
  const matchesEl = document.getElementById("face-matches");
  if (engine === "vggface2" && (!faceUploadA || !faceUploadB)) {
    matchesEl.textContent = "Upload or capture both Face A and Face B to verify with VGGFace2.";
    return;
  }
  const specA = faceUploadA ? { b64: faceUploadA } : { id: Number(document.getElementById("face-id-a").value), variant: 0 };
  const specB = faceUploadB ? { b64: faceUploadB } : { id: Number(document.getElementById("face-id-b").value), variant: 2 };
  try {
    const res = await apiPost("/api/face/verify", { engine, a: specA, b: specB });
    const prevA = safeImgSrc(res.preview_a);
    const prevB = safeImgSrc(res.preview_b);
    if (prevA) document.getElementById("face-img-a").src = prevA;
    if (prevB) document.getElementById("face-img-b").src = prevB;
    document.getElementById("face-src-a").textContent = res.src_a;
    document.getElementById("face-src-b").textContent = res.src_b;
    document.getElementById("face-sim").textContent = res.similarity.toFixed(3);
    document.getElementById("face-dist").textContent = res.distance.toFixed(3);

    const verdict = document.getElementById("face-verdict");
    verdict.textContent = res.same_person ? "MATCH" : "NO MATCH";
    verdict.style.borderColor = res.same_person ? cssVar("--ok", "#15803d") : cssVar("--danger", "#dc2626");
    verdict.style.color = res.same_person ? cssVar("--ok", "#15803d") : cssVar("--danger", "#dc2626");
    const simFill = document.getElementById("face-sim-fill");
    const pct = Math.max(0, Math.min(100, res.similarity * 100));
    simFill.style.width = `${pct.toFixed(1)}%`;
    simFill.style.background = res.same_person ? cssVar("--ok", "#15803d") : cssVar("--danger", "#dc2626");
    matchesEl.innerHTML =
      `Nearest A: <strong>${escapeHtml(res.match_a.name)}</strong> (${res.match_a.sim}) &middot; ` +
      `Nearest B: <strong>${escapeHtml(res.match_b.name)}</strong> (${res.match_b.sim})`;
    lastFaceEmb = { ea: res.emb_a, eb: res.emb_b };
    drawEmbComparison(res.emb_a, res.emb_b);
  } catch (err) {
    matchesEl.textContent = err.message;
  }
}

function wireFaceUpload(inputId, imgId, nameId, setter) {
  const input = document.getElementById(inputId);
  const slot = input.closest(".face-slot");
  const loadFaceFile = (file) => {
    if (!file) return;
    document.getElementById(nameId).textContent = file.name || "Uploaded photo";
    const reader = new FileReader();
    reader.onload = () => {
      setter(reader.result);
      document.getElementById(imgId).src = reader.result;
      if (faceUploadA && faceUploadB) verifyFaces();
    };
    reader.readAsDataURL(file);
  };
  input.addEventListener("change", (e) => loadFaceFile(e.target.files[0]));
  if (slot) {
    slot.addEventListener("dragover", (e) => { e.preventDefault(); slot.classList.add("dragover"); });
    slot.addEventListener("dragleave", () => slot.classList.remove("dragover"));
    slot.addEventListener("drop", (e) => {
      e.preventDefault();
      slot.classList.remove("dragover");
      if (e.dataTransfer && e.dataTransfer.files[0]) loadFaceFile(e.dataTransfer.files[0]);
    });
  }
}

wireFaceUpload("face-upload-a", "face-img-a", "face-file-name-a", (v) => { faceUploadA = v; });
wireFaceUpload("face-upload-b", "face-img-b", "face-file-name-b", (v) => { faceUploadB = v; });

// --- Live Browser Camera ---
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
  const camWrap = document.getElementById("cam-wrap");
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
    camLiveDetect = false;
    camWrap.classList.remove("streaming");
    document.getElementById("cam-enable").textContent = "Enable camera";
    const liveBtn = document.getElementById("cam-live");
    liveBtn.textContent = "Live detect: OFF";
    liveBtn.classList.remove("live");
    camCtx.clearRect(0, 0, camOverlay.width, camOverlay.height);
    st.textContent = "Camera stopped.";
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    st.textContent = "Camera capture requires localhost or HTTPS.";
    return;
  }
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    camVideo.srcObject = camStream;
    camWrap.classList.add("streaming");
    document.getElementById("cam-enable").textContent = "Stop camera";
    st.textContent = "Camera active. Enroll an identity or start live detection.";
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
        const col = f.known ? "#22c55e" : "#4f8ff7";
        camCtx.strokeStyle = col;
        camCtx.lineWidth = 2;
        camCtx.strokeRect(rx, ry, rw, rh);
        if (f.landmarks && f.landmarks.length) {
          camCtx.fillStyle = "#facc15";
          f.landmarks.forEach(([lx, ly]) => {
            camCtx.beginPath();
            camCtx.arc(lx * sx, ly * sy, 2, 0, Math.PI * 2);
            camCtx.fill();
          });
        }
        const tag = `${f.match} (${(f.sim * 100).toFixed(0)}%)`;
        camCtx.fillStyle = "rgba(17, 18, 20, 0.85)";
        camCtx.fillRect(rx, Math.max(0, ry - 19), Math.max(120, tag.length * 7.2), 18);
        camCtx.fillStyle = "#ffffff";
        camCtx.font = "600 11px ui-monospace, monospace";
        camCtx.fillText(tag, rx + 4, Math.max(13, ry - 6));
      });
    }
    document.getElementById("cam-status").textContent =
      `Faces: ${res.faces.length} | ${res.latency_ms} ms (${engine})`;
  } catch (err) {
    document.getElementById("cam-status").textContent = `Detection error: ${err.message}`;
  } finally {
    camInFlight = false;
  }
  if (camLiveDetect) setTimeout(camDetectLoop, 55);
}

document.getElementById("cam-live").addEventListener("click", (e) => {
  if (!camStream) {
    document.getElementById("cam-status").textContent = "Enable camera first.";
    return;
  }
  camLiveDetect = !camLiveDetect;
  e.currentTarget.textContent = camLiveDetect ? "Live detect: ON" : "Live detect: OFF";
  e.currentTarget.classList.toggle("live", camLiveDetect);
  if (!camLiveDetect) camCtx.clearRect(0, 0, camOverlay.width, camOverlay.height);
  else camDetectLoop();
});

document.getElementById("cam-enroll").addEventListener("click", (e) => {
  const st = document.getElementById("cam-status");
  const b64 = grabCameraDataUrl();
  if (!b64) {
    st.textContent = "Enable camera before enrolling.";
    return;
  }
  const name = document.getElementById("cam-enroll-name").value.trim() || "Identity";
  withBusy(e.currentTarget, "Enrolling...", async () => {
    const res = await apiPost("/api/face/enroll", { name, b64 });
    renderEnrolledGallery(res.gallery);
    st.textContent = `Enrolled '${res.enrolled}' (${res.detected_face_box ? "MTCNN 160x160 crop" : "center crop"}).`;
  }, st);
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
  lastFaceEmb = null;
  document.getElementById("face-upload-a").value = "";
  document.getElementById("face-upload-b").value = "";
  document.getElementById("face-file-name-a").textContent = "No file selected";
  document.getElementById("face-file-name-b").textContent = "No file selected";
  document.getElementById("face-img-a").removeAttribute("src");
  document.getElementById("face-img-b").removeAttribute("src");
  document.getElementById("face-sim").textContent = "-";
  document.getElementById("face-dist").textContent = "-";
  document.getElementById("face-sim-fill").style.width = "0%";
  const verdict = document.getElementById("face-verdict");
  verdict.textContent = "READY";
  verdict.style.borderColor = "";
  verdict.style.color = "";
  drawEmbComparison([], []);
  verifyFaces();
});

document.getElementById("face-train-both").addEventListener("click", (e) => {
  const box = document.getElementById("face-bench");
  withBusy(e.currentTarget, "Benchmarking...", async () => {
    box.textContent = "Training nn_scratch, TensorFlow 2, and PyTorch encoders...";
    const res = await apiPost("/api/face/train", {});
    box.innerHTML =
      `<div><strong>nn_scratch</strong> (${res.scratch.params} params, ${res.scratch.sec}s): ` +
      `same=${res.scratch.mean_same_sim} diff=${res.scratch.mean_diff_sim}</div>` +
      `<div><strong>TensorFlow ${escapeHtml(res.tensorflow.version)}</strong> (${res.tensorflow.params} params, ${res.tensorflow.sec}s): ` +
      `same=${res.tensorflow.mean_same_sim} diff=${res.tensorflow.mean_diff_sim}</div>` +
      `<div><strong>PyTorch (${escapeHtml(res.cuda.device)} - ${escapeHtml(res.cuda.gpu_name)})</strong> (${res.cuda.params} params, ${res.cuda.sec}s): ` +
      `same=${res.cuda.mean_same_sim} diff=${res.cuda.mean_diff_sim}</div>`;
  }, box);
});

async function refreshGpuPill() {
  const pill = document.getElementById("gpu-pill");
  try {
    const res = await fetch("/api/gpu");
    const g = await res.json();
    if (g.available) {
      pill.textContent = `CUDA: ${g.name} (${g.total_vram_mb} MB)`;
      pill.classList.add("ready");
    } else {
      pill.textContent = "Backend: CPU";
    }
  } catch {
    pill.textContent = "Backend: CPU";
  }
}

// Initialize workbench
applyTheme(localStorage.getItem("nn_workbench_theme") || "light");
refreshGpuPill();
resetLab();
