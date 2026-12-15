"""Built-in request inspector and file console served by the HTTP/1.1 server."""

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HTTP/1.1 Server Inspector</title>
  <link rel="icon" href="data:," />
  <style>
    :root {
      color-scheme: light;
      --font-display: "Bahnschrift", "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
      --font-body: "Segoe UI Variable Text", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
      --font-mono: "Cascadia Code", "Cascadia Mono", "Consolas", ui-monospace, monospace;
      --bg: #f5f3ee;
      --surface: #ffffff;
      --surface-sub: #efece5;
      --border: #ddd8cc;
      --border-strong: #bfb8a8;
      --text: #161816;
      --muted: #5d615b;
      --ink-btn: #181a18;
      --ink-btn-hover: #2d312d;
      --ink-btn-text: #f7f5f0;
      --accent: #1b6b63;
      --accent-soft: rgba(27, 107, 99, 0.10);
      --accent-2: #bd5d38;
      --accent-2-soft: rgba(189, 93, 56, 0.12);
      --ok: #1b6b63;
      --ok-soft: rgba(27, 107, 99, 0.11);
      --warn: #b06417;
      --warn-soft: rgba(176, 100, 23, 0.12);
      --danger: #b53d2e;
      --danger-soft: rgba(181, 61, 46, 0.11);
      --code-bg: #f9f8f4;
      --shadow: 0 1px 2px rgba(22, 24, 22, 0.04), 0 6px 20px rgba(22, 24, 22, 0.03);
    }

    [data-theme="dark"] {
      color-scheme: dark;
      --bg: #0e1011;
      --surface: #15181b;
      --surface-sub: #1c2024;
      --border: #272d33;
      --border-strong: #3b434c;
      --text: #ece9e0;
      --muted: #91978f;
      --ink-btn: #ebe7dc;
      --ink-btn-hover: #ffffff;
      --ink-btn-text: #141615;
      --accent: #3ea89c;
      --accent-soft: rgba(62, 168, 156, 0.14);
      --accent-2: #e07b55;
      --accent-2-soft: rgba(224, 123, 85, 0.15);
      --ok: #46c2a8;
      --ok-soft: rgba(70, 194, 168, 0.14);
      --warn: #e2a246;
      --warn-soft: rgba(226, 162, 70, 0.14);
      --danger: #e26a5a;
      --danger-soft: rgba(226, 106, 90, 0.14);
      --code-bg: #111417;
      --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
    }

    * { box-sizing: border-box; }

    @keyframes panelReveal {
      from { opacity: 0; transform: translateY(8px); }
      to { opacity: 1; transform: translateY(0); }
    }

    @keyframes rowSlide {
      from { opacity: 0; transform: translateX(-4px); }
      to { opacity: 1; transform: translateX(0); }
    }

    @keyframes livePulse {
      0%, 100% { box-shadow: 0 0 0 0 rgba(27, 107, 99, 0.45); }
      50% { box-shadow: 0 0 0 5px rgba(27, 107, 99, 0); }
    }

    body {
      margin: 0;
      font-family: var(--font-body);
      font-size: 13.5px;
      line-height: 1.45;
      color: var(--text);
      background-color: var(--bg);
      background-image: radial-gradient(var(--border) 0.75px, transparent 0.75px);
      background-size: 24px 24px;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
      transition: background-color 0.2s ease, color 0.2s ease;
    }

    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 13px 24px;
      box-shadow: 0 1px 0 rgba(22, 24, 22, 0.03);
    }

    .header-row {
      max-width: 1280px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .brand-icon { color: var(--accent); flex-shrink: 0; }
    .brand h1 {
      margin: 0;
      font-family: var(--font-display);
      font-size: 18px;
      font-weight: 700;
      letter-spacing: -0.015em;
    }
    .brand .divider { color: var(--border-strong); }
    .brand .subtitle {
      font-family: var(--font-mono);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }

    .header-tools {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .meta-pill, .ws-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface-sub);
      color: var(--muted);
      font-family: var(--font-mono);
      font-size: 11px;
      font-variant-numeric: tabular-nums;
    }

    .meta-pill strong { color: var(--text); font-weight: 600; }

    .ws-pill::before {
      content: "";
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--warn);
      flex-shrink: 0;
    }
    .ws-pill.live {
      color: var(--ok);
      background: var(--ok-soft);
      border-color: rgba(27, 107, 99, 0.28);
    }
    .ws-pill.live::before {
      background: var(--ok);
      animation: livePulse 2.2s ease-in-out infinite;
    }
    .ws-pill.paused {
      color: var(--muted);
    }
    .ws-pill.paused::before {
      background: var(--muted);
      animation: none;
    }

    .container {
      max-width: 1280px;
      margin: 22px auto;
      padding: 0 24px 44px;
    }

    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
      animation: panelReveal 240ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 13px 15px;
      box-shadow: var(--shadow);
      transition: transform 0.14s ease, border-color 0.15s ease;
    }
    .kpi-card:hover { transform: translateY(-1px); border-color: var(--border-strong); }
    .kpi-label {
      display: block;
      font-family: var(--font-mono);
      font-size: 10.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 5px;
    }
    .kpi-val {
      display: block;
      font-family: var(--font-display);
      font-size: 21px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--text);
    }
    .kpi-sub {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--muted);
      margin-left: 4px;
      font-weight: 400;
    }

    .grid-two {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      align-items: start;
    }
    .col-stack {
      display: flex;
      flex-direction: column;
      gap: 16px;
      animation: panelReveal 280ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .col-stack:nth-child(2) { animation-delay: 55ms; }

    @media (max-width: 1020px) {
      .metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .grid-two { grid-template-columns: 1fr; }
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 20px;
      box-shadow: var(--shadow);
    }

    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
      margin-bottom: 8px;
    }

    .card h2 {
      margin: 0;
      font-family: var(--font-display);
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }

    .note {
      margin: 0 0 12px 0;
      color: var(--muted);
      font-size: 12.5px;
      line-height: 1.45;
    }

    code {
      font-family: var(--font-mono);
      font-size: 11.5px;
      background: var(--surface-sub);
      border: 1px solid var(--border);
      padding: 1px 5px;
      border-radius: 4px;
      color: var(--text);
    }

    .controls {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }

    input[type="text"], textarea {
      font-family: var(--font-mono);
      font-size: 12.5px;
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      color: var(--text);
      background: var(--code-bg);
      outline: none;
      transition: border-color 0.14s ease;
    }
    input[type="text"]:focus, textarea:focus { border-color: var(--accent); }
    input[type="text"] { flex: 1; min-width: 190px; }
    textarea { width: 100%; margin-bottom: 10px; resize: vertical; }

    button, a.nav-link {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      background: var(--surface-sub);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      cursor: pointer;
      font-family: var(--font-body);
      font-weight: 600;
      font-size: 12px;
      text-decoration: none;
      transition: transform 0.1s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.15s ease, border-color 0.15s ease;
    }
    button:hover:not(:disabled), a.nav-link:hover {
      border-color: var(--border-strong);
      background: var(--border);
    }
    button:active:not(:disabled) { transform: translateY(1px); }

    button.primary {
      background: var(--ink-btn);
      border-color: var(--ink-btn);
      color: var(--ink-btn-text);
    }
    button.primary:hover:not(:disabled) {
      background: var(--ink-btn-hover);
      border-color: var(--ink-btn-hover);
    }

    button.btn-subtle {
      background: transparent;
      padding: 5px 10px;
    }

    button.danger {
      color: var(--danger);
      background: var(--danger-soft);
      border-color: rgba(181, 61, 46, 0.30);
    }
    button.danger:hover { border-color: var(--danger); }

    pre.output {
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 11px 12px;
      margin: 0;
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.5;
      color: var(--text);
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 220px;
      overflow-y: auto;
    }

    .burst-meter {
      display: none;
      margin-bottom: 10px;
      padding: 9px 11px;
      background: var(--surface-sub);
      border: 1px solid var(--border);
      border-radius: 6px;
    }
    .burst-meter.visible { display: block; }
    .burst-head {
      display: flex;
      justify-content: space-between;
      font-family: var(--font-mono);
      font-size: 11.5px;
      margin-bottom: 6px;
    }
    .burst-track {
      height: 7px;
      border-radius: 999px;
      background: var(--surface);
      border: 1px solid var(--border);
      overflow: hidden;
    }
    .burst-fill {
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background: var(--accent);
      transition: width 360ms cubic-bezier(0.22, 1, 0.36, 1);
    }

    .scroll-box {
      max-height: 235px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--code-bg);
    }

    table.log-table {
      width: 100%;
      border-collapse: collapse;
      font-family: var(--font-mono);
      font-size: 11.5px;
    }
    table.log-table th, table.log-table td {
      border-bottom: 1px solid var(--border);
      padding: 7px 10px;
      text-align: left;
    }
    table.log-table th {
      position: sticky;
      top: 0;
      background: var(--surface-sub);
      color: var(--muted);
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 600;
      z-index: 1;
    }
    table.log-table tbody tr { animation: rowSlide 180ms ease both; }
    table.log-table tbody tr:last-child td { border-bottom: none; }

    .status-tag {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 700;
      font-size: 11px;
    }
    .ok .status-tag, .status-tag.ok { color: var(--ok); background: var(--ok-soft); }
    .warn .status-tag, .status-tag.warn { color: var(--warn); background: var(--warn-soft); }
    .err .status-tag, .status-tag.err { color: var(--danger); background: var(--danger-soft); }
    .ok { color: var(--ok); font-weight: 600; }
    .warn { color: var(--warn); font-weight: 600; }
    .err { color: var(--danger); font-weight: 600; }

    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
      }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="header-row">
      <div class="brand">
        <svg class="brand-icon" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
          <rect x="3" y="4" width="18" height="6" rx="1.5"></rect>
          <rect x="3" y="14" width="18" height="6" rx="1.5"></rect>
          <circle cx="7" cy="7" r="1"></circle>
          <circle cx="7" cy="17" r="1"></circle>
          <path d="M11 7h6M11 17h6"></path>
        </svg>
        <h1>HTTP/1.1 Server Inspector</h1>
        <span class="divider" aria-hidden="true">/</span>
        <span class="subtitle">Raw Sockets · WebSocket · Telemetry</span>
      </div>
      <div class="header-tools">
        <span class="meta-pill">Engine: <strong id="engine-mode">loading...</strong></span>
        <span class="meta-pill">PID: <strong id="server-pid">-</strong></span>
        <span class="ws-pill" id="ws-pill"><span id="ws-state">connecting...</span></span>
        <a href="/" class="nav-link">Neural Studio</a>
        <button id="poll-btn" onclick="togglePolling()">Pause Live</button>
        <button onclick="refreshAll()">Refresh</button>
        <button id="theme-toggle" class="btn-subtle" onclick="toggleTheme()" aria-label="Toggle color theme">Dark mode</button>
      </div>
    </div>
  </header>

  <main class="container">
    <section class="metrics-grid" aria-label="Live server telemetry">
      <div class="kpi-card">
        <span class="kpi-label">Requests Handled</span>
        <span class="kpi-val" id="st-reqs">0</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Active Sockets</span>
        <span class="kpi-val"><span id="st-active">0</span><span class="kpi-sub">(<span id="st-conns">0</span> total)</span></span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Keep-Alive Reuses</span>
        <span class="kpi-val" id="st-ka">0</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Gzip Responses</span>
        <span class="kpi-val"><span id="st-gzip">0</span><span class="kpi-sub">(<span id="st-saved">0 B</span> saved)</span></span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Cache Hits</span>
        <span class="kpi-val" id="st-cache">0</span>
      </div>
    </section>

    <div class="grid-two">
      <div class="col-stack">
        <section class="card">
          <div class="card-head">
            <h2>1. Request &amp; Header Inspector</h2>
          </div>
          <p class="note">Send live requests to <code>/echo</code>, <code>/user-agent</code>, or <code>/stream</code> and inspect exact wire headers.</p>
          <div class="controls">
            <input type="text" id="echo-input" value="hello-http-server-repeated-repeated-repeated" />
            <button class="primary" onclick="runEcho()">Send /echo</button>
            <button onclick="runUserAgent()">Check /user-agent</button>
            <button onclick="runStream()">Test /stream</button>
          </div>
          <pre class="output" id="echo-out">Output will appear here...</pre>
        </section>

        <section class="card">
          <div class="card-head">
            <h2>3. Parallel Concurrency Burst</h2>
          </div>
          <p class="note">Dispatch 15 concurrent requests across persistent sockets and measure total completion time.</p>
          <div class="controls">
            <button class="primary" onclick="runConcurrencyBurst()">Send 15 Requests</button>
          </div>
          <div class="burst-meter" id="burst-meter">
            <div class="burst-head">
              <span id="burst-summary">0 / 15 succeeded</span>
              <span id="burst-latency">0.0 ms</span>
            </div>
            <div class="burst-track"><div class="burst-fill" id="burst-fill"></div></div>
          </div>
          <pre class="output" id="burst-out">Click to run 15 parallel requests.</pre>
        </section>
      </div>

      <div class="col-stack">
        <section class="card">
          <div class="card-head">
            <h2>2. File Operations (<code>/files/*</code>)</h2>
          </div>
          <p class="note">Directory on disk: <code id="server-dir">-</code></p>
          <div class="controls">
            <input type="text" id="file-name" value="notes.txt" placeholder="filename" />
            <button class="primary" onclick="uploadFile()">POST Upload</button>
            <button onclick="downloadFile(false)">GET Full</button>
            <button onclick="downloadFile(true)">GET Range (0-9)</button>
          </div>
          <textarea id="file-content" rows="2">Sample text uploaded through raw TCP sockets.</textarea>
          <pre class="output" id="file-out" style="margin-bottom: 12px;">Upload or fetch a file to inspect ETag, Last-Modified, or Content-Range.</pre>
          <div class="scroll-box" id="file-list">Loading files...</div>
        </section>

        <section class="card">
          <div class="card-head">
            <h2>4. Recent Requests Feed</h2>
          </div>
          <p class="note">Streams live over WebSocket (<code>/ws</code>) without counting background polls.</p>
          <div class="scroll-box">
            <table class="log-table">
              <thead>
                <tr><th>Method &amp; Path</th><th>Size / Time</th><th>Status</th></tr>
              </thead>
              <tbody id="log-feed">
                <tr><td colspan="3">No requests yet.</td></tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  </main>

  <script>
    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function applyTheme(theme) {
      const btn = document.getElementById("theme-toggle");
      if (theme === "dark") {
        document.documentElement.setAttribute("data-theme", "dark");
        btn.textContent = "Light mode";
      } else {
        document.documentElement.removeAttribute("data-theme");
        btn.textContent = "Dark mode";
      }
      localStorage.setItem("nn_workbench_theme", theme);
    }

    function toggleTheme() {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
    }

    function formatWireResponse(method, path, res, bodyText) {
      const hdrLines = [];
      res.headers.forEach((v, k) => hdrLines.push(`${k}: ${v}`));
      return `> ${method} ${path} HTTP/1.1\n< HTTP/1.1 ${res.status} ${res.statusText}\n` +
        hdrLines.join("\n") + `\n\n${bodyText}`;
    }

    async function runEcho() {
      const val = encodeURIComponent(document.getElementById("echo-input").value || "hello");
      const path = "/echo/" + val;
      const res = await fetch(path);
      const text = await res.text();
      document.getElementById("echo-out").textContent = formatWireResponse("GET", path, res, text);
      refreshAll();
    }

    async function runUserAgent() {
      const res = await fetch("/user-agent");
      const text = await res.text();
      document.getElementById("echo-out").textContent = formatWireResponse("GET", "/user-agent", res, text);
      refreshAll();
    }

    async function runStream() {
      const res = await fetch("/stream");
      const text = await res.text();
      document.getElementById("echo-out").textContent = formatWireResponse("GET", "/stream", res, text);
      refreshAll();
    }

    async function uploadFile() {
      const name = document.getElementById("file-name").value.trim() || "notes.txt";
      const body = document.getElementById("file-content").value;
      const res = await fetch("/files/" + encodeURIComponent(name), {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body
      });
      document.getElementById("file-out").textContent =
        `POST /files/${name} -> ${res.status} ${res.statusText}`;
      refreshAll();
    }

    async function downloadFile(useRange, explicitName) {
      const name = explicitName || document.getElementById("file-name").value.trim() || "notes.txt";
      if (explicitName) document.getElementById("file-name").value = explicitName;
      const headers = useRange ? { "Range": "bytes=0-9" } : {};
      const res = await fetch("/files/" + encodeURIComponent(name), { headers });
      const text = await res.text();
      document.getElementById("file-out").textContent =
        formatWireResponse("GET", "/files/" + name, res, text);
      refreshAll();
    }

    async function deleteFile(name) {
      const res = await fetch("/files/" + encodeURIComponent(name), { method: "DELETE" });
      const text = await res.text();
      document.getElementById("file-out").textContent =
        `DELETE /files/${name} -> ${res.status} ${res.statusText}\n${text}`;
      refreshAll();
    }

    async function runConcurrencyBurst() {
      const meter = document.getElementById("burst-meter");
      const fill = document.getElementById("burst-fill");
      fill.style.width = "0%";
      meter.classList.add("visible");
      const t0 = performance.now();
      let done = 0;
      const jobs = Array.from({ length: 15 }, (_, i) =>
        fetch(`/echo/worker-${i + 1}`).then(async (r) => {
          const b = await r.text();
          done += 1;
          fill.style.width = `${Math.round((done / 15) * 100)}%`;
          return `${r.status}:${b}`;
        })
      );
      const results = await Promise.all(jobs);
      const elapsed = (performance.now() - t0).toFixed(1);
      document.getElementById("burst-summary").textContent = `${done} / 15 completed`;
      document.getElementById("burst-latency").textContent = `${elapsed} ms total`;
      document.getElementById("burst-out").textContent =
        `Finished 15 parallel requests in ${elapsed} ms\n` + results.join(" | ");
      refreshAll();
    }

    function renderFiles(files) {
      const box = document.getElementById("file-list");
      if (!files.length) {
        box.innerHTML = '<span style="display:block;padding:10px 12px;color:var(--muted);font-size:12px;">Directory is empty. Upload a file above.</span>';
        return;
      }
      box.innerHTML = '<table class="log-table"><thead><tr><th>Filename</th><th>Size &amp; Type</th><th>Actions</th></tr></thead><tbody>' +
        files.map(f => {
          const safe = encodeURIComponent(f.name);
          return `<tr>
            <td><strong>${escapeHtml(f.name)}</strong></td>
            <td>${escapeHtml(f.size)} B (${escapeHtml(f.mime_type)})</td>
            <td style="display:flex;gap:6px;">
              <button onclick="downloadFile(false, decodeURIComponent('${safe}'))">Open</button>
              <button class="danger" onclick="deleteFile(decodeURIComponent('${safe}'))">Delete</button>
            </td>
          </tr>`;
        }).join("") + '</tbody></table>';
    }

    function renderStats(data) {
      document.getElementById("engine-mode").textContent = data.mode + (data.tls ? " + tls" : "");
      document.getElementById("server-pid").textContent = data.pid || "-";
      if (data.directory) document.getElementById("server-dir").textContent = data.directory;
      document.getElementById("st-reqs").textContent = data.total_requests;
      document.getElementById("st-active").textContent = data.active_connections;
      document.getElementById("st-conns").textContent = data.total_connections;
      document.getElementById("st-saved").textContent = data.gzip_bytes_saved + " B";
      document.getElementById("st-gzip").textContent = data.gzip_responses;
      document.getElementById("st-cache").textContent = data.cache_hits;
      document.getElementById("st-ka").textContent = data.keepalive_reuses;

      const feed = document.getElementById("log-feed");
      const rows = (data.recent_requests || []).slice().reverse().map(item => {
        const cls = item.status < 300 ? "ok" : (item.status < 400 ? "warn" : "err");
        return `<tr>
          <td>${escapeHtml(item.method)} ${escapeHtml(item.path)}</td>
          <td>${escapeHtml(item.bytes)} B / ${escapeHtml(item.latency_ms)} ms</td>
          <td class="${cls}"><span class="status-tag">${escapeHtml(item.status)}</span></td>
        </tr>`;
      }).join("");
      feed.innerHTML = rows || '<tr><td colspan="3">No requests yet.</td></tr>';
    }

    async function refreshFiles() {
      try {
        const res = await fetch("/api/files?poll=1");
        renderFiles(await res.json());
      } catch (e) {}
    }

    async function refreshStats() {
      try {
        const res = await fetch("/api/stats?poll=1");
        renderStats(await res.json());
      } catch (e) {}
    }

    function refreshAll() {
      refreshStats();
      refreshFiles();
    }

    let ws = null;
    let pollTimer = null;
    let livePaused = false;

    function setWsVisualState(stateText, mode) {
      document.getElementById("ws-state").textContent = stateText;
      const pill = document.getElementById("ws-pill");
      pill.classList.remove("live", "paused");
      if (mode) pill.classList.add(mode);
    }

    function startFallbackPoll() {
      if (!pollTimer && !livePaused) {
        pollTimer = setInterval(refreshAll, 1500);
      }
    }

    function connectWebSocket() {
      if (livePaused) return;
      const proto = location.protocol === "https:" ? "wss://" : "ws://";
      try {
        ws = new WebSocket(proto + location.host + "/ws");
        ws.onopen = () => {
          setWsVisualState("WebSocket (101)", "live");
          if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
        };
        ws.onmessage = (ev) => {
          if (livePaused) return;
          const msg = JSON.parse(ev.data);
          if (msg.stats) renderStats(msg.stats);
          if (msg.files) renderFiles(msg.files);
        };
        ws.onclose = () => {
          setWsVisualState(livePaused ? "paused" : "polling", livePaused ? "paused" : null);
          ws = null;
          startFallbackPoll();
        };
      } catch (e) {
        setWsVisualState("polling", null);
        startFallbackPoll();
      }
    }

    function togglePolling() {
      const btn = document.getElementById("poll-btn");
      livePaused = !livePaused;
      if (livePaused) {
        if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
        if (ws) { ws.close(); ws = null; }
        setWsVisualState("paused", "paused");
        btn.textContent = "Resume Live";
      } else {
        btn.textContent = "Pause Live";
        refreshAll();
        connectWebSocket();
      }
    }

    applyTheme(localStorage.getItem("nn_workbench_theme") || "light");
    refreshAll();
    connectWebSocket();
  </script>
</body>
</html>
"""
