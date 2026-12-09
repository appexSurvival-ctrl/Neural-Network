"""Visualization utilities using Pillow (PNG) and self-contained HTML/SVG reports."""

from __future__ import annotations

import base64
import html
import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from .nn import Module
from .tensor import Tensor, no_grad
from .trainer import TrainHistory

_PALETTE = [
    (59, 130, 246),   # Blue
    (244, 63, 94),    # Rose
    (16, 185, 129),   # Emerald
    (245, 158, 11),   # Amber
    (168, 85, 247),   # Purple
]

_BG = (15, 23, 42)
_PANEL = (30, 41, 59)
_GRID = (51, 65, 85)
_TEXT = (226, 232, 240)
_MUTED = (148, 163, 184)


def _font(size: int = 14) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_curve_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    title: str,
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=_PANEL, outline=_GRID, width=1)
    font_title = _font(15)
    font_sm = _font(11)
    draw.text((x0 + 16, y0 + 10), title, fill=_TEXT, font=font_title)

    pad_l, pad_r, pad_t, pad_b = 52, 20, 42, 34
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b

    all_vals = [v for _, vals, _ in series for v in vals]
    if not all_vals:
        return
    lo = min(all_vals) if y_min is None else y_min
    hi = max(all_vals) if y_max is None else y_max
    if abs(hi - lo) < 1e-9:
        hi = lo + 1.0

    # Gridlines and Y labels
    for step in range(5):
        frac = step / 4.0
        gy = int(py1 - frac * (py1 - py0))
        draw.line([(px0, gy), (px1, gy)], fill=_GRID, width=1)
        val = lo + frac * (hi - lo)
        draw.text((x0 + 8, gy - 6), f"{val:.2f}", fill=_MUTED, font=font_sm)

    # Legend
    lx = x1 - 16
    for label, _, color in reversed(series):
        tw = len(label) * 7 + 22
        lx -= tw
        draw.rectangle([lx, y0 + 13, lx + 12, y0 + 23], fill=color)
        draw.text((lx + 16, y0 + 11), label, fill=_TEXT, font=font_sm)

    # Curves
    for _, vals, color in series:
        if len(vals) < 2:
            continue
        pts = []
        n = len(vals)
        for i, v in enumerate(vals):
            cx = px0 + (i / max(1, n - 1)) * (px1 - px0)
            cy = py1 - ((v - lo) / (hi - lo)) * (py1 - py0)
            pts.append((cx, cy))
        draw.line(pts, fill=color, width=3)

    draw.text((px0, py1 + 8), "Epoch 1", fill=_MUTED, font=font_sm)
    max_ep = max(len(vals) for _, vals, _ in series)
    draw.text((px1 - 54, py1 + 8), f"Epoch {max_ep}", fill=_MUTED, font=font_sm)


def save_loss_plot(
    history: TrainHistory, path: str | Path, title: str = "Training Metrics"
) -> Path:
    """Save loss and accuracy curves to a PNG image."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1040, 440
    img = Image.new("RGB", (w, h), _BG)
    draw = ImageDraw.Draw(img)
    draw.text((24, 14), title, fill=_TEXT, font=_font(18))

    loss_series = [("Train Loss", history.train_loss, _PALETTE[0])]
    if history.val_loss:
        loss_series.append(("Val Loss", history.val_loss, _PALETTE[1]))
    _draw_curve_panel(draw, (20, 48, 510, 420), loss_series, "Loss")

    acc_series = [("Train Acc", history.train_acc, _PALETTE[2])]
    if history.val_acc:
        acc_series.append(("Val Acc", history.val_acc, _PALETTE[3]))
    _draw_curve_panel(
        draw, (530, 48, 1020, 420), acc_series, "Accuracy", y_min=0.0, y_max=1.05
    )

    img.save(out_path)
    return out_path


def save_decision_boundary(
    model: Module,
    x: Sequence[Sequence[float]],
    y: Sequence[int],
    path: str | Path,
    resolution: int = 120,
    title: str = "2D Decision Boundary",
) -> Path:
    """Render a 2D probability heatmap and scatter plot for a trained classifier."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    xs = [pt[0] for pt in x]
    ys = [pt[1] for pt in x]
    xmin, xmax = min(xs) - 0.35, max(xs) + 0.35
    ymin, ymax = min(ys) - 0.35, max(ys) + 0.35

    grid_pts: list[list[float]] = []
    for gy in range(resolution):
        wy = ymax - (gy / max(1, resolution - 1)) * (ymax - ymin)
        for gx in range(resolution):
            wx = xmin + (gx / max(1, resolution - 1)) * (xmax - xmin)
            grid_pts.append([wx, wy])

    model.eval()
    with no_grad():
        probs = model(Tensor(grid_pts)).softmax()

    num_classes = probs.shape[1]
    grid_img = Image.new("RGB", (resolution, resolution))
    px = grid_img.load()
    for gy in range(resolution):
        for gx in range(resolution):
            idx = gy * resolution + gx
            start = idx * num_classes
            row_p = probs.data[start:start + num_classes]
            r = g = b = 0.0
            for c, prob in enumerate(row_p):
                cr, cg, cb = _PALETTE[c % len(_PALETTE)]
                r += cr * prob
                g += cg * prob
                b += cb * prob
            # Soft dark tint so foreground dots pop
            px[gx, gy] = (int(r * 0.55 + 15), int(g * 0.55 + 20), int(b * 0.55 + 30))

    canvas_size = 640
    header = 44
    img = Image.new("RGB", (canvas_size, canvas_size + header), _BG)
    resized = grid_img.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR)
    img.paste(resized, (0, header))

    draw = ImageDraw.Draw(img)
    draw.text((16, 12), title, fill=_TEXT, font=_font(18))

    for pt, label in zip(x, y):
        px_x = (pt[0] - xmin) / (xmax - xmin) * canvas_size
        px_y = header + (ymax - pt[1]) / (ymax - ymin) * canvas_size
        color = _PALETTE[label % len(_PALETTE)]
        r = 5
        draw.ellipse([px_x - r - 1, px_y - r - 1, px_x + r + 1, px_y + r + 1], fill=(255, 255, 255))
        draw.ellipse([px_x - r, px_y - r, px_x + r, px_y + r], fill=color)

    img.save(out_path)
    return out_path


def save_confusion_matrix(
    preds: Sequence[int],
    targets: Sequence[int],
    num_classes: int,
    path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a class-by-class confusion matrix heatmap PNG."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = [[0] * num_classes for _ in range(num_classes)]
    for p, t in zip(preds, targets):
        counts[t][p] += 1
    max_val = max(1, max(c for row in counts for c in row))

    cell = 44
    pad = 64
    size = pad + num_classes * cell + 24
    img = Image.new("RGB", (size, size + 24), _BG)
    draw = ImageDraw.Draw(img)
    font_sm = _font(12)
    draw.text((16, 12), title, fill=_TEXT, font=_font(16))

    for r in range(num_classes):
        draw.text((pad - 24, pad + 18 + r * cell + cell // 3), str(r), fill=_MUTED, font=font_sm)
        draw.text((pad + r * cell + cell // 2 - 4, pad - 4), str(r), fill=_MUTED, font=font_sm)
        for c in range(num_classes):
            val = counts[r][c]
            intensity = val / max_val
            if r == c:
                fill = (
                    int(20 + 16 * intensity),
                    int(35 + 150 * intensity),
                    int(55 + 80 * intensity),
                )
            else:
                fill = (
                    int(30 + 190 * intensity),
                    int(35 + 30 * intensity),
                    int(55 + 40 * intensity),
                )
            x0, y0 = pad + c * cell, pad + 18 + r * cell
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=fill, outline=_GRID)
            draw.text((x0 + cell // 2 - 6, y0 + cell // 2 - 6), str(val), fill=_TEXT, font=font_sm)

    img.save(out_path)
    return out_path


def save_digit_predictions(
    samples: Sequence[Sequence[float]],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    confidences: Sequence[float],
    path: str | Path,
    cols: int = 5,
    title: str = "Sample Digit Predictions",
) -> Path:
    """Render a grid of 8x8 digit images annotated with predicted and true labels."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    rows = max(1, math.ceil(n / cols))
    tile_w, tile_h = 128, 144
    header = 44
    img = Image.new("RGB", (cols * tile_w + 20, rows * tile_h + header + 16), _BG)
    draw = ImageDraw.Draw(img)
    draw.text((16, 12), title, fill=_TEXT, font=_font(16))
    font_sm = _font(12)

    for idx in range(n):
        r, c = divmod(idx, cols)
        ox = 10 + c * tile_w
        oy = header + r * tile_h
        draw.rounded_rectangle(
            [ox + 4, oy + 4, ox + tile_w - 4, oy + tile_h - 4], radius=8, fill=_PANEL
        )

        digit_img = Image.new("RGB", (8, 8))
        dpx = digit_img.load()
        vec = samples[idx]
        for py in range(8):
            for px in range(8):
                val = int(max(0.0, min(1.0, vec[py * 8 + px])) * 255)
                dpx[px, py] = (val, val, val)
        up = digit_img.resize((88, 88), Image.Resampling.NEAREST)
        img.paste(up, (ox + 20, oy + 12))

        ok = y_pred[idx] == y_true[idx]
        badge_color = (52, 211, 153) if ok else (251, 113, 133)
        label = f"P:{y_pred[idx]} ({confidences[idx]*100:.0f}%) T:{y_true[idx]}"
        draw.text((ox + 12, oy + 110), label, fill=badge_color, font=font_sm)

    img.save(out_path)
    return out_path


def save_html_report(
    title: str,
    history: TrainHistory,
    model: Module,
    summary_metrics: dict[str, str],
    image_paths: Sequence[tuple[str, Path]],
    path: str | Path,
) -> Path:
    """Create a self-contained interactive HTML report with embedded PNGs and layer stats."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    param_rows = []
    for name, p in model.named_parameters().items():
        param_rows.append(
            f"<tr><td><code>{html.escape(name)}</code></td>"
            f"<td>{p.shape}</td><td>{p.size:,}</td></tr>"
        )

    cards_html = "".join(
        f"<div class='card'><div class='label'>{html.escape(k)}</div>"
        f"<div class='val'>{html.escape(v)}</div></div>"
        for k, v in summary_metrics.items()
    )

    imgs_html = []
    for caption, img_path in image_paths:
        b64 = base64.b64encode(Path(img_path).read_bytes()).decode("ascii")
        imgs_html.append(
            f"<div class='panel'><h3>{html.escape(caption)}</h3>"
            f"<img src='data:image/png;base64,{b64}' alt='{html.escape(caption)}'/></div>"
        )

    final_train_loss = f"{history.train_loss[-1]:.4f}" if history.train_loss else "n/a"
    final_val_acc = f"{history.val_acc[-1]*100:.1f}%" if history.val_acc else "n/a"
    total_time = f"{sum(history.epoch_time):.2f}s"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{
    font-family: system-ui, -apple-system, sans-serif;
    background: #0f172a; color: #e2e8f0; margin: 0; padding: 28px;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px; font-size: 26px; }}
  .sub {{ color: #94a3b8; margin-bottom: 24px; }}
  .cards {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px; margin-bottom: 24px;
  }}
  .card {{
    background: #1e293b; border: 1px solid #334155;
    border-radius: 10px; padding: 14px 16px;
  }}
  .label {{
    color: #94a3b8; font-size: 12px;
    text-transform: uppercase; letter-spacing: .05em;
  }}
  .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #38bdf8; }}
  .panel {{
    background: #1e293b; border: 1px solid #334155;
    border-radius: 12px; padding: 16px; margin-bottom: 20px;
  }}
  .panel h3 {{ margin: 0 0 12px; font-size: 16px; }}
  img {{ max-width: 100%; border-radius: 8px; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }}
  th {{ color: #94a3b8; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title)}</h1>
  <div class="sub">
    Pure-Python Neural Network &amp; Autograd Engine Report &bull;
    Total Params: {model.num_parameters():,} &bull; Train Time: {total_time}
  </div>
  <div class="cards">
    <div class="card">
      <div class="label">Final Train Loss</div>
      <div class="val">{final_train_loss}</div>
    </div>
    <div class="card">
      <div class="label">Final Val Accuracy</div>
      <div class="val">{final_val_acc}</div>
    </div>
    {cards_html}
  </div>
  {''.join(imgs_html)}
  <div class="panel">
    <h3>Model Parameters</h3>
    <table>
      <thead><tr><th>Parameter</th><th>Shape</th><th>Count</th></tr></thead>
      <tbody>{''.join(param_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
