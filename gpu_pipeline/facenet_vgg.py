"""Full-resolution 160x160 VGGFace2 (InceptionResnetV1 + MTCNN) on RTX CUDA GPU."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import time
from typing import Any

from PIL import Image


def _pil_to_b64_jpeg(img: Image.Image, size: int = 160) -> str:
    resized = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a) + 1e-12)
    nb = math.sqrt(sum(y * y for y in b) + 1e-12)
    return dot / (na * nb)


class FaceNetVGGFace2:
    """Real-world 160x160 facial detection, alignment, and 512-D recognition on RTX CUDA."""

    def __init__(self, gallery_path: str | Path | None = None) -> None:
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN

        self.torch = torch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(
            image_size=160,
            margin=18,
            keep_all=True,
            min_face_size=30,
            post_process=True,
            device=self.device,
        )
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self.gallery_path = Path(gallery_path) if gallery_path else None
        self.gallery: dict[str, dict[str, Any]] = {}
        self._load_gallery()

    def _load_gallery(self) -> None:
        if self.gallery_path and self.gallery_path.exists():
            try:
                self.gallery = json.loads(self.gallery_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.gallery = {}

    def _save_gallery(self) -> None:
        if self.gallery_path:
            self.gallery_path.parent.mkdir(parents=True, exist_ok=True)
            self.gallery_path.write_text(json.dumps(self.gallery), encoding="utf-8")

    def _align_crop_pil(self, img: Image.Image, box: list[float] | None) -> Image.Image:
        if box is None:
            w, h = img.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            return img.crop((left, top, left + side, top + side)).resize(
                (160, 160), Image.Resampling.LANCZOS
            )
        x1, y1, x2, y2 = [float(v) for v in box]
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = bw * 0.12, bh * 0.12
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(img.width, int(x2 + pad_x))
        cy2 = min(img.height, int(y2 + pad_y))
        return img.crop((cx1, cy1, cx2, cy2)).resize((160, 160), Image.Resampling.LANCZOS)

    def _embed_tensor_batch(self, tensors) -> list[list[float]]:
        torch = self.torch
        with torch.no_grad():
            if tensors.ndim == 3:
                tensors = tensors.unsqueeze(0)
            embs = self.resnet(tensors.to(self.device))
            embs = torch.nn.functional.normalize(embs, p=2, dim=-1)
            return embs.cpu().tolist()

    def _embed_fallback_crop(self, crop_pil: Image.Image) -> list[float]:
        import numpy as np

        arr = np.asarray(crop_pil, dtype=np.float32)  # (160, 160, 3)
        arr = (arr - 127.5) / 128.0
        t = self.torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
        return self._embed_tensor_batch(t)[0]

    def embed_image_bytes(
        self, raw_bytes: bytes
    ) -> tuple[list[float], str, tuple[int, int, list[dict[str, Any]]]]:
        """Detect face via MTCNN, align to 160x160, embed to 512-D, return preview & detections."""
        if len(raw_bytes) > 16 * 1024 * 1024:
            raise ValueError("Image payload exceeds 16 MB limit")
        Image.MAX_IMAGE_PIXELS = 25_000_000
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            img = opened.convert("RGB")
        if max(img.size) > 1920:
            img.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
        boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)
        detections: list[dict[str, Any]] = []

        if boxes is not None and len(boxes) > 0:
            aligned = self.mtcnn(img)
            if aligned is not None:
                if aligned.ndim == 3:
                    aligned = aligned.unsqueeze(0)
                embs = self._embed_tensor_batch(aligned)
            else:
                embs = [self._embed_fallback_crop(self._align_crop_pil(img, boxes[0]))]

            for idx, box in enumerate(boxes[:3]):
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                lm = (
                    [[round(float(px), 1), round(float(py), 1)] for px, py in landmarks[idx]]
                    if landmarks is not None
                    else []
                )
                detections.append(
                    {
                        "box": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
                        "prob": round(float(probs[idx]), 4) if probs is not None else 1.0,
                        "landmarks": lm,
                        "emb": embs[idx] if idx < len(embs) else embs[0],
                        "crop_b64": _pil_to_b64_jpeg(self._align_crop_pil(img, box), 160),
                    }
                )
            primary = detections[0]
            return primary["emb"], primary["crop_b64"], (img.width, img.height, detections)

        crop = self._align_crop_pil(img, None)
        emb = self._embed_fallback_crop(crop)
        return emb, _pil_to_b64_jpeg(crop, 160), (img.width, img.height, [])

    def enroll(self, name: str, raw_bytes: bytes) -> dict[str, Any]:
        clean = "".join(ch for ch in name.strip() if ch.isprintable())[:48] or "Identity"
        if clean not in self.gallery and len(self.gallery) >= 100:
            raise ValueError("Enrolled gallery limit reached (max 100 identities)")
        emb, crop_b64, (_, _, dets) = self.embed_image_bytes(raw_bytes)
        self.gallery[clean] = {"emb": emb, "preview": crop_b64}
        self._save_gallery()
        return {
            "enrolled": clean,
            "detected_face_box": dets[0]["box"] if dets else None,
            "total_identities": len(self.gallery),
            "preview": crop_b64,
        }

    def list_enrolled(self) -> list[dict[str, str]]:
        return [{"name": k, "preview": v["preview"]} for k, v in self.gallery.items()]

    def remove_enrolled(self, name: str) -> None:
        if name in self.gallery:
            del self.gallery[name]
            self._save_gallery()

    def verify_pair(self, bytes_a: bytes, bytes_b: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        emb_a, prev_a, (_, _, dets_a) = self.embed_image_bytes(bytes_a)
        emb_b, prev_b, (_, _, dets_b) = self.embed_image_bytes(bytes_b)
        sim = _cosine_sim(emb_a, emb_b)
        dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(emb_a, emb_b)))

        best_a = self.match_gallery(emb_a)
        best_b = self.match_gallery(emb_b)

        return {
            "engine": f"VGGFace2 512-D ({self.device})",
            "similarity": round(sim, 4),
            "distance": round(dist, 4),
            "same_person": sim >= 0.60,
            "src_a": "MTCNN 160×160 Aligned" if dets_a else "Center 160×160 Crop",
            "src_b": "MTCNN 160×160 Aligned" if dets_b else "Center 160×160 Crop",
            "match_a": best_a,
            "match_b": best_b,
            "preview_a": prev_a,
            "preview_b": prev_b,
            "emb_a": [round(v, 3) for v in emb_a[:24]],
            "emb_b": [round(v, 3) for v in emb_b[:24]],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def match_gallery(self, emb: list[float]) -> dict[str, Any]:
        if not self.gallery:
            return {"name": "No Enrolled Faces", "sim": 0.0}
        best_name = max(self.gallery, key=lambda k: _cosine_sim(emb, self.gallery[k]["emb"]))
        best_sim = _cosine_sim(emb, self.gallery[best_name]["emb"])
        return {"name": best_name, "sim": round(best_sim, 4)}

    def detect_live(self, raw_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        _, _, (fw, fh, dets) = self.embed_image_bytes(raw_bytes)
        faces_out = []
        for d in dets:
            match = self.match_gallery(d["emb"])
            known = bool(self.gallery) and match["sim"] >= 0.60
            faces_out.append(
                {
                    "box": d["box"],
                    "landmarks": d["landmarks"],
                    "prob": d["prob"],
                    "match": match["name"] if known else "Unknown",
                    "sim": match["sim"],
                    "known": known,
                }
            )
        return {
            "frame_w": fw,
            "frame_h": fh,
            "faces": faces_out,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "device": str(self.device),
        }
