"""Image decoding helpers with strict resource limits."""

from __future__ import annotations

import io

from PIL import Image

_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_IMAGE_PIXELS = 25_000_000


def decode_rgb_image_bytes(raw_bytes: bytes) -> Image.Image:
    """Decode an RGB image after enforcing byte and pixel limits."""
    if len(raw_bytes) > _MAX_IMAGE_BYTES:
        raise ValueError("Image payload exceeds 16 MB limit")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            width, height = opened.size
            if width * height > _MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds 25 million pixel limit")
            return opened.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds 25 million pixel limit") from exc
