"""Opt-in perceptual image & video keyframe hashing (pure Python + Pillow).

Zero extra dependencies (no NumPy or PyTorch). Used ONLY when the user opts
into `include_similar=True` to catch resized, re-compressed, or mild color/
brightness edits. Exact modes (`exact_bytes`, `exact_pixels`) never use this.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageOps

from .config import register_heif_support

_DCT_SIZE = 32
_DCT_LOW = 8

# Precompute cosine basis table for fast 32x32 -> 8x8 2D DCT without NumPy.
_COS_TABLE: tuple[tuple[float, ...], ...] = tuple(
    tuple(
        math.cos((2 * x + 1) * k * math.pi / (2 * _DCT_SIZE))
        for x in range(_DCT_SIZE)
    )
    for k in range(_DCT_LOW)
)


def _prepare_gray(img: Image.Image) -> Image.Image:
    transposed = ImageOps.exif_transpose(img)
    if getattr(transposed, "is_animated", False):
        try:
            transposed.seek(0)
        except Exception:
            pass
    if transposed.mode in ("RGBA", "LA", "PA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        transposed = Image.alpha_composite(bg, rgba)
    return transposed.convert("L")


def _image_pixels(gray: Image.Image) -> list[int]:
    if hasattr(gray, "get_flattened_data"):
        return list(gray.get_flattened_data())
    return list(gray.getdata())


def compute_dhash(img: Image.Image) -> str:
    """Compute a 64-bit horizontal gradient difference hash (16 hex chars)."""
    gray = _prepare_gray(img).resize((9, 8), Image.Resampling.BILINEAR)
    pixels = _image_pixels(gray)
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    return f"{bits:016x}"


def compute_phash(img: Image.Image) -> str:
    """Compute a 64-bit DCT perceptual hash (16 hex chars)."""
    gray = _prepare_gray(img).resize((_DCT_SIZE, _DCT_SIZE), Image.Resampling.BILINEAR)
    raw = _image_pixels(gray)
    rows = [raw[r * _DCT_SIZE : (r + 1) * _DCT_SIZE] for r in range(_DCT_SIZE)]

    # Separable 1D DCT along rows (only keep first 8 frequencies).
    tmp = [
        [sum(row[x] * _COS_TABLE[u][x] for x in range(_DCT_SIZE)) for u in range(_DCT_LOW)]
        for row in rows
    ]
    # 1D DCT along columns (only keep first 8x8 low-frequency block).
    dct_low: list[float] = []
    for v in range(_DCT_LOW):
        cos_v = _COS_TABLE[v]
        for u in range(_DCT_LOW):
            val = sum(tmp[y][u] * cos_v[y] for y in range(_DCT_SIZE))
            dct_low.append(val)

    # Median over AC terms (exclude DC term at index 0) for brightness invariance.
    ac_sorted = sorted(dct_low[1:])
    median = (ac_sorted[31] + ac_sorted[32]) / 2.0

    bits = 0
    for val in dct_low:
        bits = (bits << 1) | (1 if val > median else 0)
    return f"{bits:016x}"


def compute_image_perceptual_hashes(path: Path) -> tuple[str, str]:
    """Return `(dhash_hex, phash_hex)` for an image file."""
    register_heif_support()
    with Image.open(path) as img:
        return compute_dhash(img), compute_phash(img)


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Return the Hamming bit distance between two equal-width hex hashes."""
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def similarity_percent(hamming_dist: int, bits: int = 64) -> float:
    """Convert a Hamming distance into a 0..100% similarity score."""
    return round(max(0.0, 100.0 * (1.0 - hamming_dist / max(1, bits))), 1)


def video_frame_distance(hashes_a: Sequence[str], hashes_b: Sequence[str]) -> int:
    """Compare two videos' sampled keyframe hash lists using median Hamming distance."""
    if not hashes_a or not hashes_b:
        return 64
    if len(hashes_a) == len(hashes_b):
        dists = sorted(hamming_distance_hex(a, b) for a, b in zip(hashes_a, hashes_b))
    else:
        # Handle slight count mismatch by matching each frame in the shorter list to best neighbor.
        short, long_ = (hashes_a, hashes_b) if len(hashes_a) <= len(hashes_b) else (hashes_b, hashes_a)
        dists = sorted(min(hamming_distance_hex(a, b) for b in long_) for a in short)
    return dists[len(dists) // 2]
