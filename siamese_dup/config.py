"""Shared constants, DINOv2 model settings, and utility helpers."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REQUIRED_PYTHON_VERSION: tuple[int, int] = (3, 12)
REQUIRED_PYTHON_STR: str = ">=3.12"


def enforce_python_version(version_info: tuple[int, ...] | None = None) -> None:
    """Raise RuntimeError if the active Python interpreter is older than 3.12."""
    current = tuple(version_info if version_info is not None else sys.version_info[:3])
    if current[:2] < REQUIRED_PYTHON_VERSION:
        detected = ".".join(str(part) for part in current)
        raise RuntimeError(
            f"siamese-dup requires Python {REQUIRED_PYTHON_STR}, "
            f"but detected Python {detected}. "
            f"Install Python 3.12+ and recreate your virtual environment."
        )


SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
    }
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Meta AI DINOv2 pretrained models loaded via torch.hub
DINOV2_REPO: str = "facebookresearch/dinov2"
DEFAULT_DINOV2_MODEL: str = "dinov2_vits14"
DINOV2_PATCH_SIZE: int = 14
DINOV2_MODEL_INFO: dict[str, dict[str, object]] = {
    "dinov2_vits14": {
        "label": "DINOv2 ViT-Small/14 (Recommended — fast, 384-d)",
        "embed_dim": 384,
        "params": "22M",
    },
    "dinov2_vitb14": {
        "label": "DINOv2 ViT-Base/14 (Higher accuracy, 768-d)",
        "embed_dim": 768,
        "params": "86M",
    },
}
VALID_DINOV2_MODELS: tuple[str, ...] = tuple(DINOV2_MODEL_INFO.keys())
VALID_IMAGE_SIZES: tuple[int, ...] = (224, 336, 518)
DEFAULT_IMAGE_SIZE: int = 224
DEFAULT_THRESHOLD: float = 0.90


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a concise human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(requested: str = "auto") -> str:
    """Resolve `auto` to `cuda`, `mps`, or `cpu` depending on availability."""
    import torch

    req = (requested or "auto").strip().lower()
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
