"""Shared constants and utility helpers for exact duplicate detection."""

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
            f"dupfinder requires Python {REQUIRED_PYTHON_STR}, "
            f"but detected Python {detected}. "
            f"Install Python 3.12+ and recreate your virtual environment."
        )


IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".ico",
    }
)

HEIF_EXTENSIONS: frozenset[str] = frozenset({".heic", ".heif", ".avif"})

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".m4v",
    }
)

SUPPORTED_EXTENSIONS: frozenset[str] = IMAGE_EXTENSIONS | HEIF_EXTENSIONS

KEEP_STRATEGIES: tuple[str, ...] = (
    "shortest_path",
    "oldest",
    "primary_folder",
    "smallest_size",
    "most_metadata",
)
DEFAULT_KEEP_STRATEGY: str = "shortest_path"
DEFAULT_MAX_HAMMING: int = 6

_HEIF_REGISTERED = False


def register_heif_support() -> bool:
    """Register HEIC/HEIF/AVIF Pillow opener when `pillow-heif` is installed."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return True
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        _HEIF_REGISTERED = True
        return True
    except ImportError:
        return False


def has_heif_support() -> bool:
    """Return True if `pillow-heif` is available."""
    return register_heif_support()


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a concise human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the full streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
