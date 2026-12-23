"""DINOv2 Duplicate Image Detector package (requires Python >=3.12)."""

from .config import REQUIRED_PYTHON_STR, REQUIRED_PYTHON_VERSION, enforce_python_version

enforce_python_version()

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "REQUIRED_PYTHON_STR",
    "REQUIRED_PYTHON_VERSION",
    "enforce_python_version",
]
