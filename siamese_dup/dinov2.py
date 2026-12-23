"""Pretrained Meta AI DINOv2 embedding extractor via PyTorch Hub."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    DEFAULT_DINOV2_MODEL,
    DEFAULT_IMAGE_SIZE,
    DINOV2_MODEL_INFO,
    DINOV2_PATCH_SIZE,
    DINOV2_REPO,
    IMAGENET_MEAN,
    IMAGENET_STD,
    VALID_DINOV2_MODELS,
    resolve_device,
)


def load_rgb_image(path: str | Path) -> Image.Image:
    """Open an image, normalize EXIF orientation, composite alpha on white, and return RGB."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if getattr(img, "is_animated", False):
            img.seek(0)
        has_alpha = img.mode in ("RGBA", "LA", "PA") or (
            img.mode == "P" and "transparency" in img.info
        )
        if has_alpha:
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        return img.convert("RGB")


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize every row of a 2D float32 array in a numerically safe way."""
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def validate_image_size(image_size: int) -> int:
    """Ensure input spatial resolution is a positive multiple of DINOv2 patch size (14)."""
    size = int(image_size)
    if size < DINOV2_PATCH_SIZE or size % DINOV2_PATCH_SIZE != 0:
        raise ValueError(
            f"image_size must be a multiple of {DINOV2_PATCH_SIZE} (e.g., 224, 336, 518), got {size}."
        )
    return size


class DINOv2Encoder:
    """Wraps a pretrained DINOv2 ViT backbone to produce L2-normalized image embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_DINOV2_MODEL,
        *,
        image_size: int = DEFAULT_IMAGE_SIZE,
        device: str = "auto",
        pretrained: bool = True,
        model_override: object | None = None,
    ) -> None:
        if model_name not in VALID_DINOV2_MODELS:
            raise ValueError(
                f"Unsupported DINOv2 model {model_name!r}. Choose from {VALID_DINOV2_MODELS}."
            )
        self.model_name = model_name
        self.image_size = validate_image_size(image_size)
        self.device = resolve_device(device)
        self.embed_dim = int(DINOV2_MODEL_INFO[model_name]["embed_dim"])

        import torch
        from torchvision import transforms

        self._torch = torch
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (self.image_size, self.image_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

        if model_override is not None:
            self.model = model_override
        else:
            # Downloads official Meta AI DINOv2 weights once into ~/.cache/torch/hub.
            self.model = torch.hub.load(
                DINOV2_REPO,
                model_name,
                pretrained=pretrained,
            )
        self.model.to(self.device)
        self.model.eval()

    def encode_paths(
        self,
        paths: Sequence[Path],
        *,
        batch_size: int = 32,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, list[Path], list[dict[str, str]]]:
        """Batch-extract L2-normalized embeddings for a sequence of image paths."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")

        torch = self._torch
        use_amp = self.device == "cuda"

        all_vectors: list[np.ndarray] = []
        valid_paths: list[Path] = []
        errors: list[dict[str, str]] = []

        batch_tensors = []
        batch_paths: list[Path] = []
        total = len(paths)

        def _flush() -> None:
            if not batch_tensors:
                return
            x = torch.stack(batch_tensors, dim=0).to(self.device, non_blocking=True)
            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    features = self.model(x)
            vecs = l2_normalize_rows(features.float().cpu().numpy())
            all_vectors.append(vecs)
            valid_paths.extend(batch_paths)
            batch_tensors.clear()
            batch_paths.clear()

        for idx, path in enumerate(paths, start=1):
            try:
                img = load_rgb_image(path)
                batch_tensors.append(self.transform(img))
                batch_paths.append(path)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                errors.append({"path": str(path), "error": str(exc)})
            if len(batch_tensors) >= batch_size:
                _flush()
            if on_progress:
                on_progress(idx, total)

        _flush()

        if not all_vectors:
            raise RuntimeError("No readable images found to encode.")

        embeddings = np.concatenate(all_vectors, axis=0).astype(np.float32)
        self.embed_dim = int(embeddings.shape[1])
        return embeddings, valid_paths, errors

    def metadata(self) -> dict[str, object]:
        return {
            "backend": "dinov2",
            "repo": DINOV2_REPO,
            "model_name": self.model_name,
            "image_size": self.image_size,
            "embed_dim": self.embed_dim,
            "device": self.device,
        }
