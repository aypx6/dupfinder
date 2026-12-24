"""Multi-folder discovery, incremental DINOv2 + SHA-256 indexing, video support, and FAISS clustering."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    DEFAULT_DINOV2_MODEL,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_KEEP_STRATEGY,
    DEFAULT_THRESHOLD,
    KEEP_STRATEGIES,
    SUPPORTED_EXTENSIONS,
    VIDEO_EXTENSIONS,
    compute_sha256,
    format_bytes,
)
from .dinov2 import (
    DINOv2Encoder,
    ScanCancelledError,
    l2_normalize_rows,
    load_rgb_image,
    register_heif_support,
)
from .video import extract_video_keyframes

INDEX_FILENAME = "embeddings.index"
EMBEDDINGS_FILENAME = "embeddings.npy"
METADATA_FILENAME = "metadata.json"


def _is_under_any(path: Path, excluded: Sequence[Path]) -> bool:
    for ex in excluded:
        try:
            path.relative_to(ex)
            return True
        except ValueError:
            continue
    return False


def discover_media(
    folders: str | Path | Iterable[str | Path],
    *,
    recursive: bool = True,
    include_videos: bool = False,
    extensions: frozenset[str] | None = None,
    exclude_dirs: Iterable[str | Path] = (),
) -> list[Path]:
    """Discover unique image (and optionally video) files across folders."""
    allowed = extensions or (
        SUPPORTED_EXTENSIONS | VIDEO_EXTENSIONS if include_videos else SUPPORTED_EXTENSIONS
    )
    folder_list = [folders] if isinstance(folders, (str, Path)) else list(folders)
    excluded = [Path(d).expanduser().resolve() for d in exclude_dirs]

    resolved_folders: list[Path] = []
    seen_folders: set[Path] = set()
    for raw in folder_list:
        candidate = Path(raw).expanduser()
        if not candidate.exists():
            raise FileNotFoundError(f"Folder does not exist: {raw}")
        if not candidate.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {raw}")
        resolved = candidate.resolve()
        if resolved not in seen_folders:
            seen_folders.add(resolved)
            resolved_folders.append(resolved)

    discovered: list[Path] = []
    seen_files: set[Path] = set()

    for folder in resolved_folders:
        if _is_under_any(folder, excluded):
            continue
        if recursive:
            for root, dirnames, filenames in os.walk(folder, followlinks=False):
                root_path = Path(root)
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if not _is_under_any((root_path / d).resolve(), excluded)
                )
                for filename in sorted(filenames):
                    fp = root_path / filename
                    if fp.suffix.lower() not in allowed:
                        continue
                    try:
                        real = fp.resolve(strict=True)
                    except OSError:
                        continue
                    if real.is_file() and real not in seen_files:
                        seen_files.add(real)
                        discovered.append(real)
        else:
            for fp in sorted(folder.iterdir()):
                if fp.suffix.lower() not in allowed:
                    continue
                try:
                    real = fp.resolve(strict=True)
                except OSError:
                    continue
                if real.is_file() and real not in seen_files:
                    seen_files.add(real)
                    discovered.append(real)

    return discovered


def discover_images(
    folders: str | Path | Iterable[str | Path],
    *,
    recursive: bool = True,
    extensions: frozenset[str] = SUPPORTED_EXTENSIONS,
    exclude_dirs: Iterable[str | Path] = (),
) -> list[Path]:
    """Backwards-compatible image-only discovery wrapper."""
    return discover_media(
        folders,
        recursive=recursive,
        include_videos=False,
        extensions=extensions,
        exclude_dirs=exclude_dirs,
    )


def compute_sharpness(img: Image.Image) -> float:
    """Compute discrete Laplacian variance sharpness score on a downscaled grayscale copy."""
    gray = img.convert("L")
    gray.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return round(float(np.var(lap)), 2)


def _extract_exif_captured_at(path: Path, fallback_mtime: float) -> str:
    """Extract EXIF capture timestamp (`DateTimeOriginal` or `DateTime`), else file mtime."""
    register_heif_support()
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            raw = exif.get(36867) or exif.get(306)
            if not raw and hasattr(exif, "get_ifd"):
                try:
                    exif_ifd = exif.get_ifd(34665)
                    raw = exif_ifd.get(36867) or exif_ifd.get(36868)
                except Exception:
                    pass
            if isinstance(raw, str) and len(raw.strip()) >= 19:
                try:
                    dt = datetime.strptime(raw.strip()[:19], "%Y:%m:%d %H:%M:%S")
                    return dt.isoformat(timespec="seconds")
                except ValueError:
                    pass
    except Exception:
        pass
    return (
        datetime.fromtimestamp(fallback_mtime, tz=timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds")
    )


def _read_image_info(path: Path, *, img_obj: Image.Image | None = None, sha256: str | None = None) -> dict[str, Any]:
    stat = path.stat()
    width = 0
    height = 0
    sharpness = 0.0
    img_format = path.suffix.lstrip(".").upper()
    captured_at = _extract_exif_captured_at(path, stat.st_mtime)

    try:
        if img_obj is not None:
            width, height = img_obj.size
            sharpness = compute_sharpness(img_obj)
            try:
                with Image.open(path) as raw:
                    img_format = (raw.format or img_format).upper()
            except Exception:
                pass
        else:
            register_heif_support()
            with Image.open(path) as raw:
                img_format = (raw.format or img_format).upper()
                transposed = ImageOps.exif_transpose(raw)
                width, height = transposed.size
                sharpness = compute_sharpness(transposed)
    except (UnidentifiedImageError, OSError, ValueError):
        pass

    info: dict[str, Any] = {
        "path": str(path),
        "name": path.name,
        "parent": str(path.parent),
        "media_type": "image",
        "size": int(stat.st_size),
        "size_human": format_bytes(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "width": int(width),
        "height": int(height),
        "sharpness": sharpness,
        "format": img_format,
        "duration": 0.0,
        "captured_at": captured_at,
        "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds"),
    }
    if sha256:
        info["sha256"] = sha256
    return info


def _build_video_info(path: Path, meta: dict[str, Any], first_frame: Image.Image, sha256: str | None = None) -> dict[str, Any]:
    stat = path.stat()
    modified = (
        datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds")
    )
    info: dict[str, Any] = {
        "path": str(path),
        "name": path.name,
        "parent": str(path.parent),
        "media_type": "video",
        "size": int(stat.st_size),
        "size_human": format_bytes(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "width": int(meta.get("width") or first_frame.width),
        "height": int(meta.get("height") or first_frame.height),
        "sharpness": compute_sharpness(first_frame),
        "format": path.suffix.lstrip(".").upper(),
        "duration": float(meta.get("duration") or 0.0),
        "captured_at": modified,
        "modified": modified,
    }
    if sha256:
        info["sha256"] = sha256
    return info


def _load_existing_cache(
    index_dir: Path,
    *,
    model_name: str,
    image_size: int,
) -> tuple[dict[str, tuple[dict[str, Any], np.ndarray]], dict[str, np.ndarray]]:
    """Load reusable cached embeddings keyed by path and by SHA-256."""
    by_path: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    by_sha: dict[str, np.ndarray] = {}

    meta_path = index_dir / METADATA_FILENAME
    emb_path = index_dir / EMBEDDINGS_FILENAME
    if not (meta_path.exists() and emb_path.exists()):
        return by_path, by_sha

    try:
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        model_info = meta.get("model", {})
        if (
            model_info.get("model_name") != model_name
            or int(model_info.get("image_size", -1)) != int(image_size)
        ):
            return by_path, by_sha
        embeddings = np.load(emb_path).astype(np.float32)
        items = meta.get("items", [])
        if len(items) != len(embeddings):
            return by_path, by_sha
        for item, vec in zip(items, embeddings):
            path_str = str(item.get("path", ""))
            if path_str:
                by_path[path_str] = (item, vec)
            sha = item.get("sha256")
            if sha:
                by_sha[str(sha)] = vec
    except Exception:
        return {}, {}
    return by_path, by_sha


def save_faiss_index_bundle(
    *,
    embeddings: np.ndarray,
    items: Sequence[dict[str, Any]],
    index_dir: str | Path,
    folders: Sequence[str],
    recursive: bool,
    model_info: dict[str, Any],
    errors: list[dict[str, str]],
    elapsed_seconds: float,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Persist FAISS IndexFlatIP, L2-normalized embeddings.npy, and metadata.json."""
    import faiss

    normalized = np.ascontiguousarray(l2_normalize_rows(embeddings), dtype=np.float32)
    dim = int(normalized.shape[1])

    index = faiss.IndexFlatIP(dim)
    index.add(normalized)

    out_dir = Path(index_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / INDEX_FILENAME))
    np.save(out_dir / EMBEDDINGS_FILENAME, normalized)

    item_list = list(items)
    metadata: dict[str, Any] = {
        "version": 3,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "folders": list(folders),
        "recursive": recursive,
        "count": len(item_list),
        "embed_dim": dim,
        "index_type": "IndexFlatIP",
        "elapsed_seconds": round(elapsed_seconds, 3),
        "model": model_info,
        "stats": stats or {},
        "errors": errors,
        "items": item_list,
    }
    with (out_dir / METADATA_FILENAME).open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return {
        "index_dir": str(out_dir),
        "count": len(item_list),
        "embed_dim": dim,
        "error_count": len(errors),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "model": model_info,
        "stats": stats or {},
    }


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ScanCancelledError("Scan cancelled by user.")


def build_and_save_faiss_index(
    *,
    folders: str | Path | Iterable[str | Path],
    index_dir: str | Path,
    model_name: str = DEFAULT_DINOV2_MODEL,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    recursive: bool = True,
    include_videos: bool = False,
    video_frames: int = 6,
    incremental: bool = True,
    exclude_dirs: Iterable[str | Path] = (),
    device: str = "auto",
    on_progress: Callable[[int, int, str], None] | Callable[[int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    encoder: DINOv2Encoder | None = None,
) -> dict[str, Any]:
    """Discover media, reuse cached/exact SHA-256 vectors, encode with DINOv2, and save FAISS."""
    start = time.perf_counter()
    out_dir = Path(index_dir).expanduser().resolve()
    paths = discover_media(
        folders,
        recursive=recursive,
        include_videos=include_videos,
        exclude_dirs=exclude_dirs,
    )
    if not paths:
        raise RuntimeError("No supported media files found in the specified folder(s).")

    def _report(done: int, total: int, phase: str) -> None:
        if not on_progress:
            return
        try:
            on_progress(done, total, phase)  # type: ignore[misc]
        except TypeError:
            on_progress(done, total)  # type: ignore[misc]

    # 1. Load incremental cache if requested & compatible.
    cached_by_path: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    cached_by_sha: dict[str, np.ndarray] = {}
    if incremental:
        cached_by_path, cached_by_sha = _load_existing_cache(
            out_dir,
            model_name=model_name,
            image_size=image_size,
        )

    final_items: list[dict[str, Any]] = []
    final_vectors: list[np.ndarray] = []
    errors: list[dict[str, str]] = []

    to_process: list[tuple[Path, int, bool]] = []  # (path, size, is_video)
    reused_count = 0
    seen_stats: dict[Path, os.stat_result] = {}

    for p in paths:
        _check_cancel(cancel_event)
        try:
            st = p.stat()
        except OSError as exc:
            errors.append({"path": str(p), "error": str(exc)})
            continue
        seen_stats[p] = st
        key = str(p)
        cached = cached_by_path.get(key)
        if cached is not None:
            c_item, c_vec = cached
            if (
                int(c_item.get("size", -1)) == int(st.st_size)
                and int(c_item.get("mtime_ns", -1)) == int(st.st_mtime_ns)
            ):
                final_items.append(c_item)
                final_vectors.append(c_vec)
                reused_count += 1
                continue
        is_video = p.suffix.lower() in VIDEO_EXTENSIONS
        to_process.append((p, int(st.st_size), is_video))

    pruned_count = max(0, len(cached_by_path) - reused_count)

    # 2. SHA-256 fast pre-pass for same-sized uncached files.
    size_buckets: dict[int, list[Path]] = defaultdict(list)
    for p, sz, _ in to_process:
        size_buckets[sz].append(p)
    # Also consider size collisions against cached items? Only hash files sharing size in to_process.
    sha_map: dict[Path, str] = {}
    for sz, bucket in size_buckets.items():
        if len(bucket) < 2 and not cached_by_sha:
            continue
        for p in bucket:
            _check_cancel(cancel_event)
            try:
                sha_map[p] = compute_sha256(p)
            except OSError as exc:
                errors.append({"path": str(p), "error": str(exc)})

    # Group uncached work so each unique SHA-256 is encoded only once.
    encode_reps: list[tuple[Path, bool]] = []
    sha_to_rep_idx: dict[str, int] = {}
    exact_reused_entries: list[tuple[Path, bool, str, np.ndarray]] = []
    pending_copies: list[tuple[Path, bool, str]] = []  # (path, is_video, sha)

    for p, _, is_video in to_process:
        sha = sha_map.get(p)
        if sha and sha in cached_by_sha:
            exact_reused_entries.append((p, is_video, sha, cached_by_sha[sha]))
        elif sha and sha in sha_to_rep_idx:
            pending_copies.append((p, is_video, sha))
        else:
            rep_idx = len(encode_reps)
            encode_reps.append((p, is_video))
            if sha:
                sha_to_rep_idx[sha] = rep_idx

    # Fill exact matches hit in existing cache immediately.
    exact_skipped = len(exact_reused_entries) + len(pending_copies)
    for p, is_video, sha, vec in exact_reused_entries:
        if is_video:
            st = seen_stats[p]
            modified = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
            item = {
                "path": str(p), "name": p.name, "parent": str(p.parent), "media_type": "video",
                "size": int(st.st_size), "size_human": format_bytes(st.st_size),
                "mtime_ns": int(st.st_mtime_ns), "width": 0, "height": 0, "sharpness": 0.0,
                "format": p.suffix.lstrip(".").upper(), "duration": 0.0,
                "captured_at": modified, "modified": modified, "sha256": sha,
            }
        else:
            item = _read_image_info(p, sha256=sha)
        final_items.append(item)
        final_vectors.append(vec)

    # 3. Encode unique uncached items with DINOv2 (only instantiating model if needed!).
    newly_encoded = 0
    model_info: dict[str, Any] = {
        "backend": "dinov2",
        "model_name": model_name,
        "image_size": image_size,
        "embed_dim": int(final_vectors[0].shape[0]) if final_vectors else 0,
    }
    encoded_vec_by_sha: dict[str, np.ndarray] = {}

    if encode_reps:
        active_encoder = encoder or DINOv2Encoder(
            model_name=model_name,
            image_size=image_size,
            device=device,
        )
        model_info = active_encoder.metadata()
        total_reps = len(encode_reps)

        img_batch: list[Image.Image] = []
        img_batch_meta: list[tuple[Path, dict[str, Any], str | None]] = []

        def _flush_images() -> None:
            nonlocal newly_encoded
            if not img_batch:
                return
            vecs = active_encoder.encode_pil_images(
                img_batch,
                batch_size=len(img_batch),
                cancel_event=cancel_event,
            )
            for (p, item, sha), vec in zip(img_batch_meta, vecs):
                final_items.append(item)
                final_vectors.append(vec)
                newly_encoded += 1
                if sha:
                    encoded_vec_by_sha[sha] = vec
            img_batch.clear()
            img_batch_meta.clear()

        for idx, (p, is_video) in enumerate(encode_reps, start=1):
            _check_cancel(cancel_event)
            sha = sha_map.get(p)
            if is_video:
                _flush_images()
                try:
                    frames, vmeta = extract_video_keyframes(p, num_frames=video_frames)
                    frame_vecs = active_encoder.encode_pil_images(
                        frames,
                        batch_size=max(1, min(batch_size, len(frames))),
                        cancel_event=cancel_event,
                    )
                    pooled = l2_normalize_rows(frame_vecs.mean(axis=0, keepdims=True))[0]
                    item = _build_video_info(p, vmeta, frames[0], sha256=sha)
                    final_items.append(item)
                    final_vectors.append(pooled)
                    newly_encoded += 1
                    if sha:
                        encoded_vec_by_sha[sha] = pooled
                except ScanCancelledError:
                    raise
                except Exception as exc:
                    errors.append({"path": str(p), "error": str(exc)})
            else:
                try:
                    rgb = load_rgb_image(p)
                    item = _read_image_info(p, img_obj=rgb, sha256=sha)
                    img_batch.append(rgb)
                    img_batch_meta.append((p, item, sha))
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    errors.append({"path": str(p), "error": str(exc)})
                if len(img_batch) >= batch_size:
                    _flush_images()

            _report(idx, total_reps, f"Encoding {idx}/{total_reps} (reused {reused_count}, exact-skipped {exact_skipped})")

        _flush_images()

    # Copy newly encoded representative vectors to their byte-identical siblings.
    for p, is_video, sha in pending_copies:
        vec = encoded_vec_by_sha.get(sha)
        if vec is None:
            continue
        if is_video:
            st = seen_stats[p]
            modified = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
            item = {
                "path": str(p), "name": p.name, "parent": str(p.parent), "media_type": "video",
                "size": int(st.st_size), "size_human": format_bytes(st.st_size),
                "mtime_ns": int(st.st_mtime_ns), "width": 0, "height": 0, "sharpness": 0.0,
                "format": p.suffix.lstrip(".").upper(), "duration": 0.0,
                "captured_at": modified, "modified": modified, "sha256": sha,
            }
        else:
            item = _read_image_info(p, sha256=sha)
        final_items.append(item)
        final_vectors.append(vec)

    if not final_vectors:
        raise RuntimeError("No readable media files found to index.")

    embeddings = np.stack(final_vectors, axis=0).astype(np.float32)
    folder_list = [
        str(Path(f).expanduser().resolve())
        for f in ([folders] if isinstance(folders, (str, Path)) else list(folders))
    ]
    stats = {
        "reused_from_cache": reused_count,
        "exact_dedup_skipped": exact_skipped,
        "newly_encoded": newly_encoded,
        "pruned_deleted": pruned_count,
    }
    return save_faiss_index_bundle(
        embeddings=embeddings,
        items=final_items,
        index_dir=out_dir,
        folders=folder_list,
        recursive=recursive,
        model_info=model_info,
        errors=errors,
        elapsed_seconds=time.perf_counter() - start,
        stats=stats,
    )


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _is_under_folder(file_path: str, primary: Path | None) -> bool:
    if primary is None:
        return False
    try:
        Path(file_path).resolve().relative_to(primary)
        return True
    except (ValueError, OSError):
        return False


def _keep_sort_key(
    item: dict[str, Any],
    *,
    strategy: str = DEFAULT_KEEP_STRATEGY,
    primary_path: Path | None = None,
) -> tuple:
    pixels = int(item.get("width", 0)) * int(item.get("height", 0))
    sharpness = float(item.get("sharpness", 0.0))
    size = int(item.get("size", 0))
    captured = str(item.get("captured_at") or item.get("modified") or "9999")
    path_str = str(item.get("path", ""))

    if strategy == "sharpest":
        return (-sharpness, -pixels, -size, len(path_str), path_str.lower())
    if strategy == "oldest":
        return (captured, -pixels, -sharpness, -size, path_str.lower())
    if strategy == "primary_folder":
        in_primary = 0 if _is_under_folder(path_str, primary_path) else 1
        return (in_primary, -pixels, -sharpness, -size, len(path_str), path_str.lower())
    # default: "quality"
    return (-pixels, -sharpness, -size, len(path_str), path_str.lower())


def load_index_bundle(index_dir: str | Path) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Load FAISS IndexFlatIP, normalized embeddings, and metadata from an index bundle."""
    import faiss

    root = Path(index_dir).expanduser().resolve()
    idx_path = root / INDEX_FILENAME
    emb_path = root / EMBEDDINGS_FILENAME
    meta_path = root / METADATA_FILENAME
    if not (idx_path.exists() and emb_path.exists() and meta_path.exists()):
        raise FileNotFoundError(
            f"Incomplete or missing index bundle in {root}. Run `index` first."
        )

    index = faiss.read_index(str(idx_path))
    embeddings = np.load(emb_path).astype(np.float32)
    with meta_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    return index, embeddings, metadata


def _mark_exact_copies(members: list[dict[str, Any]]) -> bool:
    """Compute SHA-256 only for missing digests on same-sized files; returns True if all match."""
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for m in members:
        by_size[int(m.get("size", -1))].append(m)

    hashes: list[str] = []
    for bucket in by_size.values():
        if len(bucket) < 2:
            continue
        for m in bucket:
            digest = m.get("sha256")
            if not digest:
                path = Path(m["path"])
                if path.exists():
                    try:
                        digest = compute_sha256(path)
                        m["sha256"] = digest
                    except OSError:
                        pass
            if digest:
                hashes.append(str(digest))

    return len(hashes) == len(members) and len(set(hashes)) == 1


def find_duplicate_clusters(
    index_dir: str | Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = 50,
    keep_strategy: str = DEFAULT_KEEP_STRATEGY,
    primary_folder: str | None = None,
    ignore_missing: bool = True,
) -> dict[str, Any]:
    """Query FAISS IndexFlatIP and cluster near-duplicate images/videos above cosine threshold."""
    if not (-1.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [-1, 1], got {threshold}.")
    if keep_strategy not in KEEP_STRATEGIES:
        raise ValueError(f"keep_strategy must be one of {KEEP_STRATEGIES}, got {keep_strategy!r}.")

    primary_path = (
        Path(primary_folder).expanduser().resolve()
        if (primary_folder and primary_folder.strip())
        else None
    )

    start = time.perf_counter()
    index, embeddings, metadata = load_index_bundle(index_dir)
    items: list[dict[str, Any]] = metadata.get("items", [])
    n = len(items)

    if n < 2:
        return {
            "summary": {
                "index_dir": str(Path(index_dir).expanduser().resolve()),
                "total_indexed": n,
                "threshold": threshold,
                "top_k": top_k,
                "keep_strategy": keep_strategy,
                "total_groups": 0,
                "exact_groups": 0,
                "near_duplicate_groups": 0,
                "redundant_files": 0,
                "reclaimable_bytes": 0,
                "reclaimable_human": "0 B",
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                "model": metadata.get("model", {}),
                "index_stats": metadata.get("stats", {}),
            },
            "groups": [],
        }

    k = max(2, min(int(top_k), n))
    scores, indices = index.search(np.ascontiguousarray(embeddings, dtype=np.float32), k)

    uf = _UnionFind(n)
    for i in range(n):
        for rank in range(k):
            j = int(indices[i, rank])
            if j < 0 or j == i:
                continue
            sim = float(scores[i, rank])
            if sim < threshold:
                break
            uf.union(i, j)

    raw_clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        raw_clusters[uf.find(idx)].append(idx)

    groups: list[dict[str, Any]] = []
    for member_indices in raw_clusters.values():
        if len(member_indices) < 2:
            continue
        members: list[dict[str, Any]] = []
        for idx in member_indices:
            entry = dict(items[idx])
            if ignore_missing and not Path(entry["path"]).exists():
                continue
            entry["_idx"] = idx
            members.append(entry)
        if len(members) < 2:
            continue

        members.sort(key=lambda m: _keep_sort_key(m, strategy=keep_strategy, primary_path=primary_path))
        keep_idx = int(members[0]["_idx"])
        keep_vec = embeddings[keep_idx]

        sims_to_keep: list[float] = []
        for m in members:
            idx = int(m.pop("_idx"))
            sim = 1.0 if idx == keep_idx else float(np.dot(keep_vec, embeddings[idx]))
            sim = max(-1.0, min(1.0, sim))
            m["similarity_to_keep"] = round(sim, 4)
            m["is_recommended_keep"] = idx == keep_idx
            if idx != keep_idx:
                sims_to_keep.append(sim)

        is_exact_group = _mark_exact_copies(members)
        reclaimable = sum(int(m.get("size", 0)) for m in members[1:])
        min_sim = min(sims_to_keep) if sims_to_keep else 1.0
        mean_sim = float(np.mean(sims_to_keep)) if sims_to_keep else 1.0

        groups.append(
            {
                "group_id": "",
                "match_type": "exact" if is_exact_group else "near_duplicate",
                "count": len(members),
                "redundant_count": len(members) - 1,
                "min_similarity": round(min_sim, 4),
                "mean_similarity": round(mean_sim, 4),
                "reclaimable_bytes": reclaimable,
                "reclaimable_human": format_bytes(reclaimable),
                "recommended_keep_path": members[0]["path"],
                "items": members,
            }
        )

    groups.sort(key=lambda g: (-g["reclaimable_bytes"], -g["count"], -g["mean_similarity"]))
    for idx, grp in enumerate(groups, start=1):
        grp["group_id"] = f"grp_{idx:04d}"

    exact_groups = sum(1 for g in groups if g["match_type"] == "exact")
    redundant_files = sum(g["redundant_count"] for g in groups)
    total_reclaimable = sum(g["reclaimable_bytes"] for g in groups)

    return {
        "summary": {
            "index_dir": str(Path(index_dir).expanduser().resolve()),
            "total_indexed": n,
            "threshold": threshold,
            "top_k": k,
            "keep_strategy": keep_strategy,
            "total_groups": len(groups),
            "exact_groups": exact_groups,
            "near_duplicate_groups": len(groups) - exact_groups,
            "redundant_files": redundant_files,
            "reclaimable_bytes": total_reclaimable,
            "reclaimable_human": format_bytes(total_reclaimable),
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "model": metadata.get("model", {}),
            "index_stats": metadata.get("stats", {}),
        },
        "groups": groups,
    }


def export_report_json(report: dict[str, Any], output_path: str | Path) -> Path:
    """Save duplicate cluster report as JSON."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return out


def export_report_csv(report: dict[str, Any], output_path: str | Path) -> Path:
    """Save duplicate cluster entries as a flat CSV table."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group_id",
        "match_type",
        "media_type",
        "role",
        "similarity_to_keep",
        "path",
        "size_bytes",
        "size_human",
        "width",
        "height",
        "sharpness",
        "duration",
        "format",
        "captured_at",
        "modified",
        "sha256",
    ]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for group in report.get("groups", []):
            for item in group.get("items", []):
                writer.writerow(
                    {
                        "group_id": group["group_id"],
                        "match_type": group["match_type"],
                        "media_type": item.get("media_type", "image"),
                        "role": "keep" if item.get("is_recommended_keep") else "duplicate",
                        "similarity_to_keep": item.get("similarity_to_keep", 1.0),
                        "path": item.get("path", ""),
                        "size_bytes": item.get("size", 0),
                        "size_human": item.get("size_human", ""),
                        "width": item.get("width", 0),
                        "height": item.get("height", 0),
                        "sharpness": item.get("sharpness", 0.0),
                        "duration": item.get("duration", 0.0),
                        "format": item.get("format", ""),
                        "captured_at": item.get("captured_at", ""),
                        "modified": item.get("modified", ""),
                        "sha256": item.get("sha256", ""),
                    }
                )
    return out
