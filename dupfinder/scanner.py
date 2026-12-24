"""Exact duplicate scanner: byte-exact SHA-256 plus exact decoded pixel/frame matching.

Matching never depends on filenames or titles.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from .cache import ScanCache
from .config import (
    DEFAULT_KEEP_STRATEGY,
    DEFAULT_MAX_HAMMING,
    KEEP_STRATEGIES,
    SUPPORTED_EXTENSIONS,
    VIDEO_EXTENSIONS,
    compute_sha256,
    format_bytes,
    register_heif_support,
)
from .perceptual import (
    compute_image_perceptual_hashes,
    hamming_distance_hex,
    similarity_percent,
    video_frame_distance,
)
from .video import (
    compute_video_keyframe_hashes,
    compute_video_pixel_hash,
    detect_video_backend,
    probe_video_metadata,
)

PARTIAL_EDGE_BYTES = 64 * 1024  # 64 KiB head + 64 KiB tail


class ScanCancelledError(RuntimeError):
    """Raised when a user cancels an active scan job."""


def _is_under_any(path: Path, excluded: Sequence[Path]) -> bool:
    for ex in excluded:
        try:
            path.relative_to(ex)
            return True
        except ValueError:
            continue
    return False


def _is_under_folder(file_path: str, primary: Path | None) -> bool:
    if primary is None:
        return False
    try:
        Path(file_path).resolve().relative_to(primary)
        return True
    except (ValueError, OSError):
        return False


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ScanCancelledError("Scan cancelled by user.")


def compute_partial_hash(path: Path, file_size: int) -> str:
    """Hash file size plus first and last 64 KiB for fast collision filtering."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(file_size.to_bytes(8, "big", signed=False))
    with path.open("rb") as fh:
        digest.update(fh.read(PARTIAL_EDGE_BYTES))
        if file_size > PARTIAL_EDGE_BYTES * 2:
            fh.seek(-PARTIAL_EDGE_BYTES, os.SEEK_END)
            digest.update(fh.read(PARTIAL_EDGE_BYTES))
    return digest.hexdigest()


def _read_image_dimensions(path: Path) -> tuple[int, int] | None:
    """Read displayed image (width, height) from header without decoding pixels."""
    register_heif_support()
    try:
        with Image.open(path) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            try:
                orientation = img.getexif().get(274, 1)
            except Exception:
                orientation = 1
            if orientation in (5, 6, 7, 8):
                w, h = h, w
            return int(w), int(h)
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def compute_image_pixel_hash(path: Path) -> str:
    """Compute an exact SHA-256 hash of an image's decoded RGBA pixels.

    Ignores filename, container/format (PNG, BMP, TIFF, lossless WebP, etc.),
    and metadata (EXIF, XMP, comments). EXIF orientation is applied first so
    two images that render identically pixel-for-pixel produce the same hash.
    """
    register_heif_support()
    digest = hashlib.sha256()
    with Image.open(path) as img:
        n_frames = int(getattr(img, "n_frames", 1) or 1)
        is_animated = bool(getattr(img, "is_animated", False)) and n_frames > 1
        if is_animated:
            digest.update(f"ANIM:{n_frames}:".encode("ascii"))
            for frame_idx in range(n_frames):
                img.seek(frame_idx)
                frame = ImageOps.exif_transpose(img).convert("RGBA")
                digest.update(f"F:{frame.width}x{frame.height}:".encode("ascii"))
                digest.update(frame.tobytes())
        else:
            frame = ImageOps.exif_transpose(img).convert("RGBA")
            digest.update(f"IMG:{frame.width}x{frame.height}:RGBA:".encode("ascii"))
            digest.update(frame.tobytes())
    return digest.hexdigest()


def discover_media(
    folders: str | Path | Iterable[str | Path],
    *,
    recursive: bool = True,
    include_videos: bool = True,
    extensions: frozenset[str] | None = None,
    exclude_dirs: Iterable[str | Path] = (),
) -> tuple[list[str], list[Path]]:
    """Discover unique image and (optionally) video files across folders."""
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

    return [str(f) for f in resolved_folders], discovered


def _extract_image_metadata(
    path: Path,
    fallback_mtime: float,
) -> tuple[str, int, int, int, str]:
    """Read `(captured_at, exif_count, width, height, format)` in one Image.open pass."""
    register_heif_support()
    captured_at = (
        datetime.fromtimestamp(fallback_mtime, tz=timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds")
    )
    exif_count = 0
    width = 0
    height = 0
    fmt = path.suffix.lstrip(".").upper()
    try:
        with Image.open(path) as img:
            fmt = (img.format or fmt).upper()
            try:
                exif = img.getexif()
                exif_count += len(exif)
                raw = exif.get(36867) or exif.get(306)
                if hasattr(exif, "get_ifd"):
                    try:
                        exif_ifd = exif.get_ifd(34665)
                        exif_count += len(exif_ifd)
                        raw = raw or exif_ifd.get(36867) or exif_ifd.get(36868)
                    except Exception:
                        pass
                    try:
                        gps_ifd = exif.get_ifd(34853)
                        exif_count += len(gps_ifd)
                    except Exception:
                        pass
                if isinstance(raw, str) and len(raw.strip()) >= 19:
                    try:
                        dt = datetime.strptime(raw.strip()[:19], "%Y:%m:%d %H:%M:%S")
                        captured_at = dt.isoformat(timespec="seconds")
                    except ValueError:
                        pass
            except Exception:
                pass
            transposed = ImageOps.exif_transpose(img)
            width, height = transposed.size
    except (UnidentifiedImageError, OSError, ValueError):
        pass
    return captured_at, int(exif_count), int(width), int(height), fmt


def _hardlink_id(stat: os.stat_result) -> str | None:
    ino = int(getattr(stat, "st_ino", 0) or 0)
    if ino == 0:
        return None
    dev = int(getattr(stat, "st_dev", 0) or 0)
    return f"{dev}:{ino}"


def compute_group_reclaimable_bytes(items: list[dict[str, Any]]) -> tuple[int, bool, int]:
    """Compute reclaimable bytes respecting hardlinks (same inode frees 0 extra bytes).

    Also marks `item["is_hardlink_sibling"]` on each item in-place.
    Returns `(reclaimable_bytes, has_hardlinks, hardlink_sibling_count)`.
    """
    kept_inodes = {
        i["hardlink_id"]
        for i in items
        if i.get("is_recommended_keep") and i.get("hardlink_id")
    }
    seen_inodes: set[str] = set(kept_inodes)
    all_inodes: dict[str, int] = {}
    for i in items:
        hid = i.get("hardlink_id")
        if hid:
            all_inodes[hid] = all_inodes.get(hid, 0) + 1
    has_hardlinks = any(count >= 2 for count in all_inodes.values())

    reclaimable = 0
    hardlink_siblings = 0
    for i in items:
        if i.get("is_recommended_keep"):
            i["is_hardlink_sibling"] = False
            continue
        hid = i.get("hardlink_id")
        if hid and hid in seen_inodes:
            i["is_hardlink_sibling"] = True
            hardlink_siblings += 1
        else:
            i["is_hardlink_sibling"] = False
            reclaimable += int(i.get("size", 0))
            if hid:
                seen_inodes.add(hid)
    return reclaimable, has_hardlinks, hardlink_siblings


def _read_media_info(
    path: Path,
    stat: os.stat_result,
    sha256: str,
    pixel_sha256: str | None = None,
    *,
    cache: ScanCache | None = None,
    dhash: str | None = None,
    phash: str | None = None,
) -> dict[str, Any]:
    is_video = path.suffix.lower() in VIDEO_EXTENSIONS
    modified = (
        datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds")
    )
    width = 0
    height = 0
    fmt = path.suffix.lstrip(".").upper()
    captured_at = modified
    exif_count = 0

    if not is_video:
        cached = cache.get(path, int(stat.st_size), int(stat.st_mtime_ns)) if cache else None
        if (
            cached
            and cached.get("captured_at") is not None
            and cached.get("exif_count") is not None
            and cached.get("width") is not None
            and cached.get("height") is not None
            and cached.get("format") is not None
        ):
            captured_at = str(cached["captured_at"])
            exif_count = int(cached["exif_count"])
            width = int(cached["width"])
            height = int(cached["height"])
            fmt = str(cached["format"])
        else:
            captured_at, exif_count, width, height, fmt = _extract_image_metadata(path, stat.st_mtime)
            if cache:
                cache.put(
                    path,
                    int(stat.st_size),
                    int(stat.st_mtime_ns),
                    {
                        "captured_at": captured_at,
                        "exif_count": exif_count,
                        "width": width,
                        "height": height,
                        "format": fmt,
                    },
                )

    info: dict[str, Any] = {
        "path": str(path),
        "name": path.name,
        "parent": str(path.parent),
        "media_type": "video" if is_video else "image",
        "size": int(stat.st_size),
        "size_human": format_bytes(stat.st_size),
        "width": int(width),
        "height": int(height),
        "format": fmt,
        "captured_at": captured_at,
        "modified": modified,
        "exif_count": int(exif_count),
        "hardlink_id": _hardlink_id(stat),
        "is_hardlink_sibling": False,
        "sha256": sha256,
    }
    if pixel_sha256:
        info["pixel_sha256"] = pixel_sha256
    if dhash:
        info["dhash"] = dhash
    if phash:
        info["phash"] = phash
    return info


def _keep_sort_key(
    item: dict[str, Any],
    *,
    strategy: str,
    primary_path: Path | None,
) -> tuple:
    path_str = str(item.get("path", ""))
    captured = str(item.get("captured_at") or item.get("modified") or "9999")
    if strategy == "oldest":
        return (captured, len(path_str), path_str.lower())
    if strategy == "primary_folder":
        in_primary = 0 if _is_under_folder(path_str, primary_path) else 1
        return (in_primary, len(path_str), path_str.lower())
    if strategy == "smallest_size":
        return (int(item.get("size", 0)), len(path_str), path_str.lower())
    if strategy == "most_metadata":
        return (-int(item.get("exif_count", 0)), len(path_str), path_str.lower())
    # Default: shortest_path
    return (len(path_str), path_str.lower())


def apply_keep_strategy(
    report: dict[str, Any],
    *,
    keep_strategy: str = DEFAULT_KEEP_STRATEGY,
    primary_folder: str | None = None,
) -> dict[str, Any]:
    """Re-rank recommended keep copy in each group without re-scanning disk."""
    if keep_strategy not in KEEP_STRATEGIES:
        raise ValueError(f"keep_strategy must be one of {KEEP_STRATEGIES}, got {keep_strategy!r}.")
    primary_path = (
        Path(primary_folder).expanduser().resolve()
        if (primary_folder and primary_folder.strip())
        else None
    )
    for grp in report.get("groups", []):
        items = grp.get("items", [])
        if not items:
            continue
        items.sort(key=lambda m: _keep_sort_key(m, strategy=keep_strategy, primary_path=primary_path))
        for idx, item in enumerate(items):
            item["is_recommended_keep"] = idx == 0
        grp["recommended_keep_path"] = items[0]["path"]
        reclaimable, has_hl, hl_siblings = compute_group_reclaimable_bytes(items)
        grp["reclaimable_bytes"] = reclaimable
        grp["reclaimable_human"] = format_bytes(reclaimable)
        grp["has_hardlinks"] = has_hl
        grp["hardlink_sibling_count"] = hl_siblings
        sizes = [int(i.get("size", 0)) for i in items]
        grp["file_size"] = int(items[0].get("size", 0))
        grp["file_size_human"] = format_bytes(grp["file_size"])
        grp["file_size_min"] = min(sizes)
        grp["file_size_max"] = max(sizes)
        grp["same_file_size"] = grp["file_size_min"] == grp["file_size_max"]

    groups = report.get("groups", [])
    groups.sort(key=lambda g: (-g.get("reclaimable_bytes", 0), -g.get("count", 0), g.get("sha256", "")))
    for idx, grp in enumerate(groups, start=1):
        if not grp.get("group_id"):
            grp["group_id"] = f"grp_{idx:04d}"

    reclaimable_total = sum(int(g.get("reclaimable_bytes", 0)) for g in groups)
    hardlink_groups = sum(1 for g in groups if g.get("has_hardlinks"))
    summary = report.setdefault("summary", {})
    summary["keep_strategy"] = keep_strategy
    summary["primary_folder"] = str(primary_path) if primary_path else None
    summary["reclaimable_bytes"] = reclaimable_total
    summary["reclaimable_human"] = format_bytes(reclaimable_total)
    summary["hardlink_groups"] = hardlink_groups
    return report


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def scan_exact_duplicates(
    folders: str | Path | Iterable[str | Path],
    *,
    recursive: bool = True,
    include_videos: bool = True,
    match_pixels: bool = True,
    include_similar: bool = False,
    max_hamming: int = DEFAULT_MAX_HAMMING,
    use_cache: bool = True,
    cache_path: str | Path | None = None,
    exclude_dirs: Iterable[str | Path] = (),
    keep_strategy: str = DEFAULT_KEEP_STRATEGY,
    primary_folder: str | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Find exact duplicate copies (and optional perceptual near-duplicates) across folders.

    Matching never relies on filenames or titles:
    - Stage 1: Byte-exact SHA-256 (size -> partial blake2b -> streaming SHA-256).
    - Stage 2 (`match_pixels=True`): Exact decoded RGBA pixels (and video frames via
      ffmpeg/OpenCV when available).
    - Stage 3 (`include_similar=True`, opt-in): Perceptual image `pHash`/`dHash` and
      video keyframe `pHash` within `max_hamming` bits.
    """
    if keep_strategy not in KEEP_STRATEGIES:
        raise ValueError(f"keep_strategy must be one of {KEEP_STRATEGIES}, got {keep_strategy!r}.")
    max_hamming = max(0, min(20, int(max_hamming)))

    start = time.perf_counter()
    resolved_folders, paths = discover_media(
        folders,
        recursive=recursive,
        include_videos=include_videos,
        exclude_dirs=exclude_dirs,
    )

    errors: list[dict[str, str]] = []
    cache_hits = 0
    cache_cm = ScanCache(cache_path) if use_cache else nullcontext(None)

    with cache_cm as cache:
        size_buckets: dict[int, list[tuple[Path, os.stat_result]]] = defaultdict(list)
        cached_rows: dict[Path, dict[str, Any]] = {}

        for p in paths:
            _check_cancel(cancel_event)
            try:
                st = p.stat()
            except OSError as exc:
                errors.append({"path": str(p), "error": str(exc)})
                continue
            size_buckets[int(st.st_size)].append((p, st))
            if cache is not None:
                row = cache.get(p, int(st.st_size), int(st.st_mtime_ns))
                if row is not None:
                    cached_rows[p] = row
                    cache_hits += 1

        # Stage 1: only inspect files whose byte size appears >= 2 times.
        size_candidates = [
            entry for bucket in size_buckets.values() if len(bucket) >= 2 for entry in bucket
        ]
        partial_buckets: dict[tuple[int, str], list[tuple[Path, os.stat_result]]] = defaultdict(list)
        total_size_cand = len(size_candidates)

        for idx, (p, st) in enumerate(size_candidates, start=1):
            _check_cancel(cancel_event)
            try:
                row = cached_rows.get(p)
                ph = row.get("partial_hash") if row else None
                if not ph:
                    ph = compute_partial_hash(p, int(st.st_size))
                    if cache is not None:
                        cache.put(p, int(st.st_size), int(st.st_mtime_ns), {"partial_hash": ph})
                partial_buckets[(int(st.st_size), str(ph))].append((p, st))
            except OSError as exc:
                errors.append({"path": str(p), "error": str(exc)})
            if on_progress:
                on_progress(idx, max(1, total_size_cand), f"Quick-checking {idx}/{total_size_cand} same-size files")

        # Stage 2: full streaming SHA-256 only for partial-hash collisions.
        full_candidates = [
            entry for bucket in partial_buckets.values() if len(bucket) >= 2 for entry in bucket
        ]
        sha_buckets: dict[str, list[tuple[Path, os.stat_result]]] = defaultdict(list)
        file_sha_map: dict[Path, str] = {}
        total_full = len(full_candidates)

        for idx, (p, st) in enumerate(full_candidates, start=1):
            _check_cancel(cancel_event)
            try:
                row = cached_rows.get(p)
                digest = row.get("sha256") if row else None
                if not digest:
                    digest = compute_sha256(p)
                    if cache is not None:
                        cache.put(p, int(st.st_size), int(st.st_mtime_ns), {"sha256": digest})
                digest_s = str(digest)
                sha_buckets[digest_s].append((p, st))
                file_sha_map[p] = digest_s
            except OSError as exc:
                errors.append({"path": str(p), "error": str(exc)})
            if on_progress:
                on_progress(idx, max(1, total_full), f"Verifying SHA-256 {idx}/{total_full}")

        # Build deduplicated file clusters: each byte-identical SHA-256 group is 1 cluster.
        clusters: list[dict[str, Any]] = []
        clustered_paths: set[Path] = set()
        for digest, entries in sha_buckets.items():
            rep_path, rep_st = entries[0]
            clusters.append(
                {
                    "entries": list(entries),
                    "rep_path": rep_path,
                    "rep_stat": rep_st,
                    "is_video": rep_path.suffix.lower() in VIDEO_EXTENSIONS,
                    "sha256": digest,
                    "pixel_sha256": None,
                    "dhash": None,
                    "phash": None,
                    "video_frame_hashes": None,
                    "duration": None,
                }
            )
            for p, _ in entries:
                clustered_paths.add(p)

        for bucket in size_buckets.values():
            for p, st in bucket:
                if p in clustered_paths:
                    continue
                clusters.append(
                    {
                        "entries": [(p, st)],
                        "rep_path": p,
                        "rep_stat": st,
                        "is_video": p.suffix.lower() in VIDEO_EXTENSIONS,
                        "sha256": file_sha_map.get(p),
                        "pixel_sha256": None,
                        "dhash": None,
                        "phash": None,
                        "video_frame_hashes": None,
                        "duration": None,
                    }
                )

        # Stage 3: exact decoded pixel / frame verification.
        pixel_candidates_count = 0
        video_pixel_candidates_count = 0
        video_backend: str | None = (
            detect_video_backend() if (include_videos and (match_pixels or include_similar)) else None
        )

        # Track cluster grouping with Union-Find so every file belongs to at most 1 group.
        n_clusters = len(clusters)
        uf = _UnionFind(n_clusters)
        exact_pixel_pairs: set[tuple[int, int]] = set()
        similar_meta: dict[int, dict[str, Any]] = {}

        if match_pixels and n_clusters >= 2:
            dim_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
            image_cluster_indices = [i for i, c in enumerate(clusters) if not c["is_video"]]
            total_img_headers = len(image_cluster_indices)
            for step, ci in enumerate(image_cluster_indices, start=1):
                _check_cancel(cancel_event)
                rep_p = clusters[ci]["rep_path"]
                rep_st = clusters[ci]["rep_stat"]
                row = cached_rows.get(rep_p)
                if row and row.get("width") and row.get("height"):
                    dims: tuple[int, int] | None = (int(row["width"]), int(row["height"]))
                else:
                    dims = _read_image_dimensions(rep_p)
                    if dims is not None and cache is not None:
                        cache.put(
                            rep_p,
                            int(rep_st.st_size),
                            int(rep_st.st_mtime_ns),
                            {"width": dims[0], "height": dims[1]},
                        )
                if dims is not None:
                    dim_buckets[dims].append(ci)
                if on_progress and (step % 25 == 0 or step == total_img_headers):
                    on_progress(step, max(1, total_img_headers), f"Reading image dimensions {step}/{total_img_headers}")

            pixel_cand_indices = [
                ci for bucket in dim_buckets.values() if len(bucket) >= 2 for ci in bucket
            ]
            pixel_candidates_count = len(pixel_cand_indices)
            pixel_buckets: dict[str, list[int]] = defaultdict(list)
            for step, ci in enumerate(pixel_cand_indices, start=1):
                _check_cancel(cancel_event)
                rep_p = clusters[ci]["rep_path"]
                rep_st = clusters[ci]["rep_stat"]
                try:
                    row = cached_rows.get(rep_p)
                    px = row.get("pixel_sha256") if row else None
                    if not px:
                        px = compute_image_pixel_hash(rep_p)
                        if cache is not None:
                            cache.put(rep_p, int(rep_st.st_size), int(rep_st.st_mtime_ns), {"pixel_sha256": px})
                    px_s = str(px)
                    clusters[ci]["pixel_sha256"] = px_s
                    pixel_buckets[px_s].append(ci)
                except Exception as exc:
                    errors.append({"path": str(rep_p), "error": f"Pixel hash failed: {exc}"})
                if on_progress:
                    on_progress(step, max(1, pixel_candidates_count), f"Checking exact pixels {step}/{pixel_candidates_count}")

            for cindices in pixel_buckets.values():
                for other_ci in cindices[1:]:
                    uf.union(cindices[0], other_ci)
                    exact_pixel_pairs.add((min(cindices[0], other_ci), max(cindices[0], other_ci)))

            if include_videos and video_backend is not None:
                vmeta_buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
                video_cluster_indices = [i for i, c in enumerate(clusters) if c["is_video"]]
                for ci in video_cluster_indices:
                    _check_cancel(cancel_event)
                    rep_p = clusters[ci]["rep_path"]
                    rep_st = clusters[ci]["rep_stat"]
                    try:
                        meta = probe_video_metadata(rep_p)
                        w = int(meta.get("width") or 0)
                        h = int(meta.get("height") or 0)
                        dur = float(meta.get("duration") or 0.0)
                        clusters[ci]["duration"] = dur
                        if cache is not None:
                            cache.put(rep_p, int(rep_st.st_size), int(rep_st.st_mtime_ns), {"width": w, "height": h, "duration": dur})
                        if w > 0 and h > 0:
                            vmeta_buckets[(w, h, int(round(dur * 10)))].append(ci)
                    except Exception as exc:
                        errors.append({"path": str(rep_p), "error": f"Video probe failed: {exc}"})

                vid_cand_indices = [
                    ci for bucket in vmeta_buckets.values() if len(bucket) >= 2 for ci in bucket
                ]
                video_pixel_candidates_count = len(vid_cand_indices)
                vpixel_buckets: dict[str, list[int]] = defaultdict(list)
                for step, ci in enumerate(vid_cand_indices, start=1):
                    _check_cancel(cancel_event)
                    rep_p = clusters[ci]["rep_path"]
                    rep_st = clusters[ci]["rep_stat"]
                    try:
                        row = cached_rows.get(rep_p)
                        vh = row.get("pixel_sha256") if row else None
                        if not vh:
                            vh = compute_video_pixel_hash(rep_p)
                            if cache is not None:
                                cache.put(rep_p, int(rep_st.st_size), int(rep_st.st_mtime_ns), {"pixel_sha256": vh})
                        vh_s = str(vh)
                        clusters[ci]["pixel_sha256"] = vh_s
                        vpixel_buckets[vh_s].append(ci)
                    except Exception as exc:
                        errors.append({"path": str(rep_p), "error": f"Video frame hash failed: {exc}"})
                    if on_progress:
                        on_progress(step, max(1, video_pixel_candidates_count), f"Checking video frames {step}/{video_pixel_candidates_count}")

                for cindices in vpixel_buckets.values():
                    for other_ci in cindices[1:]:
                        uf.union(cindices[0], other_ci)
                        exact_pixel_pairs.add((min(cindices[0], other_ci), max(cindices[0], other_ci)))

        # Stage 4 (opt-in): perceptual hashing for compressed/resized near-duplicates.
        if include_similar and n_clusters >= 2:
            # Deduplicate exact-pixel groups down to 1 representative before perceptual comparison.
            img_reps: dict[int, int] = {}
            vid_reps: dict[int, int] = {}
            for ci in range(n_clusters):
                root = uf.find(ci)
                if clusters[ci]["is_video"]:
                    vid_reps.setdefault(root, ci)
                else:
                    img_reps.setdefault(root, ci)

            img_rep_list = list(img_reps.values())
            total_p = len(img_rep_list)
            for step, ci in enumerate(img_rep_list, start=1):
                _check_cancel(cancel_event)
                rep_p = clusters[ci]["rep_path"]
                rep_st = clusters[ci]["rep_stat"]
                try:
                    row = cached_rows.get(rep_p)
                    dh = row.get("dhash") if row else None
                    ph = row.get("phash") if row else None
                    if not dh or not ph:
                        dh, ph = compute_image_perceptual_hashes(rep_p)
                        if cache is not None:
                            cache.put(rep_p, int(rep_st.st_size), int(rep_st.st_mtime_ns), {"dhash": dh, "phash": ph})
                    clusters[ci]["dhash"] = str(dh)
                    clusters[ci]["phash"] = str(ph)
                except Exception as exc:
                    errors.append({"path": str(rep_p), "error": f"Perceptual hash failed: {exc}"})
                if on_progress and (step % 15 == 0 or step == total_p):
                    on_progress(step, max(1, total_p), f"Computing perceptual hashes {step}/{total_p}")

            hashed_imgs = [ci for ci in img_rep_list if clusters[ci]["phash"] and clusters[ci]["dhash"]]
            for i in range(len(hashed_imgs)):
                _check_cancel(cancel_event)
                a = hashed_imgs[i]
                pa, da = clusters[a]["phash"], clusters[a]["dhash"]
                for j in range(i + 1, len(hashed_imgs)):
                    b = hashed_imgs[j]
                    if uf.find(a) == uf.find(b):
                        continue
                    pdist = hamming_distance_hex(pa, clusters[b]["phash"])
                    ddist = hamming_distance_hex(da, clusters[b]["dhash"])
                    if pdist <= max_hamming or (ddist <= max_hamming and pdist <= max_hamming + 2):
                        best_d = min(pdist, ddist)
                        uf.union(a, b)
                        root = uf.find(a)
                        prev = similar_meta.get(root)
                        if prev is None or best_d < prev["hamming_distance"]:
                            similar_meta[root] = {
                                "hamming_distance": best_d,
                                "similarity": similarity_percent(best_d, 64),
                                "kind": "similar_phash",
                            }

            if include_videos and video_backend is not None:
                vid_rep_list = list(vid_reps.values())
                total_vp = len(vid_rep_list)
                for step, ci in enumerate(vid_rep_list, start=1):
                    _check_cancel(cancel_event)
                    rep_p = clusters[ci]["rep_path"]
                    rep_st = clusters[ci]["rep_stat"]
                    try:
                        row = cached_rows.get(rep_p)
                        raw_fh = row.get("video_frame_hashes") if row else None
                        dur = row.get("duration") if row else None
                        if raw_fh and dur is not None:
                            fhashes = json.loads(str(raw_fh))
                            clusters[ci]["video_frame_hashes"] = fhashes
                            clusters[ci]["duration"] = float(dur)
                        else:
                            fhashes, meta = compute_video_keyframe_hashes(rep_p, num_frames=5)
                            dur_f = float(meta.get("duration") or clusters[ci]["duration"] or 0.0)
                            clusters[ci]["video_frame_hashes"] = fhashes
                            clusters[ci]["duration"] = dur_f
                            if cache is not None:
                                cache.put(
                                    rep_p,
                                    int(rep_st.st_size),
                                    int(rep_st.st_mtime_ns),
                                    {"duration": dur_f, "video_frame_hashes": json.dumps(fhashes)},
                                )
                    except Exception as exc:
                        errors.append({"path": str(rep_p), "error": f"Video keyframe hash failed: {exc}"})
                    if on_progress:
                        on_progress(step, max(1, total_vp), f"Comparing video keyframes {step}/{total_vp}")

                hashed_vids = [ci for ci in vid_rep_list if clusters[ci]["video_frame_hashes"]]
                for i in range(len(hashed_vids)):
                    _check_cancel(cancel_event)
                    a = hashed_vids[i]
                    da = float(clusters[a]["duration"] or 0.0)
                    for j in range(i + 1, len(hashed_vids)):
                        b = hashed_vids[j]
                        if uf.find(a) == uf.find(b):
                            continue
                        db = float(clusters[b]["duration"] or 0.0)
                        if da > 0 and db > 0 and abs(da - db) > max(1.5, 0.05 * max(da, db)):
                            continue
                        vdist = video_frame_distance(clusters[a]["video_frame_hashes"], clusters[b]["video_frame_hashes"])
                        if vdist <= max_hamming:
                            uf.union(a, b)
                            root = uf.find(a)
                            prev = similar_meta.get(root)
                            if prev is None or vdist < prev["hamming_distance"]:
                                similar_meta[root] = {
                                    "hamming_distance": vdist,
                                    "similarity": similarity_percent(vdist, 64),
                                    "kind": "similar_video",
                                }

        # Build final groups from Union-Find components.
        components: dict[int, list[int]] = defaultdict(list)
        for ci in range(n_clusters):
            components[uf.find(ci)].append(ci)

        # Re-map any similar_meta recorded under pre-merge roots onto final root.
        final_sim_meta: dict[int, dict[str, Any]] = {}
        for old_root, meta in similar_meta.items():
            fr = uf.find(old_root)
            prev = final_sim_meta.get(fr)
            if prev is None or meta["hamming_distance"] > prev["hamming_distance"]:
                final_sim_meta[fr] = meta

        groups: list[dict[str, Any]] = []
        for root, cindices in components.items():
            all_entries: list[tuple[Path, os.stat_result, int]] = []
            for ci in cindices:
                for p, st in clusters[ci]["entries"]:
                    all_entries.append((p, st, ci))
            if len(all_entries) < 2:
                continue

            members: list[dict[str, Any]] = []
            unique_file_shas: set[str] = set()
            pixel_shas: set[str] = set()
            for p, st, ci in all_entries:
                digest = file_sha_map.get(p)
                if digest is None:
                    row = cached_rows.get(p)
                    digest = str(row["sha256"]) if (row and row.get("sha256")) else None
                if digest is None:
                    try:
                        digest = compute_sha256(p)
                        if cache is not None:
                            cache.put(p, int(st.st_size), int(st.st_mtime_ns), {"sha256": digest})
                    except OSError as exc:
                        errors.append({"path": str(p), "error": str(exc)})
                        continue
                file_sha_map[p] = digest
                unique_file_shas.add(digest)
                c_px = clusters[ci]["pixel_sha256"]
                if c_px:
                    pixel_shas.add(c_px)
                members.append(
                    _read_media_info(
                        p,
                        st,
                        digest,
                        pixel_sha256=c_px,
                        cache=cache,
                        dhash=clusters[ci]["dhash"],
                        phash=clusters[ci]["phash"],
                    )
                )
            if len(members) < 2:
                continue

            sim_info = final_sim_meta.get(root)
            if sim_info is not None:
                match_type = sim_info["kind"]
                similarity = sim_info["similarity"]
                hamming_dist = sim_info["hamming_distance"]
            elif len(unique_file_shas) == 1:
                match_type = "exact_bytes"
                similarity = 100.0
                hamming_dist = 0
            else:
                match_type = "exact_pixels"
                similarity = 100.0
                hamming_dist = 0

            pixel_sha_out = next(iter(pixel_shas)) if len(pixel_shas) == 1 else None
            sizes = [int(m["size"]) for m in members]
            media_type = "video" if members[0]["media_type"] == "video" else "image"
            groups.append(
                {
                    "group_id": "",
                    "match_type": match_type,
                    "similarity": similarity,
                    "hamming_distance": hamming_dist,
                    "sha256": members[0]["sha256"],
                    "pixel_sha256": pixel_sha_out,
                    "media_type": media_type,
                    "count": len(members),
                    "redundant_count": len(members) - 1,
                    "file_size": sizes[0],
                    "file_size_human": format_bytes(sizes[0]),
                    "file_size_min": min(sizes),
                    "file_size_max": max(sizes),
                    "same_file_size": min(sizes) == max(sizes),
                    "has_hardlinks": False,
                    "hardlink_sibling_count": 0,
                    "reclaimable_bytes": 0,
                    "reclaimable_human": "0 B",
                    "recommended_keep_path": "",
                    "items": members,
                }
            )

        if cache is not None:
            cache.commit()
            cache_file_str: str | None = str(cache.db_path)
        else:
            cache_file_str = None

    redundant_files = sum(g["redundant_count"] for g in groups)
    video_groups = sum(1 for g in groups if g["media_type"] == "video")
    pixel_groups = sum(1 for g in groups if g["match_type"] == "exact_pixels")
    similar_groups = sum(1 for g in groups if g["match_type"] in ("similar_phash", "similar_video"))
    byte_groups = len(groups) - pixel_groups - similar_groups

    report: dict[str, Any] = {
        "summary": {
            "folders": resolved_folders,
            "recursive": recursive,
            "include_videos": include_videos,
            "match_pixels": match_pixels,
            "include_similar": include_similar,
            "max_hamming": max_hamming,
            "use_cache": use_cache,
            "cache_hits": cache_hits,
            "cache_path": cache_file_str,
            "total_scanned": len(paths),
            "size_candidates": total_size_cand,
            "pixel_candidates": pixel_candidates_count,
            "video_pixel_candidates": video_pixel_candidates_count,
            "video_pixel_backend": video_backend,
            "total_groups": len(groups),
            "image_groups": len(groups) - video_groups,
            "video_groups": video_groups,
            "byte_groups": byte_groups,
            "pixel_groups": pixel_groups,
            "similar_groups": similar_groups,
            "hardlink_groups": 0,
            "redundant_files": redundant_files,
            "reclaimable_bytes": 0,
            "reclaimable_human": "0 B",
            "error_count": len(errors),
            "elapsed_seconds": round(time.perf_counter() - start, 3),
        },
        "groups": groups,
        "errors": errors,
    }
    return apply_keep_strategy(report, keep_strategy=keep_strategy, primary_folder=primary_folder)


def export_report_json(report: dict[str, Any], output_path: str | Path) -> Path:
    """Save exact duplicate report as JSON."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return out


def export_report_csv(report: dict[str, Any], output_path: str | Path) -> Path:
    """Save exact duplicate entries as a flat CSV table."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group_id",
        "match_type",
        "similarity",
        "media_type",
        "role",
        "hardlink_sibling",
        "exif_count",
        "sha256",
        "pixel_sha256",
        "path",
        "size_bytes",
        "size_human",
        "width",
        "height",
        "format",
        "captured_at",
        "modified",
    ]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for group in report.get("groups", []):
            for item in group.get("items", []):
                writer.writerow(
                    {
                        "group_id": group["group_id"],
                        "match_type": group.get("match_type", "exact_bytes"),
                        "similarity": group.get("similarity", 100.0),
                        "media_type": item.get("media_type", "image"),
                        "role": "keep" if item.get("is_recommended_keep") else "duplicate",
                        "hardlink_sibling": bool(item.get("is_hardlink_sibling", False)),
                        "exif_count": item.get("exif_count", 0),
                        "sha256": item.get("sha256", ""),
                        "pixel_sha256": item.get("pixel_sha256", "") or group.get("pixel_sha256", "") or "",
                        "path": item.get("path", ""),
                        "size_bytes": item.get("size", 0),
                        "size_human": item.get("size_human", ""),
                        "width": item.get("width", 0),
                        "height": item.get("height", 0),
                        "format": item.get("format", ""),
                        "captured_at": item.get("captured_at", ""),
                        "modified": item.get("modified", ""),
                    }
                )
    return out
