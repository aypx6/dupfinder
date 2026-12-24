"""Fast exact-copy duplicate scanner (byte size -> partial hash -> full SHA-256)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    DEFAULT_KEEP_STRATEGY,
    KEEP_STRATEGIES,
    SUPPORTED_EXTENSIONS,
    VIDEO_EXTENSIONS,
    compute_sha256,
    format_bytes,
    register_heif_support,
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


def _extract_exif_captured_at(path: Path, fallback_mtime: float) -> str:
    """Extract EXIF capture timestamp if present, else fall back to file mtime."""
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


def _read_media_info(path: Path, stat: os.stat_result, sha256: str) -> dict[str, Any]:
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

    if not is_video:
        captured_at = _extract_exif_captured_at(path, stat.st_mtime)
        try:
            register_heif_support()
            with Image.open(path) as raw:
                fmt = (raw.format or fmt).upper()
                transposed = ImageOps.exif_transpose(raw)
                width, height = transposed.size
        except (UnidentifiedImageError, OSError, ValueError):
            pass

    return {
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
        "sha256": sha256,
    }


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
    # Default: shortest_path
    return (len(path_str), path_str.lower())


def apply_keep_strategy(
    report: dict[str, Any],
    *,
    keep_strategy: str = DEFAULT_KEEP_STRATEGY,
    primary_folder: str | None = None,
) -> dict[str, Any]:
    """Re-rank recommended keep copy in each exact group without re-scanning disk."""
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
    report.setdefault("summary", {})["keep_strategy"] = keep_strategy
    report["summary"]["primary_folder"] = str(primary_path) if primary_path else None
    return report


def scan_exact_duplicates(
    folders: str | Path | Iterable[str | Path],
    *,
    recursive: bool = True,
    include_videos: bool = True,
    exclude_dirs: Iterable[str | Path] = (),
    keep_strategy: str = DEFAULT_KEEP_STRATEGY,
    primary_folder: str | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Find 100% byte-for-byte identical copies across one or more folders."""
    if keep_strategy not in KEEP_STRATEGIES:
        raise ValueError(f"keep_strategy must be one of {KEEP_STRATEGIES}, got {keep_strategy!r}.")

    start = time.perf_counter()
    resolved_folders, paths = discover_media(
        folders,
        recursive=recursive,
        include_videos=include_videos,
        exclude_dirs=exclude_dirs,
    )

    errors: list[dict[str, str]] = []
    size_buckets: dict[int, list[tuple[Path, os.stat_result]]] = defaultdict(list)

    for p in paths:
        _check_cancel(cancel_event)
        try:
            st = p.stat()
        except OSError as exc:
            errors.append({"path": str(p), "error": str(exc)})
            continue
        size_buckets[int(st.st_size)].append((p, st))

    # Stage 1: only inspect files whose byte size appears >= 2 times.
    size_candidates = [
        entry for bucket in size_buckets.values() if len(bucket) >= 2 for entry in bucket
    ]
    partial_buckets: dict[tuple[int, str], list[tuple[Path, os.stat_result]]] = defaultdict(list)
    total_size_cand = len(size_candidates)

    for idx, (p, st) in enumerate(size_candidates, start=1):
        _check_cancel(cancel_event)
        try:
            ph = compute_partial_hash(p, int(st.st_size))
            partial_buckets[(int(st.st_size), ph)].append((p, st))
        except OSError as exc:
            errors.append({"path": str(p), "error": str(exc)})
        if on_progress:
            on_progress(idx, max(1, total_size_cand), f"Quick-checking {idx}/{total_size_cand} same-size files")

    # Stage 2: full streaming SHA-256 only for partial-hash collisions.
    full_candidates = [
        entry for bucket in partial_buckets.values() if len(bucket) >= 2 for entry in bucket
    ]
    sha_buckets: dict[str, list[tuple[Path, os.stat_result]]] = defaultdict(list)
    total_full = len(full_candidates)

    for idx, (p, st) in enumerate(full_candidates, start=1):
        _check_cancel(cancel_event)
        try:
            digest = compute_sha256(p)
            sha_buckets[digest].append((p, st))
        except OSError as exc:
            errors.append({"path": str(p), "error": str(exc)})
        if on_progress:
            on_progress(idx, max(1, total_full), f"Verifying SHA-256 {idx}/{total_full}")

    groups: list[dict[str, Any]] = []
    for digest, entries in sha_buckets.items():
        if len(entries) < 2:
            continue
        members = [_read_media_info(p, st, digest) for p, st in entries]
        file_size = int(members[0]["size"])
        reclaimable = file_size * (len(members) - 1)
        media_type = "video" if members[0]["media_type"] == "video" else "image"
        groups.append(
            {
                "group_id": "",
                "sha256": digest,
                "media_type": media_type,
                "count": len(members),
                "redundant_count": len(members) - 1,
                "file_size": file_size,
                "file_size_human": format_bytes(file_size),
                "reclaimable_bytes": reclaimable,
                "reclaimable_human": format_bytes(reclaimable),
                "recommended_keep_path": "",
                "items": members,
            }
        )

    groups.sort(key=lambda g: (-g["reclaimable_bytes"], -g["count"], g["sha256"]))
    for idx, grp in enumerate(groups, start=1):
        grp["group_id"] = f"grp_{idx:04d}"

    redundant_files = sum(g["redundant_count"] for g in groups)
    reclaimable_total = sum(g["reclaimable_bytes"] for g in groups)
    video_groups = sum(1 for g in groups if g["media_type"] == "video")

    report: dict[str, Any] = {
        "summary": {
            "folders": resolved_folders,
            "recursive": recursive,
            "include_videos": include_videos,
            "total_scanned": len(paths),
            "size_candidates": total_size_cand,
            "total_groups": len(groups),
            "image_groups": len(groups) - video_groups,
            "video_groups": video_groups,
            "redundant_files": redundant_files,
            "reclaimable_bytes": reclaimable_total,
            "reclaimable_human": format_bytes(reclaimable_total),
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
        "media_type",
        "role",
        "sha256",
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
                        "media_type": item.get("media_type", "image"),
                        "role": "keep" if item.get("is_recommended_keep") else "duplicate",
                        "sha256": item.get("sha256", ""),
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
