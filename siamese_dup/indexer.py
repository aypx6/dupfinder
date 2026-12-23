"""Multi-folder discovery, DINOv2 FAISS IndexFlatIP indexing, and near-duplicate clustering."""

from __future__ import annotations

import csv
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import (
    DEFAULT_DINOV2_MODEL,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_THRESHOLD,
    SUPPORTED_EXTENSIONS,
    compute_sha256,
    format_bytes,
)
from .dinov2 import DINOv2Encoder, l2_normalize_rows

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


def discover_images(
    folders: str | Path | Iterable[str | Path],
    *,
    recursive: bool = True,
    extensions: frozenset[str] = SUPPORTED_EXTENSIONS,
    exclude_dirs: Iterable[str | Path] = (),
) -> list[Path]:
    """Discover unique image files across one or more folders (deduplicating overlaps/symlinks)."""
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
                    if fp.suffix.lower() not in extensions:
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
                if fp.suffix.lower() not in extensions:
                    continue
                try:
                    real = fp.resolve(strict=True)
                except OSError:
                    continue
                if real.is_file() and real not in seen_files:
                    seen_files.add(real)
                    discovered.append(real)

    return discovered


def _read_image_info(path: Path) -> dict[str, Any]:
    stat = path.stat()
    width = 0
    height = 0
    img_format = path.suffix.lstrip(".").upper()
    try:
        with Image.open(path) as img:
            width, height = img.size
            img_format = (img.format or img_format).upper()
    except (UnidentifiedImageError, OSError, ValueError):
        pass
    return {
        "path": str(path),
        "name": path.name,
        "parent": str(path.parent),
        "size": int(stat.st_size),
        "size_human": format_bytes(stat.st_size),
        "width": int(width),
        "height": int(height),
        "format": img_format,
        "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .astimezone()
        .isoformat(timespec="seconds"),
    }


def save_faiss_index_bundle(
    *,
    embeddings: np.ndarray,
    valid_paths: Sequence[Path],
    index_dir: str | Path,
    folders: Sequence[str],
    recursive: bool,
    model_info: dict[str, Any],
    errors: list[dict[str, str]],
    elapsed_seconds: float,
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

    items = [_read_image_info(p) for p in valid_paths]
    metadata: dict[str, Any] = {
        "version": 2,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "folders": list(folders),
        "recursive": recursive,
        "count": len(items),
        "embed_dim": dim,
        "index_type": "IndexFlatIP",
        "elapsed_seconds": round(elapsed_seconds, 3),
        "model": model_info,
        "errors": errors,
        "items": items,
    }
    with (out_dir / METADATA_FILENAME).open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return {
        "index_dir": str(out_dir),
        "count": len(items),
        "embed_dim": dim,
        "error_count": len(errors),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "model": model_info,
    }


def build_and_save_faiss_index(
    *,
    folders: str | Path | Iterable[str | Path],
    index_dir: str | Path,
    model_name: str = DEFAULT_DINOV2_MODEL,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    recursive: bool = True,
    exclude_dirs: Iterable[str | Path] = (),
    device: str = "auto",
    on_progress: Callable[[int, int], None] | None = None,
    encoder: DINOv2Encoder | None = None,
) -> dict[str, Any]:
    """Discover images, encode with pretrained DINOv2, and build a FAISS IndexFlatIP bundle."""
    start = time.perf_counter()
    paths = discover_images(folders, recursive=recursive, exclude_dirs=exclude_dirs)
    if not paths:
        raise RuntimeError("No supported images found in the specified folder(s).")

    active_encoder = encoder or DINOv2Encoder(
        model_name=model_name,
        image_size=image_size,
        device=device,
    )
    embeddings, valid_paths, errors = active_encoder.encode_paths(
        paths,
        batch_size=batch_size,
        on_progress=on_progress,
    )

    folder_list = [
        str(Path(f).expanduser().resolve())
        for f in ([folders] if isinstance(folders, (str, Path)) else list(folders))
    ]
    return save_faiss_index_bundle(
        embeddings=embeddings,
        valid_paths=valid_paths,
        index_dir=index_dir,
        folders=folder_list,
        recursive=recursive,
        model_info=active_encoder.metadata(),
        errors=errors,
        elapsed_seconds=time.perf_counter() - start,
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


def _keep_sort_key(item: dict[str, Any]) -> tuple[int, int, int, str]:
    pixels = int(item.get("width", 0)) * int(item.get("height", 0))
    return (
        -pixels,
        -int(item.get("size", 0)),
        len(str(item.get("path", ""))),
        str(item.get("path", "")).lower(),
    )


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
    """Compute SHA-256 only for same-sized files in a cluster; returns True if all are exact."""
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for m in members:
        by_size[int(m.get("size", -1))].append(m)

    hashes: list[str] = []
    for bucket in by_size.values():
        if len(bucket) < 2:
            continue
        for m in bucket:
            path = Path(m["path"])
            if path.exists():
                try:
                    digest = compute_sha256(path)
                    m["sha256"] = digest
                    hashes.append(digest)
                except OSError:
                    pass

    return len(hashes) == len(members) and len(set(hashes)) == 1


def find_duplicate_clusters(
    index_dir: str | Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = 50,
    ignore_missing: bool = True,
) -> dict[str, Any]:
    """Query FAISS IndexFlatIP and cluster near-duplicate images above cosine threshold."""
    if not (-1.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [-1, 1], got {threshold}.")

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
                "total_groups": 0,
                "exact_groups": 0,
                "near_duplicate_groups": 0,
                "redundant_files": 0,
                "reclaimable_bytes": 0,
                "reclaimable_human": "0 B",
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                "model": metadata.get("model", {}),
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

        members.sort(key=_keep_sort_key)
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
            "total_groups": len(groups),
            "exact_groups": exact_groups,
            "near_duplicate_groups": len(groups) - exact_groups,
            "redundant_files": redundant_files,
            "reclaimable_bytes": total_reclaimable,
            "reclaimable_human": format_bytes(total_reclaimable),
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "model": metadata.get("model", {}),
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
        "role",
        "similarity_to_keep",
        "path",
        "size_bytes",
        "size_human",
        "width",
        "height",
        "format",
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
                        "role": "keep" if item.get("is_recommended_keep") else "duplicate",
                        "similarity_to_keep": item.get("similarity_to_keep", 1.0),
                        "path": item.get("path", ""),
                        "size_bytes": item.get("size", 0),
                        "size_human": item.get("size_human", ""),
                        "width": item.get("width", 0),
                        "height": item.get("height", 0),
                        "format": item.get("format", ""),
                        "modified": item.get("modified", ""),
                        "sha256": item.get("sha256", ""),
                    }
                )
    return out
