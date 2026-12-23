"""Safe, reversible move-to-review folder manager backed by manifest.json."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .config import format_bytes

MANIFEST_FILENAME = "manifest.json"


def _load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        return {"version": 1, "batches": []}
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "batches" not in data:
        return {"version": 1, "batches": []}
    return data


def _save_manifest(manifest_path: Path, data: dict) -> None:
    tmp = manifest_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    tmp.replace(manifest_path)


def _unique_dest(review_dir: Path, source: Path, short_id: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = review_dir / f"{stamp}_{short_id}_{source.name}"
    counter = 1
    while dest.exists():
        dest = review_dir / f"{stamp}_{short_id}_{counter}_{source.name}"
        counter += 1
    return dest


def move_to_review(
    paths: Iterable[str | Path],
    review_dir: str | Path,
    *,
    dry_run: bool = False,
) -> dict:
    """Safely move duplicate files into `review_dir` and record them in manifest.json."""
    target_dir = Path(review_dir).expanduser().resolve()
    unique_sources: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        src = Path(raw).expanduser().resolve()
        if src not in seen:
            seen.add(src)
            unique_sources.append(src)

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    entries: list[dict] = []
    errors: list[dict[str, str]] = []
    total_bytes = 0

    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)

    for src in unique_sources:
        if not src.exists() or not src.is_file():
            errors.append({"path": str(src), "error": "File does not exist"})
            continue
        try:
            src.relative_to(target_dir)
            errors.append({"path": str(src), "error": "File is already inside review folder"})
            continue
        except ValueError:
            pass

        dest = _unique_dest(target_dir, src, uuid.uuid4().hex[:8])
        try:
            size = src.stat().st_size
            if not dry_run:
                shutil.move(str(src), str(dest))
            total_bytes += size
            entries.append(
                {
                    "original_path": str(src),
                    "review_path": str(dest),
                    "size": size,
                    "restored": False,
                }
            )
        except OSError as exc:
            errors.append({"path": str(src), "error": str(exc)})

    if not dry_run and entries:
        manifest_path = target_dir / MANIFEST_FILENAME
        manifest = _load_manifest(manifest_path)
        manifest["batches"].append(
            {
                "batch_id": batch_id,
                "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "count": len(entries),
                "total_bytes": total_bytes,
                "entries": entries,
            }
        )
        _save_manifest(manifest_path, manifest)

    return {
        "batch_id": batch_id,
        "review_dir": str(target_dir),
        "dry_run": dry_run,
        "moved_count": len(entries),
        "total_bytes": total_bytes,
        "total_bytes_human": format_bytes(total_bytes),
        "entries": entries,
        "errors": errors,
    }


def list_review_batches(review_dir: str | Path) -> list[dict]:
    """Return all recorded review batches (newest first) from `manifest.json`."""
    manifest_path = Path(review_dir).expanduser().resolve() / MANIFEST_FILENAME
    batches = _load_manifest(manifest_path).get("batches", [])
    enriched: list[dict] = []
    for batch in reversed(batches):
        entries = batch.get("entries", [])
        unrestored = sum(1 for e in entries if not e.get("restored"))
        enriched.append(
            {
                **batch,
                "total_bytes_human": format_bytes(int(batch.get("total_bytes", 0))),
                "unrestored_count": unrestored,
                "status": (
                    "restored"
                    if unrestored == 0 and entries
                    else "partial"
                    if unrestored < len(entries)
                    else "active"
                ),
            }
        )
    return enriched


def restore_batch(
    review_dir: str | Path,
    *,
    batch_id: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Restore moved files back to their original paths without overwriting existing files."""
    target_dir = Path(review_dir).expanduser().resolve()
    manifest_path = target_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest.json found in review folder: {target_dir}")

    manifest = _load_manifest(manifest_path)
    batches: list[dict] = manifest.get("batches", [])

    selected: dict | None = None
    if batch_id:
        for b in batches:
            if b.get("batch_id") == batch_id:
                selected = b
                break
        if selected is None:
            raise KeyError(f"Batch ID not found: {batch_id}")
    else:
        for b in reversed(batches):
            if any(not e.get("restored") for e in b.get("entries", [])):
                selected = b
                break
        if selected is None:
            return {
                "review_dir": str(target_dir),
                "batch_id": None,
                "dry_run": dry_run,
                "restored_count": 0,
                "restored": [],
                "errors": [],
                "message": "No un-restored batches found.",
            }

    restored: list[dict] = []
    errors: list[dict[str, str]] = []
    now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    for entry in selected.get("entries", []):
        if entry.get("restored"):
            continue
        review_path = Path(entry["review_path"])
        orig_path = Path(entry["original_path"])
        if not review_path.exists():
            errors.append({"path": str(review_path), "error": "Review copy missing"})
            continue
        if orig_path.exists():
            errors.append(
                {
                    "path": str(orig_path),
                    "error": "Original path already exists; skipped to avoid overwriting",
                }
            )
            continue
        try:
            if not dry_run:
                orig_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(review_path), str(orig_path))
                entry["restored"] = True
                entry["restored_at"] = now_iso
            restored.append({"original_path": str(orig_path), "review_path": str(review_path)})
        except OSError as exc:
            errors.append({"path": str(orig_path), "error": str(exc)})

    if not dry_run and restored:
        _save_manifest(manifest_path, manifest)

    return {
        "review_dir": str(target_dir),
        "batch_id": selected.get("batch_id"),
        "dry_run": dry_run,
        "restored_count": len(restored),
        "restored": restored,
        "errors": errors,
    }
