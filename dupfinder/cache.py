"""Persistent SQLite scan cache keyed by (path, size, mtime_ns).

Zero external dependencies (uses Python stdlib `sqlite3`). Eliminates repeated
file hashing, pixel decoding, EXIF inspection, and perceptual hashing on repeat
scans of large libraries while guaranteeing zero stale hits when size or mtime
changes.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

CACHE_SCHEMA_VERSION = 1


def default_cache_path() -> Path:
    """Return the platform-appropriate default SQLite cache file path."""
    env_override = os.environ.get("DUPFINDER_CACHE_PATH", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return (base / "dupfinder" / "cache.sqlite3").resolve()


class ScanCache:
    """Thread-safe SQLite metadata & hash cache keyed by (path, size, mtime_ns)."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else default_cache_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._dirty = 0
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS file_cache (
                    path TEXT PRIMARY KEY,
                    schema_version INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    partial_hash TEXT,
                    sha256 TEXT,
                    pixel_sha256 TEXT,
                    width INTEGER,
                    height INTEGER,
                    format TEXT,
                    captured_at TEXT,
                    exif_count INTEGER,
                    dhash TEXT,
                    phash TEXT,
                    duration REAL,
                    video_frame_hashes TEXT
                )
                """
            )
            self._conn.commit()

    def get(self, path: Path, size: int, mtime_ns: int) -> dict[str, Any] | None:
        """Return cached entry if path, size, mtime_ns, and schema version match."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM file_cache WHERE path = ? AND size = ? AND mtime_ns = ? AND schema_version = ?",
                (str(path), int(size), int(mtime_ns), CACHE_SCHEMA_VERSION),
            ).fetchone()
        if row is None:
            return None
        return dict(row)

    def put(self, path: Path, size: int, mtime_ns: int, fields: dict[str, Any]) -> None:
        """Insert or update cached columns for a file without wiping other fields."""
        allowed = (
            "partial_hash",
            "sha256",
            "pixel_sha256",
            "width",
            "height",
            "format",
            "captured_at",
            "exif_count",
            "dhash",
            "phash",
            "duration",
            "video_frame_hashes",
        )
        updates = {k: fields[k] for k in allowed if k in fields and fields[k] is not None}
        if not updates:
            return
        with self._lock:
            existing = self._conn.execute(
                "SELECT size, mtime_ns, schema_version FROM file_cache WHERE path = ?",
                (str(path),),
            ).fetchone()
            if (
                existing is not None
                and int(existing["size"]) == int(size)
                and int(existing["mtime_ns"]) == int(mtime_ns)
                and int(existing["schema_version"]) == CACHE_SCHEMA_VERSION
            ):
                cols = ", ".join(f"{k} = ?" for k in updates)
                self._conn.execute(
                    f"UPDATE file_cache SET {cols} WHERE path = ?",
                    (*updates.values(), str(path)),
                )
            else:
                cols = ["path", "schema_version", "size", "mtime_ns", *updates.keys()]
                placeholders = ", ".join("?" for _ in cols)
                self._conn.execute(
                    f"INSERT OR REPLACE INTO file_cache ({', '.join(cols)}) VALUES ({placeholders})",
                    (str(path), CACHE_SCHEMA_VERSION, int(size), int(mtime_ns), *updates.values()),
                )
            self._dirty += 1
            if self._dirty >= 64:
                self._conn.commit()
                self._dirty = 0

    def commit(self) -> None:
        with self._lock:
            if self._dirty:
                self._conn.commit()
                self._dirty = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM file_cache").fetchone()[0]
        try:
            size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        except OSError:
            size_bytes = 0
        return {
            "path": str(self.db_path),
            "entries": int(count),
            "size_bytes": int(size_bytes),
        }

    def close(self) -> None:
        try:
            self.commit()
        finally:
            with self._lock:
                self._conn.close()

    def __enter__(self) -> "ScanCache":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
