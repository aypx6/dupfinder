"""FastAPI backend for exact byte-for-byte duplicate image and video detection (SHA-256).

Launch via:
    python3 -m dupfinder serve
or directly with Uvicorn:
    uvicorn dupfinder.api:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import importlib.util
import io
import json
import mimetypes
import os
import secrets
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from . import __version__
from .cache import default_cache_path
from .config import (
    DEFAULT_KEEP_STRATEGY,
    DEFAULT_MAX_HAMMING,
    KEEP_STRATEGIES,
    REQUIRED_PYTHON_STR,
    SUPPORTED_EXTENSIONS,
    VIDEO_EXTENSIONS,
    format_bytes,
    has_heif_support,
    register_heif_support,
)
from .review import delete_review_files, list_review_batches, move_to_review, restore_batch
from .scanner import (
    ScanCancelledError,
    apply_keep_strategy,
    compute_group_reclaimable_bytes,
    scan_exact_duplicates,
)
from .schemas import (
    BrowseRequest,
    HealthResponse,
    LoadReportRequest,
    RerankRequest,
    ReviewBatchesRequest,
    ReviewDeleteRequest,
    ReviewMoveRequest,
    ReviewRestoreRequest,
    ScanRequest,
)
from .video import detect_video_backend, extract_video_thumbnail

STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
THUMB_MAX_SIZE = (480, 480)
MAX_THUMB_CACHE = 400
MAX_LOG_LINES = 200


def detect_capabilities() -> dict[str, Any]:
    """Inspect installed runtime dependencies cleanly."""
    checks = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "pydantic": "pydantic",
        "pillow": "PIL",
    }
    installed: dict[str, bool] = {
        label: importlib.util.find_spec(mod) is not None for label, mod in checks.items()
    }
    heif_ok = has_heif_support()
    video_backend = detect_video_backend()
    installed["pillow_heif"] = heif_ok
    installed["video_thumbnails"] = video_backend is not None
    installed["sqlite_cache"] = True

    return {
        "required_python": REQUIRED_PYTHON_STR,
        "installed": installed,
        "video_backend": video_backend,
        "heif_support": heif_ok,
        "cpu_count": os.cpu_count() or 1,
        "home_dir": str(Path.home().resolve()),
        "cwd": str(Path.cwd().resolve()),
        "cache_path": str(default_cache_path()),
        "keep_strategies": list(KEEP_STRATEGIES),
        "default_keep_strategy": DEFAULT_KEEP_STRATEGY,
        "default_max_hamming": DEFAULT_MAX_HAMMING,
    }


class AppState:
    """Thread-safe runtime state attached to `app.state.dup`."""

    def __init__(self, *, default_review_dir: str = "artifacts/review_duplicates") -> None:
        self.lock = threading.Lock()
        self.csrf_token = secrets.token_urlsafe(24)
        self.default_review_dir = default_review_dir

        self.active_report: dict[str, Any] | None = None
        self.file_index: dict[str, Path] = {}
        self._thumb_cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.cancel_events: dict[str, threading.Event] = {}

    def assign_ids(self, report: dict[str, Any]) -> dict[str, Any]:
        new_file_index: dict[str, Path] = {}
        path_to_id: dict[str, str] = {}
        counter = 0

        for grp in report.get("groups", []):
            for item in grp.get("items", []):
                path_str = str(item.get("path", ""))
                fid = path_to_id.get(path_str)
                if fid is None:
                    counter += 1
                    fid = f"file_{counter:05d}"
                    path_to_id[path_str] = fid
                    new_file_index[fid] = Path(path_str)
                item["id"] = fid

        with self.lock:
            self.active_report = report
            self.file_index = new_file_index
            self._thumb_cache.clear()
        return report

    def get_media_path(self, file_id: str) -> Path | None:
        with self.lock:
            return self.file_index.get(file_id)

    def get_cached_thumb(self, file_id: str) -> tuple[bytes, str] | None:
        with self.lock:
            item = self._thumb_cache.get(file_id)
            if item is not None:
                self._thumb_cache.move_to_end(file_id)
            return item

    def put_cached_thumb(self, file_id: str, data: bytes, ctype: str) -> None:
        with self.lock:
            self._thumb_cache[file_id] = (data, ctype)
            self._thumb_cache.move_to_end(file_id)
            while len(self._thumb_cache) > MAX_THUMB_CACHE:
                self._thumb_cache.popitem(last=False)

    def apply_moved_paths(self, moved_paths: set[str]) -> dict[str, Any] | None:
        with self.lock:
            if self.active_report is None or not moved_paths:
                return self.active_report
            new_groups = []
            new_file_index: dict[str, Path] = {}
            for grp in self.active_report.get("groups", []):
                kept = [i for i in grp.get("items", []) if i.get("path") not in moved_paths]
                if len(kept) < 2:
                    continue
                if not any(i.get("is_recommended_keep") for i in kept):
                    kept[0]["is_recommended_keep"] = True
                    grp["recommended_keep_path"] = kept[0]["path"]
                reclaimable, has_hl, hl_siblings = compute_group_reclaimable_bytes(kept)
                sizes = [int(i.get("size", 0)) for i in kept]
                keep_item = next((i for i in kept if i.get("is_recommended_keep")), kept[0])
                grp["items"] = kept
                grp["count"] = len(kept)
                grp["redundant_count"] = len(kept) - 1
                grp["file_size"] = int(keep_item.get("size", 0))
                grp["file_size_human"] = format_bytes(grp["file_size"])
                grp["file_size_min"] = min(sizes)
                grp["file_size_max"] = max(sizes)
                grp["same_file_size"] = min(sizes) == max(sizes)
                grp["has_hardlinks"] = has_hl
                grp["hardlink_sibling_count"] = hl_siblings
                unique_shas = {i.get("sha256") for i in kept if i.get("sha256")}
                if len(unique_shas) == 1:
                    grp["match_type"] = "exact_bytes"
                    grp["similarity"] = 100.0
                    grp["hamming_distance"] = 0
                    grp["sha256"] = next(iter(unique_shas))
                grp["reclaimable_bytes"] = reclaimable
                grp["reclaimable_human"] = format_bytes(reclaimable)
                new_groups.append(grp)
                for i in kept:
                    new_file_index[i["id"]] = Path(i["path"])

            self.active_report["groups"] = new_groups
            summary = self.active_report.setdefault("summary", {})
            video_groups = sum(1 for g in new_groups if g.get("media_type") == "video")
            pixel_groups = sum(1 for g in new_groups if g.get("match_type") == "exact_pixels")
            similar_groups = sum(
                1 for g in new_groups if g.get("match_type") in ("similar_phash", "similar_video")
            )
            summary["total_groups"] = len(new_groups)
            summary["image_groups"] = len(new_groups) - video_groups
            summary["video_groups"] = video_groups
            summary["byte_groups"] = len(new_groups) - pixel_groups - similar_groups
            summary["pixel_groups"] = pixel_groups
            summary["similar_groups"] = similar_groups
            summary["hardlink_groups"] = sum(1 for g in new_groups if g.get("has_hardlinks"))
            summary["redundant_files"] = sum(int(g.get("redundant_count", 0)) for g in new_groups)
            total_reclaim = sum(int(g.get("reclaimable_bytes", 0)) for g in new_groups)
            summary["reclaimable_bytes"] = total_reclaim
            summary["reclaimable_human"] = format_bytes(total_reclaim)

            self.file_index = new_file_index
            self._thumb_cache.clear()
            return self.active_report

    def create_job(self, kind: str, title: str) -> tuple[dict[str, Any], threading.Event]:
        job_id = f"{kind}_{uuid.uuid4().hex[:8]}"
        cancel_event = threading.Event()
        job: dict[str, Any] = {
            "id": job_id,
            "kind": kind,
            "title": title,
            "status": "running",
            "progress": 0.0,
            "progress_text": "Discovering files…",
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "finished_at": None,
            "elapsed_seconds": 0.0,
            "eta_seconds": None,
            "logs": [],
            "result": None,
            "error": None,
            "_t0": time.perf_counter(),
        }
        with self.lock:
            self.jobs[job_id] = job
            self.cancel_events[job_id] = cancel_event
            if len(self.jobs) > 25:
                oldest = next(iter(self.jobs))
                self.jobs.pop(oldest, None)
                self.cancel_events.pop(oldest, None)
        return job, cancel_event

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            job = self.jobs.get(job_id)
            ev = self.cancel_events.get(job_id)
            if not job:
                return None
            if ev is not None and job["status"] == "running":
                ev.set()
                job["progress_text"] = "Cancelling…"
            return {k: v for k, v in job.items() if not k.startswith("_")}

    def append_job_log(self, job_id: str, line: str) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            job["logs"].append(line)
            if len(job["logs"]) > MAX_LOG_LINES:
                job["logs"] = job["logs"][-MAX_LOG_LINES:]
            job["elapsed_seconds"] = round(time.perf_counter() - job["_t0"], 2)

    def update_job(self, job_id: str, **fields: Any) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            job.update(fields)
            elapsed = max(0.0, time.perf_counter() - job["_t0"])
            job["elapsed_seconds"] = round(elapsed, 2)
            prog = float(job.get("progress") or 0.0)
            if job.get("status") == "running" and 0.03 <= prog < 0.999:
                job["eta_seconds"] = round(elapsed * (1.0 - prog) / prog, 1)
            else:
                job["eta_seconds"] = None

    def serialize_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return None
            return {k: v for k, v in job.items() if not k.startswith("_")}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            items = list(self.jobs.values())
            return [{k: v for k, v in j.items() if not k.startswith("_")} for j in reversed(items)]


def _render_thumbnail(path: Path) -> tuple[bytes, str]:
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        frame = extract_video_thumbnail(path)
        frame.thumbnail(THUMB_MAX_SIZE, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        frame.save(buf, format="JPEG", quality=84, optimize=True)
        return buf.getvalue(), "image/jpeg"

    register_heif_support()
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if getattr(img, "is_animated", False):
            img.seek(0)
        has_alpha = img.mode in ("RGBA", "LA", "PA") or (
            img.mode == "P" and "transparency" in img.info
        )
        if has_alpha:
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (22, 27, 36, 255))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail(THUMB_MAX_SIZE, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=84, optimize=True)
        return buf.getvalue(), "image/jpeg"


def _error_response(detail: str, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": detail, "detail": detail})


def create_app(*, default_review_dir: str | None = None) -> FastAPI:
    """Create and configure the Exact Duplicate Finder FastAPI application."""
    resolved_review = default_review_dir or os.environ.get(
        "DUPFINDER_REVIEW_DIR", "artifacts/review_duplicates"
    )
    state = AppState(default_review_dir=resolved_review)

    fastapi_app = FastAPI(
        title="DupFinder API",
        version=__version__,
        description=(
            "Fast exact-copy duplicate image and video finder using byte-size filtering, "
            "partial blake2b hashing, and full streaming SHA-256 verification."
        ),
    )
    fastapi_app.state.dup = state

    fastapi_app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "testserver"],
    )

    @fastapi_app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    @fastapi_app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException):
        return _error_response(str(exc.detail), exc.status_code)

    def require_csrf(
        x_dupfinder_token: str | None = Header(default=None, alias="X-DupFinder-Token"),
    ) -> None:
        if not x_dupfinder_token or not secrets.compare_digest(
            x_dupfinder_token, state.csrf_token
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing session token",
            )

    @fastapi_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_index() -> HTMLResponse:
        html = INDEX_HTML_PATH.read_text(encoding="utf-8")
        rendered = html.replace("__DUPFINDER_TOKEN__", state.csrf_token)
        return HTMLResponse(
            content=rendered,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": (
                    "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                    "script-src 'self' 'unsafe-inline'; connect-src 'self'"
                ),
            },
        )

    @fastapi_app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            required_python=REQUIRED_PYTHON_STR,
        )

    @fastapi_app.get("/api/status", tags=["System"])
    def get_status() -> dict[str, Any]:
        payload = detect_capabilities()
        with state.lock:
            payload["defaults"] = {"review_dir": state.default_review_dir}
            payload["has_report"] = state.active_report is not None
            payload["report"] = state.active_report
        payload["jobs"] = state.list_jobs()
        try:
            payload["batches"] = list_review_batches(state.default_review_dir)
        except Exception:
            payload["batches"] = []
        return payload

    @fastapi_app.get("/api/jobs", tags=["Jobs"])
    def list_jobs() -> dict[str, Any]:
        return {"jobs": state.list_jobs()}

    @fastapi_app.get("/api/jobs/{job_id}", tags=["Jobs"])
    def get_job(job_id: str) -> dict[str, Any]:
        job = state.serialize_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return job

    @fastapi_app.post(
        "/api/jobs/{job_id}/cancel", tags=["Jobs"], dependencies=[Depends(require_csrf)]
    )
    def cancel_job(job_id: str) -> dict[str, Any]:
        job = state.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
        return job

    @fastapi_app.get("/api/image", tags=["Media"])
    def get_image(
        id: str = Query(..., min_length=1, description="Opaque file ID from active report."),
        thumb: int = Query(default=1, ge=0, le=1),
    ) -> Response:
        media_path = state.get_media_path(id)
        if media_path is None or not media_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media not found")

        is_video = media_path.suffix.lower() in VIDEO_EXTENSIONS
        if thumb == 1 or is_video:
            cached = state.get_cached_thumb(id)
            if cached is not None:
                data, ctype = cached
            else:
                try:
                    data, ctype = _render_thumbnail(media_path)
                except Exception:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail="Preview unavailable",
                    ) from None
                state.put_cached_thumb(id, data, ctype)
        else:
            try:
                data = media_path.read_bytes()
            except OSError:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail="Could not read file"
                ) from None
            ctype = mimetypes.guess_type(media_path.name)[0] or "application/octet-stream"

        return Response(
            content=data,
            media_type=ctype,
            headers={"Cache-Control": "private, max-age=120"},
        )

    @fastapi_app.post("/api/browse", tags=["Filesystem"], dependencies=[Depends(require_csrf)])
    def browse_fs(req: BrowseRequest) -> dict[str, Any]:
        allowed_exts = {e.lower() for e in req.extensions if e.strip()}
        target = Path(req.path).expanduser() if req.path.strip() else Path.home()
        try:
            resolved = target.resolve(strict=True)
        except OSError:
            resolved = Path.home().resolve()
        if not resolved.is_dir():
            resolved = resolved.parent if resolved.parent.is_dir() else Path.home().resolve()

        directories: list[dict[str, str]] = []
        files: list[dict[str, Any]] = []
        direct_media_count = 0
        error_msg = ""

        try:
            for entry in sorted(resolved.iterdir(), key=lambda p: p.name.lower()):
                if not req.show_hidden and entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir():
                        directories.append({"name": entry.name, "path": str(entry)})
                    elif entry.is_file():
                        ext = entry.suffix.lower()
                        if ext in SUPPORTED_EXTENSIONS or ext in VIDEO_EXTENSIONS:
                            direct_media_count += 1
                        if req.mode == "file" and (not allowed_exts or ext in allowed_exts):
                            files.append(
                                {
                                    "name": entry.name,
                                    "path": str(entry),
                                    "size_human": format_bytes(entry.stat().st_size),
                                }
                            )
                except OSError:
                    continue
        except PermissionError:
            error_msg = f"Permission denied reading {resolved}"
        except OSError as exc:
            error_msg = str(exc)

        parent = str(resolved.parent) if resolved.parent != resolved else None
        return {
            "current": str(resolved),
            "parent": parent,
            "home": str(Path.home().resolve()),
            "mode": req.mode,
            "direct_image_count": direct_media_count,
            "directories": directories,
            "files": files,
            "error": error_msg,
        }

    @fastapi_app.post(
        "/api/scan",
        status_code=status.HTTP_202_ACCEPTED,
        tags=["Scan"],
        dependencies=[Depends(require_csrf)],
    )
    def start_scan(req: ScanRequest) -> dict[str, Any]:
        folders = [f.strip() for f in req.folders if f.strip()]
        if not folders:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one folder to scan.",
            )

        exclude_dirs = [d.strip() for d in req.exclude_dirs if d.strip()]
        job, cancel_event = state.create_job("scan", f"Scan {len(folders)} folder(s) for exact copies")
        job_id = job["id"]

        def _worker() -> None:
            def _progress(done: int, total: int, message: str = "") -> None:
                frac = (done / total) if total > 0 else 0.0
                state.update_job(
                    job_id,
                    progress=round(frac, 4),
                    progress_text=message or f"Scanning {done}/{total}",
                )

            try:
                report = scan_exact_duplicates(
                    folders,
                    recursive=req.recursive,
                    include_videos=req.include_videos,
                    match_pixels=req.match_pixels,
                    include_similar=req.include_similar,
                    max_hamming=req.max_hamming,
                    use_cache=req.use_cache,
                    exclude_dirs=exclude_dirs,
                    keep_strategy=req.keep_strategy,
                    primary_folder=req.primary_folder,
                    on_progress=_progress,
                    cancel_event=cancel_event,
                )
                report = state.assign_ids(report)
                s = report["summary"]
                state.append_job_log(
                    job_id,
                    f"Scanned {s['total_scanned']} files -> {s['total_groups']} exact group(s), "
                    f"{s['redundant_files']} redundant ({s['reclaimable_human']}) in {s['elapsed_seconds']:.2f}s",
                )
                state.update_job(
                    job_id,
                    status="completed",
                    progress=1.0,
                    progress_text="Scan complete",
                    result={"summary": s},
                    finished_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                )
            except ScanCancelledError as exc:
                state.append_job_log(job_id, str(exc))
                state.update_job(
                    job_id,
                    status="cancelled",
                    progress_text="Cancelled",
                    error=str(exc),
                    finished_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                )
            except Exception as exc:
                state.append_job_log(job_id, f"ERROR: {exc}")
                state.update_job(
                    job_id,
                    status="failed",
                    progress_text="Scan failed",
                    error=str(exc),
                    finished_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                )

        threading.Thread(target=_worker, daemon=True).start()
        return {"job": state.serialize_job(job_id)}

    @fastapi_app.post("/api/rerank", tags=["Scan"], dependencies=[Depends(require_csrf)])
    def rerank_report(req: RerankRequest) -> dict[str, Any]:
        with state.lock:
            if state.active_report is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No active scan report loaded.",
                )
            apply_keep_strategy(
                state.active_report,
                keep_strategy=req.keep_strategy,
                primary_folder=req.primary_folder,
            )
            return {"report": state.active_report}

    @fastapi_app.post("/api/load-report", tags=["Scan"], dependencies=[Depends(require_csrf)])
    def load_report(req: LoadReportRequest) -> dict[str, Any]:
        path = Path(req.report_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Report file not found: {path}",
            )
        try:
            with path.open("r", encoding="utf-8") as fh:
                report = json.load(fh)
            if not isinstance(report, dict) or "groups" not in report:
                raise ValueError("Invalid report JSON (expected `summary` and `groups`).")
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
        return {"report": state.assign_ids(report), "report_path": str(path)}

    @fastapi_app.post(
        "/api/review/move", tags=["Review"], dependencies=[Depends(require_csrf)]
    )
    def review_move(req: ReviewMoveRequest) -> dict[str, Any]:
        review_dir = (req.review_dir or state.default_review_dir).strip()
        if not review_dir:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Specify a quarantine folder path.",
            )
        selected_set = {str(fid) for fid in req.file_ids}

        with state.lock:
            report = state.active_report
            if report is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No active duplicate report loaded.",
                )
            for grp in report.get("groups", []):
                grp_ids = {i.get("id") for i in grp.get("items", [])}
                if grp_ids and grp_ids.issubset(selected_set):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Safety check: group {grp.get('group_id')} would have no remaining copies. "
                            "Keep at least one copy in every group."
                        ),
                    )
            paths = [state.file_index[fid] for fid in selected_set if fid in state.file_index]

        if not paths:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Selected IDs do not match any active files.",
            )

        outcome = move_to_review(paths, review_dir, dry_run=req.dry_run)
        if not req.dry_run:
            with state.lock:
                state.default_review_dir = outcome["review_dir"]
            moved = {e["original_path"] for e in outcome["entries"]}
            state.apply_moved_paths(moved)

        with state.lock:
            current_report = state.active_report
            r_dir = state.default_review_dir
        try:
            batches = list_review_batches(r_dir)
        except Exception:
            batches = []
        return {"move": outcome, "report": current_report, "batches": batches}

    @fastapi_app.post(
        "/api/review/batches", tags=["Review"], dependencies=[Depends(require_csrf)]
    )
    def review_batches(req: ReviewBatchesRequest) -> dict[str, Any]:
        review_dir = (req.review_dir or state.default_review_dir).strip()
        try:
            batches = list_review_batches(review_dir) if review_dir else []
        except Exception:
            batches = []
        return {"review_dir": review_dir, "batches": batches}

    @fastapi_app.post(
        "/api/review/restore", tags=["Review"], dependencies=[Depends(require_csrf)]
    )
    def review_restore(req: ReviewRestoreRequest) -> dict[str, Any]:
        review_dir = (req.review_dir or state.default_review_dir).strip()
        if not review_dir:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Specify a quarantine folder path.",
            )
        try:
            outcome = restore_batch(review_dir, batch_id=req.batch_id, dry_run=req.dry_run)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None

        if not req.dry_run:
            with state.lock:
                state.default_review_dir = outcome["review_dir"]
        try:
            batches = list_review_batches(review_dir)
        except Exception:
            batches = []
        return {"restore": outcome, "batches": batches}

    @fastapi_app.post(
        "/api/review/delete", tags=["Review"], dependencies=[Depends(require_csrf)]
    )
    def review_delete(req: ReviewDeleteRequest) -> dict[str, Any]:
        if not req.confirm:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Explicit confirm=true is required to permanently delete quarantined files.",
            )
        review_dir = (req.review_dir or state.default_review_dir).strip()
        if not review_dir:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Specify a quarantine folder path.",
            )
        try:
            outcome = delete_review_files(review_dir, batch_id=req.batch_id)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None

        try:
            batches = list_review_batches(review_dir)
        except Exception:
            batches = []
        return {"delete": outcome, "batches": batches}

    return fastapi_app


def run_server(
    *,
    default_review_dir: str = "artifacts/review_duplicates",
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False,
    open_browser: bool = True,
) -> None:
    """Start the FastAPI backend with Uvicorn."""
    import uvicorn

    url = f"http://{host}:{port}/"
    print(f"\nDupFinder (Exact Copies, FastAPI) running at: {url}")
    print(f"Interactive OpenAPI docs available at: http://{host}:{port}/docs")
    print("Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    if reload:
        os.environ["DUPFINDER_REVIEW_DIR"] = default_review_dir
        uvicorn.run("dupfinder.api:app", host=host, port=port, reload=True)
    else:
        fastapi_app = create_app(default_review_dir=default_review_dir)
        uvicorn.run(fastapi_app, host=host, port=port)


app = create_app()
