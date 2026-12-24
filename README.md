# DupFinder

Fast, lightweight **exact duplicate** image and video finder backed by **FastAPI** and a minimalist sidebar web UI.

Uses a 2-stage exact pipeline (**byte size pre-filter → partial blake2b hash → full streaming SHA-256**) so it finds **only 100% byte-for-byte identical copies** — no ML models, no PyTorch, no FAISS, and zero false positives.

## Features
- **Exact copies only** — guaranteed byte-for-byte match via SHA-256 across both images and videos
- **Blazing fast** — unique file sizes are skipped immediately without reading file contents
- **Multi-folder scanning** — deduplicates overlapping folders and symlinks automatically; supports exclusions & non-recursive mode
- **Optional HEIC/AVIF & video previews** — exact video matching works with zero extra packages; install `pip install -e ".[media]"` (or `ffmpeg`) for video thumbnails and HEIC/AVIF previews
- **Smart Auto-Keep rules** — `shortest_path`, `oldest` (EXIF capture / mtime), or `primary_folder` (instant re-ranking without re-scanning)
- **Minimalist web UI** — cancel running scans, side-by-side compare with metadata diff, keyboard shortcuts (`←/→`, `Space`, `C`, `Z`, `Esc`), dry-run preview, reversible quarantine (`manifest.json`), restore, and confirmed permanent delete

## Folder Structure

```text
Duplicate-Image-Finder/
├── pyproject.toml
├── requirements.txt
├── README.md
├── siamese_dup/
│   ├── __init__.py       # Version & Python >=3.12 check
│   ├── __main__.py       # `python3 -m siamese_dup` entry point
│   ├── config.py         # Extensions, keep strategies, SHA-256 helper
│   ├── scanner.py        # Fast exact-copy scanner & JSON/CSV export
│   ├── video.py          # Optional video thumbnail helper (OpenCV / ffmpeg)
│   ├── review.py         # Reversible quarantine, restore & permanent delete
│   ├── schemas.py        # Pydantic v2 models
│   ├── api.py            # FastAPI backend (`siamese_dup.api:app`), `/docs`
│   ├── cli.py            # CLI: scan, restore, empty-quarantine, serve
│   └── static/
│       └── index.html    # Minimalist single-workspace web UI
└── tests/
    ├── test_core.py
    └── test_api.py
```

## Quick Start

```bash
cd /home/aypx/Projects/Duplicate-Image-Finder
source .venv/bin/activate

# Install minimal dependencies (no PyTorch/FAISS needed!)
pip install -r requirements.txt

# Start the FastAPI backend & minimalist web UI
python3 -m siamese_dup serve --port 8000

# Or with Uvicorn auto-reload
uvicorn siamese_dup.api:app --host 127.0.0.1 --port 8000 --reload
```

- **Web UI:** `http://127.0.0.1:8000/`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

> Requires **Python 3.12+**.

## CLI Usage

```bash
# Scan folders for exact duplicate images & videos (report-only)
python3 -m siamese_dup scan /path/to/folder1 /path/to/folder2

# Images only, prefer keeping oldest capture date, export reports
python3 -m siamese_dup scan ~/Pictures \
  --images-only \
  --keep-strategy oldest \
  --export-json report.json \
  --export-csv report.csv

# Preview & move extra copies to a reversible quarantine folder
python3 -m siamese_dup scan ~/Pictures --review-dir ~/dup_review --dry-run
python3 -m siamese_dup scan ~/Pictures --review-dir ~/dup_review

# Restore or permanently delete quarantined files
python3 -m siamese_dup restore --review-dir ~/dup_review
python3 -m siamese_dup empty-quarantine --review-dir ~/dup_review --yes
```

## REST API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check + version + mode (`exact_sha256`) |
| `GET` | `/api/status` | Installed deps, keep strategies, active report, jobs, batches |
| `GET` | `/api/jobs` / `/api/jobs/{id}` | Poll background scan jobs |
| `POST` | `/api/jobs/{id}/cancel` | Cancel a running scan job |
| `GET` | `/api/image?id=...&thumb=1` | Serve opaque-ID image or video thumbnail |
| `POST` | `/api/browse` | Safe directory & file browser |
| `POST` | `/api/scan` | Start exact SHA-256 scan (`202 Accepted`) |
| `POST` | `/api/rerank` | Re-rank recommended keep copy without re-scanning |
| `POST` | `/api/load-report` | Load an exported JSON report |
| `POST` | `/api/review/move` | Preview or move selected copies to quarantine |
| `POST` | `/api/review/batches` | List quarantine batches from `manifest.json` |
| `POST` | `/api/review/restore` | Preview or restore a batch safely |
| `POST` | `/api/review/delete` | Permanently delete quarantined files (`confirm: true`) |
