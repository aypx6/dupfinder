# DINOv2 Duplicate Image & Video Finder (FastAPI)

Zero-training duplicate and near-duplicate media finder powered by pretrained **Meta AI DINOv2**, **FAISS `IndexFlatIP`**, and a **FastAPI + Uvicorn** backend with a minimalist single-workspace web UI.

## Key Features
- **Pretrained DINOv2 variants** (`dinov2_vits14`, `dinov2_vits14_reg`, `dinov2_vitb14`, `dinov2_vitb14_reg`) via `torch.hub` — no custom training needed
- **Incremental indexing** — caches `(path, size, mtime_ns)` in `metadata.json` so re-scans only encode new/modified files and prune deleted ones
- **SHA-256 fast pre-pass** — skips redundant DINOv2 inference on byte-identical copies
- **Smart Auto-Keep strategies** — `quality` (resolution + sharpness + size), `sharpest` (Laplacian variance), `oldest` (EXIF capture date), or `primary_folder`
- **Optional HEIC/AVIF & Video support** — install `pip install -e ".[media]"` (`pillow-heif` + `opencv-python-headless`) or ensure `ffmpeg` is on `PATH`
- **Minimalist web UI** — sidebar + canvas layout, live threshold slider, side-by-side metadata diff comparator, keyboard shortcuts (`←/→`, `Space`, `C`, `Z`, `Esc`), cancel running scans, dry-run previews, reversible quarantine, and confirmed permanent delete

## Folder Structure

```text
Duplicate-Image-Finder/
├── pyproject.toml
├── requirements.txt
├── README.md
├── siamese_dup/
│   ├── __init__.py       # Version & Python >=3.12 check
│   ├── __main__.py       # `python3 -m siamese_dup` entry point
│   ├── config.py         # DINOv2 registry, extensions, keep strategies, device helper
│   ├── dinov2.py         # Pretrained DINOv2 encoder + HEIC/EXIF/alpha loader
│   ├── video.py          # Optional video keyframe & thumbnail extractor (OpenCV / ffmpeg)
│   ├── indexer.py        # Incremental + SHA-256 pre-pass indexing, FAISS IndexFlatIP, clustering
│   ├── review.py         # Reversible quarantine, manifest.json, restore & permanent delete
│   ├── schemas.py        # Pydantic v2 request/response models
│   ├── api.py            # FastAPI backend (`siamese_dup.api:app`), OpenAPI `/docs`
│   ├── cli.py            # CLI: index, find-duplicates, restore, empty-quarantine, serve
│   └── static/
│       └── index.html    # Minimalist sidebar + canvas web UI
└── tests/
    ├── test_core.py
    ├── test_api.py
    └── test_pipeline.py
```

## Quick Start

```bash
cd /home/aypx/Projects/Duplicate-Image-Finder
source .venv/bin/activate

# Optional: enable HEIC/AVIF + video scanning
pip install -e ".[media]"

# Start the FastAPI backend & web UI
python3 -m siamese_dup serve --port 8000

# Or run directly with Uvicorn (auto-reload)
uvicorn siamese_dup.api:app --host 127.0.0.1 --port 8000 --reload
```

- **Web UI:** `http://127.0.0.1:8000/`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

> Requires **Python 3.12+**.

## CLI Usage

```bash
# Index folders (incremental + SHA-256 pre-pass enabled by default)
python3 -m siamese_dup index /path/to/folder1 /path/to/folder2 \
  --model dinov2_vits14_reg \
  --image-size 224 \
  --include-videos \
  --index-dir artifacts/faiss_index

# Cluster duplicates with a chosen keep rule
python3 -m siamese_dup find-duplicates \
  --index-dir artifacts/faiss_index \
  --threshold 0.90 \
  --keep-strategy sharpest \
  --export-json artifacts/report.json \
  --export-csv artifacts/report.csv

# Preview / move duplicates to quarantine, restore, or permanently delete
python3 -m siamese_dup find-duplicates --index-dir artifacts/faiss_index --review-dir ~/dup_review --dry-run
python3 -m siamese_dup find-duplicates --index-dir artifacts/faiss_index --review-dir ~/dup_review
python3 -m siamese_dup restore --review-dir ~/dup_review
python3 -m siamese_dup empty-quarantine --review-dir ~/dup_review --yes
```

## REST API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check + version + model (`dinov2`) |
| `GET` | `/api/status` | Hardware, deps (incl. HEIC/video), models, keep strategies, jobs, batches |
| `GET` | `/api/jobs` / `/api/jobs/{id}` | Poll background indexing jobs |
| `POST` | `/api/jobs/{id}/cancel` | Request cooperative cancellation of a running scan |
| `GET` | `/api/image?id=...&thumb=1` | Serve opaque-ID image or video-frame thumbnail |
| `POST` | `/api/browse` | Safe directory & file browser |
| `POST` | `/api/index` | Start background incremental DINOv2 → FAISS indexing |
| `POST` | `/api/find-duplicates` | Query FAISS index with threshold + keep strategy |
| `POST` | `/api/load-report` | Load an exported JSON report |
| `POST` | `/api/review/move` | Preview or move selected duplicates to quarantine |
| `POST` | `/api/review/batches` | List quarantine batches from `manifest.json` |
| `POST` | `/api/review/restore` | Preview or restore a batch safely |
| `POST` | `/api/review/delete` | Permanently delete quarantined files (`confirm: true` required) |
