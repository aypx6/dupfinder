# DINOv2 Duplicate Image Finder (FastAPI)

Zero-training duplicate and near-duplicate image finder powered by pretrained **Meta AI DINOv2** (`dinov2_vits14` / `dinov2_vitb14`), **FAISS `IndexFlatIP`**, and a **FastAPI + Uvicorn** backend with a built-in side-by-side web UI.

## Why DINOv2 (instead of custom Siamese / MobileNet / ResNet18)?
- **No training required** — official Meta AI weights load automatically via `torch.hub` (`facebookresearch/dinov2`) and cache locally.
- **Stronger near-duplicate recall** — handles crops, resizes, JPEG compression, brightness/lighting/color shifts, slight rotations, screenshots, and burst photos out of the box.
- **Fast on CPU & GPU** — `dinov2_vits14` (22M params, 384-d) is lightweight and works well with `224×224` input on CPU or `518×518` on GPU; `dinov2_vitb14` (86M params, 768-d) is selectable for higher capacity.

## Folder Structure

```text
Duplicate-Image-Finder/
├── pyproject.toml
├── requirements.txt
├── README.md
├── siamese_dup/
│   ├── __init__.py       # Version & Python >=3.12 check
│   ├── __main__.py       # `python3 -m siamese_dup` entry point
│   ├── config.py         # DINOv2 model registry, defaults, SHA-256, device resolver
│   ├── dinov2.py         # Pretrained DINOv2 encoder (torch.hub) + EXIF/alpha loader
│   ├── indexer.py        # Multi-folder discovery, FAISS IndexFlatIP, cosine clustering
│   ├── review.py         # Safe move-to-review folder + manifest.json + non-overwriting restore
│   ├── schemas.py        # Pydantic v2 request/response models
│   ├── api.py            # FastAPI backend (`siamese_dup.api:app`), OpenAPI `/docs`
│   ├── cli.py            # CLI: index, find-duplicates, restore, serve
│   └── static/
│       └── index.html    # 4-tab web UI served by FastAPI
└── tests/
    ├── test_core.py
    ├── test_api.py
    └── test_pipeline.py
```

## Quick Start

```bash
cd /home/aypx/Projects/Duplicate-Image-Finder
source .venv/bin/activate

# Start the FastAPI backend & web UI
python3 -m siamese_dup serve --port 8000

# Or run directly with Uvicorn (auto-reload)
uvicorn siamese_dup.api:app --host 127.0.0.1 --port 8000 --reload
```

- **Web UI:** `http://127.0.0.1:8000/`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

> **Note:** `siamese_dup` requires **Python 3.12+**.

## CLI Usage

```bash
# 1. Encode folders with pretrained DINOv2 -> FAISS IndexFlatIP
python3 -m siamese_dup index /path/to/folder1 /path/to/folder2 \
  --model dinov2_vits14 \
  --image-size 224 \
  --index-dir artifacts/faiss_index

# 2. Cluster near-duplicates (report only by default)
python3 -m siamese_dup find-duplicates \
  --index-dir artifacts/faiss_index \
  --threshold 0.90 \
  --export-json artifacts/report.json \
  --export-csv artifacts/report.csv

# 3. Preview moving duplicates to a review folder
python3 -m siamese_dup find-duplicates \
  --index-dir artifacts/faiss_index \
  --threshold 0.90 \
  --review-dir ~/duplicate_review \
  --dry-run

# 4. Move duplicates safely & restore anytime
python3 -m siamese_dup find-duplicates \
  --index-dir artifacts/faiss_index \
  --threshold 0.90 \
  --review-dir ~/duplicate_review

python3 -m siamese_dup restore --review-dir ~/duplicate_review
```

## REST API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check + version + model (`dinov2`) |
| `GET` | `/api/status` | Hardware, deps, model registry, active report, jobs, batches |
| `GET` | `/api/jobs` / `/api/jobs/{id}` | Poll background DINOv2 indexing jobs |
| `GET` | `/api/image?id=...&thumb=1` | Serve opaque-ID thumbnail or full-res image |
| `POST` | `/api/browse` | Safe directory & file browser |
| `POST` | `/api/index` | Start background DINOv2 → FAISS indexing (`202 Accepted`) |
| `POST` | `/api/find-duplicates` | Query FAISS index above cosine threshold |
| `POST` | `/api/load-report` | Load an exported JSON report |
| `POST` | `/api/review/move` | Preview or move selected duplicates to review folder |
| `POST` | `/api/review/batches` | List review batches from `manifest.json` |
| `POST` | `/api/review/restore` | Preview or restore a batch safely |

All `POST` routes require `X-DupFinder-Token` (injected automatically by the UI on `GET /`).
