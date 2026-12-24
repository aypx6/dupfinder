# DupFinder

Fast, lightweight duplicate image and video finder backed by **FastAPI**, a modern zero-build **web UI** (dark/light themes), and a **CLI**.

Never relies on filenames or titles. Matches **100% exact file bytes (`SHA-256`)** and **100% exact decoded pixels** by default — with an **opt-in perceptual mode (`pHash` / `dHash`)** when you also want to catch resized or lossy-compressed copies.

## How It Works (Flowchart)

```mermaid
flowchart TD
    A["Input Folders (Web UI or CLI)"] --> B["Discover Media Files"]
    B --> B1["Deduplicate overlapping paths and symlinks"]
    B1 --> C0["SQLite Cache Lookup (path, size, mtime_ns)"]
    C0 --> C["Stage 1: Exact File Bytes (size -> blake2b -> SHA-256)"]
    C --> D["Stage 2: Exact Decoded Pixels / Video Frames (default ON)"]
    D --> D1["Images: header dimensions -> RGBA SHA-256 after EXIF transpose"]
    D --> D2["Videos (if ffmpeg/OpenCV): decoded frame stream SHA-256"]
    D1 --> E{"Opt-in: Find Similar (--similar)?"}
    D2 --> E
    E -->|"No (default)"| F["Detect Hardlinks & Apply Keep Strategy"]
    E -->|"Yes"| E1["Stage 3: Pure-Python pHash/dHash & Video Keyframes"]
    E1 --> F
    F --> F1["shortest_path / oldest / smallest_size / most_metadata / primary_folder"]
    F1 --> G["Review Duplicate Groups"]
    G --> H1["Modern Web UI (Folder Diff, Compare, ETA & Cancel)"]
    G --> H2["Export JSON / CSV Report"]
    G --> H3["Dry-Run Preview"]
    H1 --> I["Move Extra Copies to Quarantine (manifest.json)"]
    H3 --> I
    I --> J1["Restore Batch (non-overwriting)"]
    I --> J2["Permanent Delete (confirm required)"]
```

## Features
- **Exact file bytes (default ON)** — 3-stage pipeline (`byte size → partial blake2b → streaming SHA-256`) across images and videos, completely ignoring filenames/titles
- **Exact decoded pixels & frames (default ON)** — matches identical rendered images even across renamed files, different EXIF/comments, EXIF-only rotation, RGB vs opaque RGBA, and lossless formats (PNG ↔ BMP ↔ TIFF ↔ lossless WebP). Compares decoded video frames when `ffmpeg` or `opencv-python-headless` is installed
- **Opt-in similar / near-duplicate mode (OFF by default)** — pure-Python `pHash` + `dHash` (adjustable Hamming threshold `0–16`, default `6`) catches resized or lossy-compressed copies (e.g., WhatsApp JPEGs), plus 5-keyframe video comparison when `ffmpeg` or OpenCV is available
- **Persistent SQLite scan cache** — built-in `sqlite3` cache keyed by `(path, size, mtime_ns)` for fast repeat scans of large libraries (`--no-cache` / **Advanced** toggle to disable)
- **Hardlink & symlink safety** — deduplicates symlinks and detects shared hardlink inodes so linked siblings accurately count as **`0 B`** freed
- **Cross-folder scanning & diff** — pools multiple folders with exclusions and non-recursive mode; filter **Cross-folder only** or **`In: <folder>`** with one-click **`Mark dupes in <folder>`**
- **5 auto-keep strategies** — `shortest_path`, `oldest`, `smallest_size`, `most_metadata`, or `primary_folder` (instant re-ranking via `/api/rerank` without re-scanning)
- **Modern web UI** — dark/light themes, bento KPIs, live progress bar with **ETA & Cancel**, side-by-side compare with winner-highlighted metadata diff (size, EXIF count, path length, date, format, inode status), keyboard shortcuts (`←/→`, `Space`, `C`, `Z`, `Esc`), dry-run previews, reversible quarantine (`manifest.json`), restore, and confirmed permanent delete
- **Optional HEIC/AVIF & video frame support** — install `pip install -e ".[media]"` or `ffmpeg` for HEIC/AVIF images, video thumbnails, decoded video frame hashing, and video keyframe similarity

## Folder Structure

```text
dupfinder/
├── .github/workflows/ci.yml   # GitHub Actions CI (Python 3.12/3.13 + JS check)
├── pyproject.toml
├── requirements.txt
├── README.md
├── dupfinder/
│   ├── __init__.py            # Version & Python >=3.12 check
│   ├── __main__.py            # `python -m dupfinder` entry point
│   ├── config.py              # Extensions, keep strategies, SHA-256 helper
│   ├── cache.py               # Persistent SQLite scan cache
│   ├── perceptual.py          # Opt-in pure-Python dHash / pHash & video frame distance
│   ├── scanner.py             # Byte, exact pixel, hardlink & opt-in similar scanner + exports
│   ├── video.py               # Optional OpenCV / ffmpeg thumbnails, frame hash & keyframes
│   ├── review.py              # Reversible quarantine, restore & permanent delete
│   ├── schemas.py             # Pydantic v2 models
│   ├── api.py                 # FastAPI backend (`dupfinder.api:app`), `/docs`
│   ├── cli.py                 # CLI: scan, restore, empty-quarantine, serve
│   └── static/
│       └── index.html         # Modern zero-build web UI (dark/light themes)
└── tests/
    ├── test_core.py
    └── test_api.py
```

## Requirements
- **Python 3.12+**
- **Git** (optional, to clone the repository)
- *(Optional)* `ffmpeg` or `pip install -e ".[media]"` (`opencv-python-headless` + `pillow-heif`) for HEIC/AVIF previews, video thumbnails, decoded video frame hashing, and video keyframe similarity. Byte-exact video deduplication works **without** these extras.

---

## Installation & Setup (Linux / macOS / Windows)

### Linux (Ubuntu / Debian / Fedora / Arch)

```bash
# 1. Clone the repository
git clone https://github.com/aypx6/dupfinder.git
cd dupfinder

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Optional: HEIC/AVIF + video thumbnails, frame hashing & keyframe similarity
pip install -e ".[media]"
# (Ubuntu/Debian ffmpeg alternative: sudo apt install ffmpeg)

# 4. Launch the FastAPI backend & Web UI
python -m dupfinder serve --port 8000
```

### macOS (Apple Silicon & Intel)

```bash
# 1. Ensure Python 3.12+ is installed (via Homebrew if needed)
brew install python@3.12

# 2. Clone the repository
git clone https://github.com/aypx6/dupfinder.git
cd dupfinder

# 3. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 4. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Optional: HEIC/AVIF + video thumbnails, frame hashing & keyframe similarity
pip install -e ".[media]"
# (Homebrew ffmpeg alternative: brew install ffmpeg)

# 5. Launch the FastAPI backend & Web UI
python -m dupfinder serve --port 8000
```

### Windows (PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/aypx6/dupfinder.git
cd dupfinder

# 2. Create and activate a virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run once for the current session:
# Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Optional: HEIC/AVIF + video thumbnails, frame hashing & keyframe similarity
pip install -e ".[media]"
# (Winget ffmpeg alternative: winget install Gyan.FFmpeg)

# 4. Launch the FastAPI backend & Web UI
python -m dupfinder serve --port 8000
```

### Windows (Command Prompt / `cmd.exe`)

```bat
:: 1. Clone the repository
git clone https://github.com/aypx6/dupfinder.git
cd dupfinder

:: 2. Create and activate a virtual environment
py -3.12 -m venv .venv
.venv\Scripts\activate.bat

:: 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

:: Optional: HEIC/AVIF + video thumbnails, frame hashing & keyframe similarity
pip install -e ".[media]"

:: 4. Launch the FastAPI backend & Web UI
python -m dupfinder serve --port 8000
```

Once running, open:
- **Web UI:** `http://127.0.0.1:8000/`
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`

You can also start the server directly with Uvicorn (development auto-reload):

```bash
uvicorn dupfinder.api:app --host 127.0.0.1 --port 8000 --reload
```

---

## CLI Usage

**Linux / macOS:**

```bash
# Scan multiple folders for exact byte & exact pixel duplicates (report-only)
python -m dupfinder scan ~/Pictures ~/Downloads

# Byte-exact only (skip decoded pixel/frame pass)
python -m dupfinder scan ~/Pictures --bytes-only

# Opt-in similar mode (pHash/dHash), keep smallest copy, export reports
python -m dupfinder scan ~/Pictures ~/Downloads \
  --similar \
  --max-hamming 6 \
  --keep-strategy smallest_size \
  --export-json report.json \
  --export-csv report.csv

# Disable SQLite cache or pick a custom cache file
python -m dupfinder scan ~/Pictures --no-cache
python -m dupfinder scan ~/Pictures --cache-path ~/dupfinder_cache.sqlite3

# Preview & move extra copies to a reversible quarantine folder
python -m dupfinder scan ~/Pictures --review-dir ~/dup_review --dry-run
python -m dupfinder scan ~/Pictures --review-dir ~/dup_review

# Restore or permanently delete quarantined files
python -m dupfinder restore --review-dir ~/dup_review
python -m dupfinder empty-quarantine --review-dir ~/dup_review --yes
```

**Windows (PowerShell):**

```powershell
# Scan multiple folders for exact byte & exact pixel duplicates (report-only)
python -m dupfinder scan "$env:USERPROFILE\Pictures" "$env:USERPROFILE\Downloads"

# Opt-in similar mode (pHash/dHash), keep smallest copy, export reports
python -m dupfinder scan "$env:USERPROFILE\Pictures" "$env:USERPROFILE\Downloads" `
  --similar `
  --max-hamming 6 `
  --keep-strategy smallest_size `
  --export-json report.json `
  --export-csv report.csv

# Preview & move extra copies to a reversible quarantine folder
python -m dupfinder scan "$env:USERPROFILE\Pictures" --review-dir "$env:USERPROFILE\dup_review" --dry-run
python -m dupfinder scan "$env:USERPROFILE\Pictures" --review-dir "$env:USERPROFILE\dup_review"

# Restore or permanently delete quarantined files
python -m dupfinder restore --review-dir "$env:USERPROFILE\dup_review"
python -m dupfinder empty-quarantine --review-dir "$env:USERPROFILE\dup_review" --yes
```

---

## Running Tests

```bash
# Linux / macOS / Windows (inside activated .venv)
pip install -e ".[dev]"
python -m unittest discover -s tests -v
```

---

## REST API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check + version + mode (`exact_bytes_and_pixels`) |
| `GET` | `/api/status` | Installed deps, cache path, keep strategies, active report, jobs, batches |
| `GET` | `/api/jobs` / `/api/jobs/{id}` | Poll background scan jobs (includes progress, elapsed time, and `eta_seconds`) |
| `POST` | `/api/jobs/{id}/cancel` | Cancel a running scan job |
| `GET` | `/api/image?id=...&thumb=1` | Serve opaque-ID image or video thumbnail |
| `POST` | `/api/browse` | Safe directory & file browser |
| `POST` | `/api/scan` | Start scan (`match_pixels`, `include_similar`, `max_hamming`, `use_cache`; `202 Accepted`) |
| `POST` | `/api/rerank` | Re-rank recommended keep copy without re-scanning |
| `POST` | `/api/load-report` | Load an exported JSON report |
| `POST` | `/api/review/move` | Preview or move selected copies to quarantine |
| `POST` | `/api/review/batches` | List quarantine batches from `manifest.json` |
| `POST` | `/api/review/restore` | Preview or restore a batch safely |
| `POST` | `/api/review/delete` | Permanently delete quarantined files (`confirm: true`) |
