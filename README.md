# DupFinder

Fast, lightweight **exact duplicate** image and video finder backed by **FastAPI** and a minimalist sidebar web UI.

Uses a 3-stage exact pipeline (**byte size pre-filter → partial `blake2b` hash → full streaming SHA-256**) so it finds **only 100% byte-for-byte identical copies** — no ML models, no PyTorch, no FAISS, and zero false positives.

## How It Works (Flowchart)

```mermaid
flowchart TD
    A["Input Folders (Web UI or CLI)"] --> B["Discover Media Files"]
    B --> B1["Deduplicate overlapping paths and symlinks"]
    B1 --> C["Stage 1: Group by Exact Byte Size"]
    C -->|"Unique size"| X1["Skip (cannot be duplicate)"]
    C -->|"2+ files share size"| D["Stage 2: Partial blake2b Hash (64 KiB head + tail)"]
    D -->|"No match"| X2["Skip (content differs)"]
    D -->|"Hash match"| E["Stage 3: Full Streaming SHA-256"]
    E -->|"No match"| X3["Skip (content differs)"]
    E -->|"Identical SHA-256"| F["Read Metadata & Apply Keep Rule"]
    F --> F1["shortest_path / oldest / primary_folder"]
    F1 --> G["Review Exact Copy Groups"]
    G --> H1["Minimalist Web UI (Compare & Shortcuts)"]
    G --> H2["Export JSON / CSV Report"]
    G --> H3["Dry-Run Preview"]
    H1 --> I["Move Extra Copies to Quarantine (manifest.json)"]
    H3 --> I
    I --> J1["Restore Batch (non-overwriting)"]
    I --> J2["Permanent Delete (confirm required)"]
```

## Features
- **Exact copies only** — guaranteed byte-for-byte match via SHA-256 across both images and videos
- **Blazing fast** — unique file sizes are skipped immediately without reading file contents
- **Multi-folder scanning** — deduplicates overlapping folders and symlinks automatically; supports exclusions & non-recursive mode
- **Optional HEIC/AVIF & video previews** — exact video matching works with zero extra packages; install `pip install -e ".[media]"` (or `ffmpeg`) for video thumbnails and HEIC/AVIF previews
- **Smart Auto-Keep rules** — `shortest_path`, `oldest` (EXIF capture / mtime), or `primary_folder` (instant re-ranking without re-scanning)
- **Minimalist web UI** — cancel running scans, side-by-side compare with metadata diff, keyboard shortcuts (`←/→`, `Space`, `C`, `Z`, `Esc`), dry-run preview, reversible quarantine (`manifest.json`), restore, and confirmed permanent delete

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
│   ├── scanner.py             # Fast exact-copy scanner & JSON/CSV export
│   ├── video.py               # Optional video thumbnail helper (OpenCV / ffmpeg)
│   ├── review.py              # Reversible quarantine, restore & permanent delete
│   ├── schemas.py             # Pydantic v2 models
│   ├── api.py                 # FastAPI backend (`dupfinder.api:app`), `/docs`
│   ├── cli.py                 # CLI: scan, restore, empty-quarantine, serve
│   └── static/
│       └── index.html         # Minimalist single-workspace web UI
└── tests/
    ├── test_core.py
    └── test_api.py
```

## Requirements
- **Python 3.12+**
- **Git** (optional, to clone the repository)
- *(Optional)* `ffmpeg` or `pip install -e ".[media]"` (`opencv-python-headless` + `pillow-heif`) for video thumbnails and HEIC/AVIF image previews. Exact byte-for-byte video deduplication works **without** these extras.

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

# Optional: HEIC/AVIF + video thumbnail previews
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

# Optional: HEIC/AVIF + video thumbnail previews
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

# Optional: HEIC/AVIF + video thumbnail previews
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

:: Optional: HEIC/AVIF + video thumbnail previews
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
# Scan multiple folders for exact duplicate images & videos (report-only)
python -m dupfinder scan ~/Pictures ~/Downloads

# Images only, prefer keeping oldest capture date, export reports
python -m dupfinder scan ~/Pictures \
  --images-only \
  --keep-strategy oldest \
  --export-json report.json \
  --export-csv report.csv

# Preview & move extra copies to a reversible quarantine folder
python -m dupfinder scan ~/Pictures --review-dir ~/dup_review --dry-run
python -m dupfinder scan ~/Pictures --review-dir ~/dup_review

# Restore or permanently delete quarantined files
python -m dupfinder restore --review-dir ~/dup_review
python -m dupfinder empty-quarantine --review-dir ~/dup_review --yes
```

**Windows (PowerShell):**

```powershell
# Scan multiple folders (report-only)
python -m dupfinder scan "$env:USERPROFILE\Pictures" "$env:USERPROFILE\Downloads"

# Images only, prefer keeping oldest capture date, export reports
python -m dupfinder scan "$env:USERPROFILE\Pictures" `
  --images-only `
  --keep-strategy oldest `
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
