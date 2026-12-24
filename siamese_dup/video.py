"""Optional video keyframe extraction and thumbnail helpers (OpenCV or ffmpeg)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image


def detect_video_backend() -> str | None:
    """Return `'opencv'`, `'ffmpeg'`, or `None` depending on what is installed."""
    try:
        import cv2  # noqa: F401

        return "opencv"
    except ImportError:
        pass
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return "ffmpeg"
    return None


def _extract_with_opencv(
    path: Path,
    num_frames: int,
) -> tuple[list[Image.Image], dict[str, Any]]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = round(frame_count / fps, 2) if (frame_count > 0 and fps > 0) else 0.0

        target_indices: list[int]
        if frame_count > 0:
            step = max(1, frame_count // (num_frames + 1))
            target_indices = [
                min(frame_count - 1, int(round((i + 1) * frame_count / (num_frames + 1))))
                for i in range(num_frames)
            ]
            # Deduplicate indices on very short videos.
            seen: set[int] = set()
            deduped = []
            for idx in target_indices:
                if idx not in seen:
                    seen.add(idx)
                    deduped.append(idx)
            target_indices = deduped or [0]
            _ = step
        else:
            target_indices = [0]

        frames: list[Image.Image] = []
        for idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
        if not frames:
            raise RuntimeError(f"No readable frames in video: {path}")

        return frames, {
            "width": width,
            "height": height,
            "duration": duration,
            "fps": round(fps, 2),
        }
    finally:
        cap.release()


def _probe_video_ffprobe(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,duration:format=duration",
        "-of",
        "json",
        str(path),
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
    import json

    data = json.loads(out)
    streams = data.get("streams") or [{}]
    st = streams[0]
    fmt = data.get("format") or {}
    duration_raw = st.get("duration") or fmt.get("duration") or 0
    return {
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "duration": round(float(duration_raw), 2),
        "fps": 0.0,
    }


def _extract_with_ffmpeg(
    path: Path,
    num_frames: int,
) -> tuple[list[Image.Image], dict[str, Any]]:
    meta = _probe_video_ffprobe(path)
    duration = float(meta.get("duration") or 0.0)
    timestamps = (
        [duration * (i + 1) / (num_frames + 1) for i in range(num_frames)]
        if duration > 0
        else [0.0]
    )

    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="dupfinder_vframe_") as tmp:
        for i, ts in enumerate(timestamps):
            out_jpg = Path(tmp) / f"f_{i}.jpg"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(out_jpg),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if out_jpg.exists():
                with Image.open(out_jpg) as img:
                    frames.append(img.convert("RGB"))
    if not frames:
        raise RuntimeError(f"No readable frames extracted via ffmpeg: {path}")
    return frames, meta


def extract_video_keyframes(
    path: Path,
    *,
    num_frames: int = 6,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Extract uniformly sampled RGB keyframes and metadata from a video file."""
    backend = detect_video_backend()
    if backend == "opencv":
        return _extract_with_opencv(path, max(1, num_frames))
    if backend == "ffmpeg":
        return _extract_with_ffmpeg(path, max(1, num_frames))
    raise RuntimeError(
        "Video scanning requires either `opencv-python-headless` "
        "(`pip install '.[media]'`) or `ffmpeg` installed on PATH."
    )


def extract_video_thumbnail(path: Path) -> Image.Image:
    """Return a single representative RGB frame for video thumbnail preview."""
    frames, _ = extract_video_keyframes(path, num_frames=1)
    return frames[0]
