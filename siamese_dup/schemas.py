"""Pydantic v2 request and response schemas for the DINOv2 FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .config import (
    DEFAULT_DINOV2_MODEL,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_KEEP_STRATEGY,
    DEFAULT_THRESHOLD,
    DINOV2_PATCH_SIZE,
)


class BrowseRequest(BaseModel):
    path: str = ""
    mode: Literal["dir", "file"] = "dir"
    extensions: list[str] = Field(default_factory=list)
    show_hidden: bool = False


class IndexRequest(BaseModel):
    folders: list[str] = Field(..., min_length=1)
    model_name: Literal[
        "dinov2_vits14",
        "dinov2_vits14_reg",
        "dinov2_vitb14",
        "dinov2_vitb14_reg",
    ] = DEFAULT_DINOV2_MODEL
    image_size: int = Field(default=DEFAULT_IMAGE_SIZE, ge=DINOV2_PATCH_SIZE, le=518)
    index_dir: str | None = None
    batch_size: int = Field(default=32, ge=1, le=256)
    recursive: bool = True
    include_videos: bool = False
    video_frames: int = Field(default=6, ge=1, le=24)
    incremental: bool = True
    exclude_dirs: list[str] = Field(default_factory=list)
    device: str = "auto"

    @field_validator("image_size")
    @classmethod
    def check_multiple_of_patch(cls, v: int) -> int:
        if v % DINOV2_PATCH_SIZE != 0:
            raise ValueError(
                f"image_size must be a multiple of {DINOV2_PATCH_SIZE} (e.g., 224, 336, 518)."
            )
        return v


class FindDuplicatesRequest(BaseModel):
    index_dir: str | None = None
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=-1.0, le=1.0)
    top_k: int = Field(default=50, ge=2, le=500)
    keep_strategy: Literal["quality", "sharpest", "oldest", "primary_folder"] = (
        DEFAULT_KEEP_STRATEGY
    )
    primary_folder: str | None = None


class LoadReportRequest(BaseModel):
    report_path: str = Field(..., min_length=1)


class ReviewMoveRequest(BaseModel):
    file_ids: list[str] = Field(..., min_length=1)
    review_dir: str | None = None
    dry_run: bool = False


class ReviewBatchesRequest(BaseModel):
    review_dir: str | None = None


class ReviewRestoreRequest(BaseModel):
    review_dir: str | None = None
    batch_id: str | None = None
    dry_run: bool = False


class ReviewDeleteRequest(BaseModel):
    review_dir: str | None = None
    batch_id: str | None = None
    confirm: bool = Field(..., description="Must be true to permanently delete quarantined files.")


class HealthResponse(BaseModel):
    status: str
    version: str
    framework: str = "fastapi"
    model: str = "dinov2"
    required_python: str
