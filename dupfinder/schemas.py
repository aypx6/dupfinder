"""Pydantic v2 request and response schemas for the Exact Duplicate Finder FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .config import DEFAULT_KEEP_STRATEGY, DEFAULT_MAX_HAMMING

KeepStrategyLiteral = Literal[
    "shortest_path",
    "oldest",
    "primary_folder",
    "smallest_size",
    "most_metadata",
]


class BrowseRequest(BaseModel):
    path: str = ""
    mode: Literal["dir", "file"] = "dir"
    extensions: list[str] = Field(default_factory=list)
    show_hidden: bool = False


class ScanRequest(BaseModel):
    folders: list[str] = Field(..., min_length=1)
    recursive: bool = True
    include_videos: bool = True
    match_pixels: bool = True
    include_similar: bool = False
    max_hamming: int = Field(default=DEFAULT_MAX_HAMMING, ge=0, le=20)
    use_cache: bool = True
    exclude_dirs: list[str] = Field(default_factory=list)
    keep_strategy: KeepStrategyLiteral = DEFAULT_KEEP_STRATEGY
    primary_folder: str | None = None


class RerankRequest(BaseModel):
    keep_strategy: KeepStrategyLiteral = DEFAULT_KEEP_STRATEGY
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
    mode: str = "exact_bytes_and_pixels"
    required_python: str
