"""Core unit tests for config, discovery, image loading, review/restore, and CLI."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from siamese_dup.cli import build_parser
from siamese_dup.config import (
    DEFAULT_DINOV2_MODEL,
    REQUIRED_PYTHON_VERSION,
    compute_sha256,
    enforce_python_version,
    format_bytes,
)
from siamese_dup.dinov2 import load_rgb_image, validate_image_size
from siamese_dup.indexer import discover_images
from siamese_dup.review import (
    delete_review_files,
    list_review_batches,
    move_to_review,
    restore_batch,
)


def _make_sample(path: Path, color: tuple[int, int, int] = (40, 120, 220)) -> None:
    img = Image.new("RGB", (128, 128), color)
    ImageDraw.Draw(img).rectangle([16, 16, 96, 96], fill=(240, 210, 60))
    img.save(path)


class CorePackageTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="dinov2_dup_core_"))
        self.dir_a = self.tmp / "a"
        self.dir_b = self.tmp / "b"
        self.review_dir = self.tmp / "review"
        self.dir_a.mkdir()
        self.dir_b.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_python_version_guard(self) -> None:
        enforce_python_version(REQUIRED_PYTHON_VERSION)
        enforce_python_version((3, 12, 3))
        enforce_python_version((3, 13, 0))
        with self.assertRaises(RuntimeError):
            enforce_python_version((3, 11, 9))

    def test_validate_image_size(self) -> None:
        self.assertEqual(validate_image_size(224), 224)
        self.assertEqual(validate_image_size(518), 518)
        with self.assertRaises(ValueError):
            validate_image_size(225)

    def test_discover_dedup_and_exclude(self) -> None:
        sub = self.dir_a / "nested"
        sub.mkdir()
        img_path = sub / "sample.png"
        _make_sample(img_path)
        os.symlink(img_path, self.dir_b / "link.png")
        _make_sample(self.dir_b / "other.jpg", (200, 30, 50))
        (self.dir_a / "notes.txt").write_text("ignore me", encoding="utf-8")

        all_imgs = discover_images([self.dir_a, sub, self.dir_b], recursive=True)
        self.assertEqual(len(all_imgs), 2)

        filtered = discover_images([self.dir_a, self.dir_b], exclude_dirs=[self.dir_b])
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].name, "sample.png")

    def test_load_rgb_transparency(self) -> None:
        rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        ImageDraw.Draw(rgba).ellipse([10, 10, 54, 54], fill=(220, 40, 40, 255))
        p = self.dir_a / "alpha.png"
        rgba.save(p)

        loaded = load_rgb_image(p)
        self.assertEqual(loaded.mode, "RGB")
        self.assertEqual(loaded.getpixel((0, 0)), (255, 255, 255))

    def test_review_move_dry_run_restore_and_conflict(self) -> None:
        f1 = self.dir_a / "keep.png"
        f2 = self.dir_b / "dup.png"
        _make_sample(f1)
        shutil.copy2(f1, f2)
        self.assertEqual(compute_sha256(f1), compute_sha256(f2))

        dry = move_to_review([f2], self.review_dir, dry_run=True)
        self.assertEqual(dry["moved_count"], 1)
        self.assertTrue(f2.exists())
        self.assertFalse(self.review_dir.exists())

        moved = move_to_review([f2], self.review_dir, dry_run=False)
        self.assertEqual(moved["moved_count"], 1)
        self.assertFalse(f2.exists())
        self.assertEqual(list_review_batches(self.review_dir)[0]["status"], "active")

        restored_dry = restore_batch(self.review_dir, dry_run=True)
        self.assertEqual(restored_dry["restored_count"], 1)
        self.assertFalse(f2.exists())

        restored = restore_batch(self.review_dir, dry_run=False)
        self.assertEqual(restored["restored_count"], 1)
        self.assertTrue(f2.exists())
        self.assertEqual(list_review_batches(self.review_dir)[0]["status"], "restored")

        move_to_review([f2], self.review_dir)
        f2.write_bytes(b"replacement")
        conflict = restore_batch(self.review_dir)
        self.assertEqual(conflict["restored_count"], 0)
        self.assertEqual(len(conflict["errors"]), 1)
        self.assertEqual(f2.read_bytes(), b"replacement")

        # Permanent delete marks batch deleted and removes quarantined copy.
        deleted = delete_review_files(self.review_dir)
        self.assertEqual(deleted["deleted_count"], 1)
        self.assertEqual(list_review_batches(self.review_dir)[0]["status"], "deleted")

    def test_cli_parser_dinov2(self) -> None:
        self.assertEqual(format_bytes(1536), "1.5 KB")
        parser = build_parser()
        args = parser.parse_args(
            [
                "index",
                "/tmp/imgs",
                "--model",
                "dinov2_vits14_reg",
                "--image-size",
                "336",
                "--include-videos",
                "--no-incremental",
            ]
        )
        self.assertEqual(args.command, "index")
        self.assertEqual(args.model, "dinov2_vits14_reg")
        self.assertTrue(args.include_videos)
        self.assertTrue(args.no_incremental)

        args_default = parser.parse_args(["index", "/tmp/imgs"])
        self.assertEqual(args_default.model, DEFAULT_DINOV2_MODEL)

        args_find = parser.parse_args(
            ["find-duplicates", "--threshold", "0.92", "--keep-strategy", "sharpest"]
        )
        self.assertAlmostEqual(args_find.threshold, 0.92)
        self.assertEqual(args_find.keep_strategy, "sharpest")

        args_del = parser.parse_args(["empty-quarantine", "--review-dir", "/tmp/q", "--yes"])
        self.assertEqual(args_del.command, "empty-quarantine")
        self.assertTrue(args_del.yes)


if __name__ == "__main__":
    unittest.main()
