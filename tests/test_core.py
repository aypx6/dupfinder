"""Core unit tests for exact SHA-256 duplicate scanning, keep ranking, review, and CLI."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, PngImagePlugin

from dupfinder.cli import build_parser
from dupfinder.config import REQUIRED_PYTHON_VERSION, compute_sha256, enforce_python_version, format_bytes
from dupfinder.review import delete_review_files, list_review_batches, move_to_review, restore_batch
from dupfinder.scanner import (
    ScanCancelledError,
    apply_keep_strategy,
    compute_image_pixel_hash,
    discover_media,
    export_report_csv,
    export_report_json,
    scan_exact_duplicates,
)


def _make_img(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> None:
    img = Image.new("RGB", size, color)
    ImageDraw.Draw(img).rectangle([16, 16, size[0] - 16, size[1] - 16], fill=(240, 210, 60))
    img.save(path)


class ExactDupCoreTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="dupfinder_exact_"))
        self.dir_a = self.tmp / "a"
        self.dir_b = self.tmp / "primary"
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

    def test_exact_only_ignores_resized_similar_photo(self) -> None:
        orig = self.dir_a / "photo.png"
        exact_copy = self.dir_b / "photo_copy.png"
        resized_similar = self.dir_b / "photo_resized.png"
        _make_img(orig, (40, 120, 220), (200, 200))
        shutil.copy2(orig, exact_copy)
        # Visually almost identical, but different bytes/dimensions -> MUST NOT match.
        _make_img(resized_similar, (40, 120, 220), (160, 160))

        report = scan_exact_duplicates([self.dir_a, self.dir_b])
        self.assertEqual(report["summary"]["total_scanned"], 3)
        self.assertEqual(report["summary"]["total_groups"], 1)
        grp = report["groups"][0]
        self.assertEqual({i["name"] for i in grp["items"]}, {"photo.png", "photo_copy.png"})
        self.assertEqual(grp["sha256"], compute_sha256(orig))

        # Rerank to primary_folder -> keeps exact_copy.
        apply_keep_strategy(report, keep_strategy="primary_folder", primary_folder=str(self.dir_b))
        self.assertEqual(Path(grp["recommended_keep_path"]).name, "photo_copy.png")

    def test_exact_video_duplicates_and_symlink_dedup(self) -> None:
        v1 = self.dir_a / "clip.mp4"
        v2 = self.dir_b / "clip_dup.mp4"
        payload = b"\x00\x00\x00\x18ftypmp42" + b"video-data" * 5000
        v1.write_bytes(payload)
        v2.write_bytes(payload)
        os.symlink(v1, self.dir_b / "clip_link.mp4")

        _, found = discover_media([self.dir_a, self.dir_b], include_videos=True)
        self.assertEqual(len(found), 2)

        report = scan_exact_duplicates([self.dir_a, self.dir_b], include_videos=True)
        self.assertEqual(report["summary"]["total_groups"], 1)
        self.assertEqual(report["summary"]["video_groups"], 1)

        img_only = scan_exact_duplicates([self.dir_a, self.dir_b], include_videos=False)
        self.assertEqual(img_only["summary"]["total_groups"], 0)

    def test_partial_hash_rejects_same_size_different_bytes(self) -> None:
        f1 = self.dir_a / "same_size_1.jpg"
        f2 = self.dir_b / "same_size_2.jpg"
        f1.write_bytes(b"A" * 200_000)
        f2.write_bytes(b"A" * 100_000 + b"B" + b"A" * 99_999)
        # Same size AND identical 64 KiB head/tail -> full SHA-256 must still catch mismatch!
        report = scan_exact_duplicates([self.dir_a, self.dir_b])
        self.assertEqual(report["summary"]["total_groups"], 0)

    def test_cancel_and_exports(self) -> None:
        _make_img(self.dir_a / "x.png", (10, 20, 30))
        shutil.copy2(self.dir_a / "x.png", self.dir_b / "x2.png")

        ev = threading.Event()
        ev.set()
        with self.assertRaises(ScanCancelledError):
            scan_exact_duplicates([self.dir_a, self.dir_b], cancel_event=ev)

        rep = scan_exact_duplicates([self.dir_a, self.dir_b])
        self.assertTrue(export_report_json(rep, self.tmp / "rep.json").exists())
        self.assertTrue(export_report_csv(rep, self.tmp / "rep.csv").exists())

    def test_review_move_restore_and_delete(self) -> None:
        f1 = self.dir_a / "keep.png"
        f2 = self.dir_b / "dup.png"
        _make_img(f1, (20, 90, 200))
        shutil.copy2(f1, f2)

        self.assertEqual(move_to_review([f2], self.review_dir, dry_run=True)["moved_count"], 1)
        self.assertTrue(f2.exists())

        self.assertEqual(move_to_review([f2], self.review_dir, dry_run=False)["moved_count"], 1)
        self.assertFalse(f2.exists())
        self.assertEqual(list_review_batches(self.review_dir)[0]["status"], "active")

        self.assertEqual(restore_batch(self.review_dir, dry_run=False)["restored_count"], 1)
        self.assertTrue(f2.exists())

        move_to_review([f2], self.review_dir)
        self.assertEqual(delete_review_files(self.review_dir)["deleted_count"], 1)
        self.assertEqual(list_review_batches(self.review_dir)[0]["status"], "deleted")

    def test_exact_pixels_ignore_title_format_and_metadata(self) -> None:
        base = Image.new("RGB", (64, 48), (40, 120, 220))
        ImageDraw.Draw(base).rectangle([8, 8, 52, 40], fill=(240, 210, 60))

        png_a = self.dir_a / "IMG_20250101.png"
        bmp_b = self.dir_b / "completely_different_title.bmp"
        meta_png = self.dir_b / "vacation_retagged.png"
        rgba_png = self.dir_b / "opaque_rgba_copy.png"
        one_px_diff = self.dir_b / "almost_same.png"

        base.save(png_a, format="PNG")
        base.save(bmp_b, format="BMP")

        info = PngImagePlugin.PngInfo()
        info.add_text("Title", "Renamed Vacation Photo")
        info.add_text("Author", "Someone Else")
        base.save(meta_png, format="PNG", pnginfo=info)

        base.convert("RGBA").save(rgba_png, format="PNG")

        altered = base.copy()
        r, g, b = altered.getpixel((0, 0))
        altered.putpixel((0, 0), (r + 1, g, b))
        altered.save(one_px_diff, format="PNG")

        # All four exact-pixel copies have different file bytes/SHA-256.
        self.assertEqual(len({compute_sha256(p) for p in (png_a, bmp_b, meta_png, rgba_png)}), 4)

        # Bytes-only mode finds 0 groups; pixel mode merges all 4 and rejects the 1-pixel edit.
        bytes_only = scan_exact_duplicates([self.dir_a, self.dir_b], match_pixels=False)
        self.assertEqual(bytes_only["summary"]["total_groups"], 0)

        report = scan_exact_duplicates([self.dir_a, self.dir_b], match_pixels=True)
        self.assertEqual(report["summary"]["total_groups"], 1)
        self.assertEqual(report["summary"]["pixel_groups"], 1)
        grp = report["groups"][0]
        self.assertEqual(grp["match_type"], "exact_pixels")
        self.assertFalse(grp["same_file_size"])
        self.assertEqual(grp["pixel_sha256"], compute_image_pixel_hash(png_a))
        self.assertEqual(
            {i["name"] for i in grp["items"]},
            {"IMG_20250101.png", "completely_different_title.bmp", "vacation_retagged.png", "opaque_rgba_copy.png"},
        )
        expected_reclaim = sum(i["size"] for i in grp["items"] if not i["is_recommended_keep"])
        self.assertEqual(grp["reclaimable_bytes"], expected_reclaim)

    def test_exact_pixels_handles_exif_orientation(self) -> None:
        # 40x20 asymmetric image stored upright vs rotated 90° CW with EXIF Orientation=6.
        upright = Image.new("RGB", (40, 20), (15, 30, 60))
        ImageDraw.Draw(upright).rectangle([0, 0, 12, 10], fill=(255, 100, 40))

        p1 = self.dir_a / "upright_one.png"
        p2 = self.dir_b / "exif_rotated_two.png"
        upright.save(p1, format="PNG")

        rotated_raw = upright.transpose(Image.Transpose.ROTATE_90)
        exif = rotated_raw.getexif()
        exif[274] = 6  # Rotate 90° CW on display -> matches upright pixel-for-pixel
        rotated_raw.save(p2, format="PNG", exif=exif)

        report = scan_exact_duplicates([self.dir_a, self.dir_b], match_pixels=True)
        self.assertEqual(report["summary"]["total_groups"], 1)
        self.assertEqual(report["groups"][0]["match_type"], "exact_pixels")

    def test_cli_parser(self) -> None:
        self.assertEqual(format_bytes(1536), "1.5 KB")
        p = build_parser()
        args = p.parse_args(["scan", "/tmp/a", "--images-only", "--bytes-only", "--keep-strategy", "oldest"])
        self.assertEqual(args.command, "scan")
        self.assertTrue(args.images_only)
        self.assertTrue(args.bytes_only)
        self.assertEqual(args.keep_strategy, "oldest")


if __name__ == "__main__":
    unittest.main()
