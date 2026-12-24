"""FastAPI TestClient tests covering DINOv2 routes, Pydantic validation, and security."""

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

HAS_FASTAPI = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


def _make_img(path: Path, color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (120, 90), color)
    ImageDraw.Draw(img).rectangle([12, 12, 90, 70], fill=(245, 220, 80))
    img.save(path)


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx not installed")
class FastAPIBackendTestCase(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        from siamese_dup.api import create_app

        self.tmp = Path(tempfile.mkdtemp(prefix="dinov2_dup_api_"))
        self.imgs = self.tmp / "imgs"
        self.review = self.tmp / "review"
        self.imgs.mkdir()
        self.f1 = self.imgs / "keep.png"
        self.f2 = self.imgs / "dup.png"
        _make_img(self.f1, (30, 80, 200))
        shutil.copy2(self.f1, self.f2)

        self.report_path = self.tmp / "report.json"
        self.report_path.write_text(
            json.dumps(
                {
                    "summary": {
                        "total_indexed": 2,
                        "total_groups": 1,
                        "exact_groups": 1,
                        "near_duplicate_groups": 0,
                        "redundant_files": 1,
                        "reclaimable_bytes": self.f2.stat().st_size,
                        "reclaimable_human": f"{self.f2.stat().st_size} B",
                        "elapsed_seconds": 0.01,
                    },
                    "groups": [
                        {
                            "group_id": "grp_0001",
                            "match_type": "exact",
                            "count": 2,
                            "redundant_count": 1,
                            "min_similarity": 1.0,
                            "mean_similarity": 1.0,
                            "reclaimable_bytes": self.f2.stat().st_size,
                            "reclaimable_human": f"{self.f2.stat().st_size} B",
                            "items": [
                                {
                                    "path": str(self.f1),
                                    "name": self.f1.name,
                                    "parent": str(self.imgs),
                                    "size": self.f1.stat().st_size,
                                    "size_human": f"{self.f1.stat().st_size} B",
                                    "width": 120,
                                    "height": 90,
                                    "format": "PNG",
                                    "similarity_to_keep": 1.0,
                                    "is_recommended_keep": True,
                                },
                                {
                                    "path": str(self.f2),
                                    "name": self.f2.name,
                                    "parent": str(self.imgs),
                                    "size": self.f2.stat().st_size,
                                    "size_human": f"{self.f2.stat().st_size} B",
                                    "width": 120,
                                    "height": 90,
                                    "format": "PNG",
                                    "similarity_to_keep": 1.0,
                                    "is_recommended_keep": False,
                                },
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        self.app = create_app(
            default_index_dir=str(self.tmp / "idx"),
            default_review_dir=str(self.review),
        )
        self.token = self.app.state.dup.csrf_token
        self.headers = {"X-DupFinder-Token": self.token}
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fastapi_dinov2_endpoints_and_validation(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["model"], "dinov2")
        self.assertEqual(health.json()["framework"], "fastapi")

        openapi = self.client.get("/openapi.json")
        paths = openapi.json()["paths"]
        self.assertIn("/api/index", paths)
        self.assertIn("/api/find-duplicates", paths)
        # Removed legacy training routes must not exist.
        self.assertNotIn("/api/train", paths)
        self.assertNotIn("/api/export-onnx", paths)

        index = self.client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn(self.token, index.text)
        self.assertNotIn("__DUPFINDER_TOKEN__", index.text)

        status_res = self.client.get("/api/status")
        self.assertEqual(status_res.status_code, 200)
        self.assertIn("dinov2_vits14", status_res.json()["models"])
        self.assertIn("dinov2_vits14_reg", status_res.json()["models"])
        self.assertIn("sharpest", status_res.json()["keep_strategies"])
        self.assertEqual(status_res.json()["default_model"], "dinov2_vits14")

        # Cancel unknown job -> 404
        self.assertEqual(
            self.client.post("/api/jobs/nonexistent/cancel", headers=self.headers).status_code,
            404,
        )

        # Invalid keep_strategy -> 422
        self.assertEqual(
            self.client.post(
                "/api/find-duplicates",
                json={"keep_strategy": "bogus"},
                headers=self.headers,
            ).status_code,
            422,
        )

        # Missing CSRF -> 403
        self.assertEqual(
            self.client.post("/api/browse", json={"path": str(self.tmp)}).status_code,
            403,
        )

        # Invalid image_size (not multiple of 14) -> 422
        bad_size = self.client.post(
            "/api/index",
            json={"folders": [str(self.imgs)], "image_size": 225},
            headers=self.headers,
        )
        self.assertEqual(bad_size.status_code, 422)

        # Invalid threshold -> 422
        bad_thresh = self.client.post(
            "/api/find-duplicates",
            json={"threshold": 2.5},
            headers=self.headers,
        )
        self.assertEqual(bad_thresh.status_code, 422)

        # Browse dir & JSON file mode
        browse = self.client.post(
            "/api/browse",
            json={"path": str(self.tmp), "mode": "file", "extensions": [".json"]},
            headers=self.headers,
        )
        self.assertEqual(browse.status_code, 200)
        self.assertIn("imgs", {d["name"] for d in browse.json()["directories"]})
        self.assertIn("report.json", {f["name"] for f in browse.json()["files"]})

        # Load report & serve thumbnail + block path traversal
        loaded = self.client.post(
            "/api/load-report",
            json={"report_path": str(self.report_path)},
            headers=self.headers,
        )
        self.assertEqual(loaded.status_code, 200)
        items = loaded.json()["report"]["groups"][0]["items"]
        all_ids = [i["id"] for i in items]
        dup_id = next(i["id"] for i in items if not i["is_recommended_keep"])

        thumb = self.client.get(f"/api/image?id={dup_id}&thumb=1")
        self.assertEqual(thumb.status_code, 200)
        self.assertEqual(thumb.headers["content-type"], "image/jpeg")
        self.assertTrue(thumb.content.startswith(b"\xff\xd8"))

        self.assertEqual(
            self.client.get("/api/image?id=../../etc/passwd").status_code,
            404,
        )

        # Empty-group safety check
        self.assertEqual(
            self.client.post(
                "/api/review/move",
                json={"file_ids": all_ids, "review_dir": str(self.review)},
                headers=self.headers,
            ).status_code,
            400,
        )

        # Dry-run move -> real move -> dry-run restore -> real restore
        dry_move = self.client.post(
            "/api/review/move",
            json={"file_ids": [dup_id], "review_dir": str(self.review), "dry_run": True},
            headers=self.headers,
        )
        self.assertEqual(dry_move.status_code, 200)
        self.assertTrue(self.f2.exists())

        real_move = self.client.post(
            "/api/review/move",
            json={"file_ids": [dup_id], "review_dir": str(self.review), "dry_run": False},
            headers=self.headers,
        )
        self.assertEqual(real_move.status_code, 200)
        self.assertFalse(self.f2.exists())
        self.assertEqual(real_move.json()["report"]["summary"]["total_groups"], 0)
        batch_id = real_move.json()["batches"][0]["batch_id"]

        dry_restore = self.client.post(
            "/api/review/restore",
            json={"review_dir": str(self.review), "batch_id": batch_id, "dry_run": True},
            headers=self.headers,
        )
        self.assertEqual(dry_restore.status_code, 200)
        self.assertFalse(self.f2.exists())

        real_restore = self.client.post(
            "/api/review/restore",
            json={"review_dir": str(self.review), "batch_id": batch_id, "dry_run": False},
            headers=self.headers,
        )
        self.assertEqual(real_restore.status_code, 200)
        self.assertTrue(self.f2.exists())
        self.assertEqual(real_restore.json()["batches"][0]["status"], "restored")

        # Move again and permanently delete (must require confirm=true).
        self.client.post(
            "/api/load-report",
            json={"report_path": str(self.report_path)},
            headers=self.headers,
        )
        mv2 = self.client.post(
            "/api/review/move",
            json={"file_ids": [dup_id], "review_dir": str(self.review), "dry_run": False},
            headers=self.headers,
        )
        b2 = mv2.json()["batches"][0]["batch_id"]
        self.assertEqual(
            self.client.post(
                "/api/review/delete",
                json={"review_dir": str(self.review), "batch_id": b2, "confirm": False},
                headers=self.headers,
            ).status_code,
            400,
        )
        deleted = self.client.post(
            "/api/review/delete",
            json={"review_dir": str(self.review), "batch_id": b2, "confirm": True},
            headers=self.headers,
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["delete"]["deleted_count"], 1)
        self.assertEqual(deleted.json()["batches"][0]["status"], "deleted")


if __name__ == "__main__":
    unittest.main()
