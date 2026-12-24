"""FastAPI TestClient tests for the exact SHA-256 duplicate finder backend."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

HAS_FASTAPI = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


def _make_img(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (120, 90)) -> None:
    img = Image.new("RGB", size, color)
    ImageDraw.Draw(img).rectangle([12, 12, size[0] - 12, size[1] - 12], fill=(245, 220, 80))
    img.save(path)


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx not installed")
class FastAPIExactDupTestCase(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        from dupfinder.api import create_app

        self.tmp = Path(tempfile.mkdtemp(prefix="dupfinder_api_"))
        self.imgs = self.tmp / "imgs"
        self.other = self.tmp / "other"
        self.review = self.tmp / "review"
        self.imgs.mkdir()
        self.other.mkdir()
        self.f1 = self.imgs / "keep.png"
        self.f2 = self.other / "exact_dup.png"
        self.f3 = self.other / "resized_similar.png"
        _make_img(self.f1, (30, 80, 200), (120, 90))
        shutil.copy2(self.f1, self.f2)
        _make_img(self.f3, (30, 80, 200), (100, 75))

        self.app = create_app(default_review_dir=str(self.review))
        self.token = self.app.state.dup.csrf_token
        self.headers = {"X-DupFinder-Token": self.token}
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_exact_scan_rerank_review_and_security(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["mode"], "exact_bytes_and_pixels")

        paths = self.client.get("/openapi.json").json()["paths"]
        self.assertIn("/api/scan", paths)
        self.assertIn("/api/rerank", paths)
        self.assertNotIn("/api/index", paths)
        self.assertNotIn("/api/find-duplicates", paths)

        index_html = self.client.get("/")
        self.assertEqual(index_html.status_code, 200)
        self.assertIn(self.token, index_html.text)
        self.assertNotIn("__DUPFINDER_TOKEN__", index_html.text)

        # Missing CSRF -> 403
        self.assertEqual(
            self.client.post("/api/scan", json={"folders": [str(self.imgs)]}).status_code,
            403,
        )

        # Start exact scan background job and wait for completion.
        started = self.client.post(
            "/api/scan",
            json={"folders": [str(self.imgs), str(self.other)]},
            headers=self.headers,
        )
        self.assertEqual(started.status_code, 202)
        job_id = started.json()["job"]["id"]
        job = {}
        for _ in range(50):
            job = self.client.get(f"/api/jobs/{job_id}").json()
            if job["status"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual(job["status"], "completed")

        report = self.client.get("/api/status").json()["report"]
        self.assertEqual(report["summary"]["total_groups"], 1)
        items = report["groups"][0]["items"]
        self.assertEqual({i["name"] for i in items}, {"keep.png", "exact_dup.png"})

        # Rerank instantaneously to primary_folder=other.
        reranked = self.client.post(
            "/api/rerank",
            json={"keep_strategy": "primary_folder", "primary_folder": str(self.other)},
            headers=self.headers,
        )
        self.assertEqual(reranked.status_code, 200)
        self.assertEqual(
            Path(reranked.json()["report"]["groups"][0]["recommended_keep_path"]).name,
            "exact_dup.png",
        )

        # Serve thumbnail & block traversal.
        all_ids = [i["id"] for i in reranked.json()["report"]["groups"][0]["items"]]
        dup_id = next(i["id"] for i in reranked.json()["report"]["groups"][0]["items"] if not i["is_recommended_keep"])
        thumb = self.client.get(f"/api/image?id={dup_id}&thumb=1")
        self.assertEqual(thumb.status_code, 200)
        self.assertTrue(thumb.content.startswith(b"\xff\xd8"))
        self.assertEqual(self.client.get("/api/image?id=../../etc/passwd").status_code, 404)

        # Safety check blocks moving every copy.
        self.assertEqual(
            self.client.post(
                "/api/review/move",
                json={"file_ids": all_ids, "review_dir": str(self.review)},
                headers=self.headers,
            ).status_code,
            400,
        )

        # Move -> restore -> move -> delete.
        mv = self.client.post(
            "/api/review/move",
            json={"file_ids": [dup_id], "review_dir": str(self.review), "dry_run": False},
            headers=self.headers,
        )
        self.assertEqual(mv.status_code, 200)
        self.assertEqual(mv.json()["report"]["summary"]["total_groups"], 0)
        batch_id = mv.json()["batches"][0]["batch_id"]

        res = self.client.post(
            "/api/review/restore",
            json={"review_dir": str(self.review), "batch_id": batch_id},
            headers=self.headers,
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["batches"][0]["status"], "restored")

        # Re-scan, move, reject delete without confirm=true, then permanently delete.
        started2 = self.client.post(
            "/api/scan",
            json={"folders": [str(self.imgs), str(self.other)]},
            headers=self.headers,
        )
        j2 = started2.json()["job"]["id"]
        for _ in range(50):
            if self.client.get(f"/api/jobs/{j2}").json()["status"] != "running":
                break
            time.sleep(0.05)
        rep2 = self.client.get("/api/status").json()["report"]
        d2 = next(i["id"] for i in rep2["groups"][0]["items"] if not i["is_recommended_keep"])
        mv2 = self.client.post(
            "/api/review/move",
            json={"file_ids": [d2], "review_dir": str(self.review)},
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
        dl = self.client.post(
            "/api/review/delete",
            json={"review_dir": str(self.review), "batch_id": b2, "confirm": True},
            headers=self.headers,
        )
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.json()["batches"][0]["status"], "deleted")

    def test_api_exact_pixel_match_mixed_formats(self) -> None:
        bmp_copy = self.other / "different_name_copy.bmp"
        with Image.open(self.f1) as img:
            img.save(bmp_copy, format="BMP")

        started = self.client.post(
            "/api/scan",
            json={"folders": [str(self.imgs), str(self.other)], "match_pixels": True},
            headers=self.headers,
        )
        self.assertEqual(started.status_code, 202)
        job_id = started.json()["job"]["id"]
        job = {}
        for _ in range(50):
            job = self.client.get(f"/api/jobs/{job_id}").json()
            if job["status"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual(job["status"], "completed")

        report = self.client.get("/api/status").json()["report"]
        self.assertEqual(report["summary"]["total_groups"], 1)
        self.assertEqual(report["summary"]["pixel_groups"], 1)
        grp = report["groups"][0]
        self.assertEqual(grp["match_type"], "exact_pixels")
        self.assertEqual({i["name"] for i in grp["items"]}, {"keep.png", "exact_dup.png", "different_name_copy.bmp"})

        # Moving the BMP drops the group back to exact_bytes (only the two identical PNGs remain).
        bmp_id = next(i["id"] for i in grp["items"] if i["name"] == "different_name_copy.bmp")
        mv = self.client.post(
            "/api/review/move",
            json={"file_ids": [bmp_id], "review_dir": str(self.review)},
            headers=self.headers,
        )
        self.assertEqual(mv.status_code, 200)
        rem_grp = mv.json()["report"]["groups"][0]
        self.assertEqual(rem_grp["match_type"], "exact_bytes")
        self.assertEqual(mv.json()["report"]["summary"]["pixel_groups"], 0)

        # Verify new keep strategies work via /api/rerank.
        for strat in ("smallest_size", "most_metadata"):
            rr = self.client.post(
                "/api/rerank",
                json={"keep_strategy": strat},
                headers=self.headers,
            )
            self.assertEqual(rr.status_code, 200)
            self.assertEqual(rr.json()["report"]["summary"]["keep_strategy"], strat)

    def test_api_opt_in_similar_and_job_eta(self) -> None:
        started = self.client.post(
            "/api/scan",
            json={
                "folders": [str(self.imgs), str(self.other)],
                "include_similar": True,
                "max_hamming": 8,
                "use_cache": False,
            },
            headers=self.headers,
        )
        self.assertEqual(started.status_code, 202)
        job_data = started.json()["job"]
        self.assertIn("eta_seconds", job_data)
        job_id = job_data["id"]
        job = {}
        for _ in range(50):
            job = self.client.get(f"/api/jobs/{job_id}").json()
            if job["status"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual(job["status"], "completed")
        rep = self.client.get("/api/status").json()["report"]
        self.assertEqual(rep["summary"]["total_groups"], 1)
        self.assertEqual(rep["groups"][0]["match_type"], "similar_phash")


if __name__ == "__main__":
    unittest.main()
