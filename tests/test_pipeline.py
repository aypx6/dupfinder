"""DINOv2Encoder + incremental/SHA-256 FAISS IndexFlatIP pipeline tests."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

HAS_ML = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("torchvision") is not None
    and importlib.util.find_spec("faiss") is not None
    and importlib.util.find_spec("numpy") is not None
)


def _make_sharp_img(path: Path, color: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (160, 160), color)
    draw = ImageDraw.Draw(img)
    for i in range(0, 160, 16):
        draw.line([(i, 0), (i, 160)], fill=(245, 240, 220), width=2)
        draw.line([(0, i), (160, i)], fill=(20, 20, 25), width=2)
    img.save(path)
    return img


@unittest.skipUnless(HAS_ML, "torch/torchvision/faiss/numpy not installed")
class DINOv2PipelineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="dinov2_pipe_"))
        self.data_dir = self.tmp / "data"
        self.primary_dir = self.tmp / "primary"
        self.index_dir = self.tmp / "index"
        self.data_dir.mkdir()
        self.primary_dir.mkdir()
        sharp = _make_sharp_img(self.data_dir / "red.png", (220, 40, 40))
        shutil.copy2(self.data_dir / "red.png", self.primary_dir / "red_copy.png")
        sharp.filter(ImageFilter.GaussianBlur(radius=3)).save(self.data_dir / "red_blur.png")
        _make_sharp_img(self.data_dir / "blue.png", (30, 60, 220))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_dummy_encoder(self):
        import torch
        import torch.nn as nn

        from siamese_dup.dinov2 import DINOv2Encoder

        class _DummyViT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.proj = nn.Linear(3, 384, bias=False)
                nn.init.orthogonal_(self.proj.weight)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(self.pool(x).flatten(1))

        return DINOv2Encoder(
            model_name="dinov2_vits14",
            image_size=224,
            device="cpu",
            pretrained=False,
            model_override=_DummyViT(),
        )

    def test_sha256_prepass_incremental_and_keep_strategies(self) -> None:
        from siamese_dup.dinov2 import ScanCancelledError
        from siamese_dup.indexer import (
            build_and_save_faiss_index,
            compute_sharpness,
            find_duplicate_clusters,
        )

        encoder = self._make_dummy_encoder()

        # First scan: 4 files, 2 byte-identical -> SHA-256 pre-pass skips 1 encode.
        s1 = build_and_save_faiss_index(
            folders=[self.data_dir, self.primary_dir],
            index_dir=self.index_dir,
            batch_size=2,
            incremental=True,
            encoder=encoder,
        )
        self.assertEqual(s1["count"], 4)
        self.assertEqual(s1["embed_dim"], 384)
        self.assertEqual(s1["stats"]["exact_dedup_skipped"], 1)
        self.assertEqual(s1["stats"]["newly_encoded"], 3)

        # Second scan: unchanged files reused from incremental cache (0 re-encodes).
        s2 = build_and_save_faiss_index(
            folders=[self.data_dir, self.primary_dir],
            index_dir=self.index_dir,
            batch_size=2,
            incremental=True,
            encoder=encoder,
        )
        self.assertEqual(s2["stats"]["reused_from_cache"], 4)
        self.assertEqual(s2["stats"]["newly_encoded"], 0)

        # Verify sharpness distinguishes sharp vs blurred copy.
        sharp_val = compute_sharpness(Image.open(self.data_dir / "red.png"))
        blur_val = compute_sharpness(Image.open(self.data_dir / "red_blur.png"))
        self.assertGreater(sharp_val, blur_val)

        # Default sharpness ranking should never pick blurred copy to keep.
        rep_sharp = find_duplicate_clusters(
            self.index_dir,
            threshold=0.98,
            keep_strategy="sharpest",
        )
        self.assertEqual(rep_sharp["summary"]["total_groups"], 1)
        self.assertNotEqual(Path(rep_sharp["groups"][0]["recommended_keep_path"]).name, "red_blur.png")

        # primary_folder strategy must keep the copy inside primary_dir.
        rep_primary = find_duplicate_clusters(
            self.index_dir,
            threshold=0.98,
            keep_strategy="primary_folder",
            primary_folder=str(self.primary_dir),
        )
        self.assertEqual(Path(rep_primary["groups"][0]["recommended_keep_path"]).name, "red_copy.png")

        # Prune deleted file on incremental re-scan.
        (self.data_dir / "blue.png").unlink()
        s3 = build_and_save_faiss_index(
            folders=[self.data_dir, self.primary_dir],
            index_dir=self.index_dir,
            batch_size=2,
            incremental=True,
            encoder=encoder,
        )
        self.assertEqual(s3["count"], 3)
        self.assertEqual(s3["stats"]["pruned_deleted"], 1)

        # Cancellation event aborts cleanly.
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(ScanCancelledError):
            build_and_save_faiss_index(
                folders=[self.data_dir],
                index_dir=self.index_dir,
                incremental=False,
                cancel_event=cancel,
                encoder=encoder,
            )


if __name__ == "__main__":
    unittest.main()
