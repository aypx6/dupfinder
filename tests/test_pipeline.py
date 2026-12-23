"""DINOv2Encoder + FAISS IndexFlatIP pipeline tests (uses lightweight stub model for offline CI)."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

HAS_ML = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("torchvision") is not None
    and importlib.util.find_spec("faiss") is not None
    and importlib.util.find_spec("numpy") is not None
)


def _make_img(path: Path, color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", (96, 96), color)
    ImageDraw.Draw(img).rectangle([16, 16, 80, 80], fill=(245, 240, 220))
    img.save(path)


@unittest.skipUnless(HAS_ML, "torch/torchvision/faiss/numpy not installed")
class DINOv2PipelineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="dinov2_pipe_"))
        self.data_dir = self.tmp / "data"
        self.index_dir = self.tmp / "index"
        self.data_dir.mkdir()
        _make_img(self.data_dir / "red.png", (220, 40, 40))
        shutil.copy2(self.data_dir / "red.png", self.data_dir / "red_copy.png")
        _make_img(self.data_dir / "blue.png", (30, 60, 220))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_dinov2_encoder_and_faiss_clustering(self) -> None:
        import torch
        import torch.nn as nn

        from siamese_dup.dinov2 import DINOv2Encoder
        from siamese_dup.indexer import build_and_save_faiss_index, find_duplicate_clusters

        # Deterministic tiny stand-in mirroring DINOv2's (B, 3, H, W) -> (B, 384) output contract
        # so the test runs offline without downloading weights.
        class _DummyViT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.proj = nn.Linear(3, 384, bias=False)
                nn.init.orthogonal_(self.proj.weight)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                pooled = self.pool(x).flatten(1)
                return self.proj(pooled)

        encoder = DINOv2Encoder(
            model_name="dinov2_vits14",
            image_size=224,
            device="cpu",
            pretrained=False,
            model_override=_DummyViT(),
        )
        summary = build_and_save_faiss_index(
            folders=[self.data_dir],
            index_dir=self.index_dir,
            batch_size=2,
            encoder=encoder,
        )
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["embed_dim"], 384)
        self.assertEqual(summary["model"]["model_name"], "dinov2_vits14")

        report = find_duplicate_clusters(self.index_dir, threshold=0.98)
        self.assertEqual(report["summary"]["total_groups"], 1)
        grp = report["groups"][0]
        self.assertEqual(grp["match_type"], "exact")
        self.assertEqual({i["name"] for i in grp["items"]}, {"red.png", "red_copy.png"})


if __name__ == "__main__":
    unittest.main()
