"""Small CPU checks for the actual model definitions in the Folio notebook."""
import json
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]


def notebook_models():
    # Read only the definition cells. Training, data loaders and exports stay idle.
    path, = ROOT.glob("*.ipynb")
    cells = json.loads(path.read_text())["cells"]
    context = dict(root=ROOT, sys=sys, torch=torch, nn=nn, F=F)
    starts = (
        "def convolution_block", "class TinyUNet", "class ArcticDepthMatch",
        "class ArcticSAM", "def narrow_unet", "class UNetPlusPlus",
        "def conv_relu", "def image_tokens", "class MixStage",
    )
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code":
            continue
        if source.startswith(starts) or "def pad_for_patches(" in source:
            exec(compile(source, f"{path.name}/{cell['id']}", "exec"), context)
    return context


class NotebookNetworks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.definitions = notebook_models()
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(4)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_overnight_networks(self):
        for key in ["unet_plus_plus", "deeplab_v3_plus", "segformer_b0"]:
            for channels in [8, 16]:
                with self.subTest(model=key, channels=channels):
                    model = self.definitions["build_model"](key, channels)
                    logits = model(torch.randn(2, channels, 64, 88))
                    self.assertEqual(logits.shape, (2, 64, 88))
                    logits.square().mean().backward()
                    for p in model.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())

    def test_patch_projection_matches_convolution(self):
        from outputs.arctic.vendor.depthmatch.model.backbone.dinov2_layers.patch_embed import PatchEmbed

        layer = PatchEmbed(img_size=56, patch_size=14, embed_dim=32)
        images = torch.randn(2, 3, 42, 56, requires_grad=True)
        reference = layer.proj(images).flatten(2).transpose(1, 2)
        actual = layer(images)
        torch.testing.assert_close(actual, reference)
        upstream = torch.randn_like(reference)
        inputs = [images, *layer.parameters()]
        expected = torch.autograd.grad(reference, inputs, upstream)
        observed = torch.autograd.grad(actual, inputs, upstream)
        for a, b in zip(expected, observed):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_depthmatch_uses_both_streams(self):
        model = self.definitions["build_model"]("depthmatch", 16)
        images = torch.randn(2, 16, 51, 73, requires_grad=True)
        scores = model(images)
        self.assertEqual(scores.shape, (2, 51, 73))
        scores.square().mean().backward()
        self.assertTrue(torch.isfinite(images.grad).all())
        for channel in (0, 4, 5, 8, 12, 13):
            self.assertGreater(images.grad[:, channel].abs().sum().item(), 0)

    @torch.no_grad()
    def test_sam_batched_prompts_and_automatic_path(self):
        model = self.definitions["build_model"]("sam", 8).eval()
        images = torch.randn(2, 8, 48, 77)
        points = torch.tensor([[[8., 9.]], [[32., 25.]]]), torch.ones(2, 1)
        auto, clicked = model(images, points, return_both=True)
        self.assertEqual(auto.shape, (2, 48, 77))
        self.assertEqual(clicked.shape, auto.shape)
        self.assertTrue(torch.isfinite(clicked).all())
        self.assertFalse(torch.equal(auto, clicked))
        for i in range(2):
            single = model(images[i:i + 1])
            torch.testing.assert_close(auto[i:i + 1], single, rtol=1e-4, atol=1e-5)
