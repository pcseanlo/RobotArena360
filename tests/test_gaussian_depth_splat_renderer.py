"""API-shape tests for the gsplat-backed ``GaussianDepthSplatRenderer`` (rasteriser stubbed)."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from robotarena360.render import gaussian_depth_splat_renderer as renderer_module
from robotarena360.render.gaussian_depth_splat_renderer import GaussianDepthSplatRenderer

HEIGHT, WIDTH = 4, 5


def _gaussians(count: int):
    return renderer_module.GaussianData(
        xyz=torch.arange(count * 3, dtype=torch.float32).reshape(count, 3),
        rot=torch.zeros(count, 4),
        scale=torch.ones(count, 3),
        opacity=torch.ones(count, 1),
        sh=torch.zeros(count, 4, 3),
    )


class _BatchRender:
    """Stands in for gsplat's ``batch_render``: RGB 0.25, alpha 0.5 (0 at pixel 0,0), depth 2 m."""

    def __init__(self) -> None:
        self.gaussians = None
        self.kwargs = None

    def __call__(self, gaussians, cam_pos, cam_xmat, height, width, **kwargs):
        self.gaussians = gaussians
        self.kwargs = kwargs
        device = cam_pos.device
        alpha = torch.full((1, height, width, 1), 0.5, device=device)
        alpha[0, 0, 0] = 0.0
        # gsplat returns alpha-weighted accumulated depth.
        return torch.full((1, height, width, 3), 0.25, device=device), 2.0 * alpha, alpha


class GaussianDepthSplatRendererTests(unittest.TestCase):
    def setUp(self) -> None:
        self.batch_render = _BatchRender()
        patcher = mock.patch.object(renderer_module, "batch_render", self.batch_render)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.renderer = GaussianDepthSplatRenderer(device="cpu")
        self.renderer.add_camera("camera", 1.0, math.radians(60.0), WIDTH, HEIGHT)
        self.renderer._gaussians = _gaussians(6)

    def _buffers(self, **kwargs):
        return self.renderer.render_buffers("camera", torch.zeros(3), torch.eye(3), **kwargs)

    def test_render_buffers_returns_image_layout(self) -> None:
        buffers = self._buffers()
        self.assertTrue(self.batch_render.kwargs["return_alpha"])
        self.assertEqual(tuple(buffers["rgb"].shape), (HEIGHT, WIDTH, 3))
        self.assertEqual(tuple(buffers["alpha"].shape), (HEIGHT, WIDTH, 1))
        self.assertEqual(tuple(buffers["depth"].shape), (HEIGHT, WIDTH, 1))
        self.assertEqual(tuple(buffers["normal"].shape), (HEIGHT, WIDTH, 3))
        self.assertEqual(tuple(self.renderer.render("camera", torch.zeros(3), torch.eye(3)).shape), (HEIGHT, WIDTH, 3))

    def test_depth_is_alpha_normalised_and_zero_where_nothing_was_hit(self) -> None:
        depth = self._buffers()["depth"][..., 0]
        self.assertEqual(float(depth[0, 0]), 0.0)
        hit = torch.ones_like(depth, dtype=torch.bool)
        hit[0, 0] = False
        self.assertTrue(torch.allclose(depth[hit], torch.full_like(depth[hit], 2.0)))

    def test_depth_ratio_is_accepted_and_ignored(self) -> None:
        self.assertTrue(torch.equal(self._buffers(depth_ratio=1.0)["depth"], self._buffers()["depth"]))

    def test_render_buffers_can_use_persistent_subset(self) -> None:
        self.renderer.register_subset("surface", torch.tensor([True, False, True, False, False, False]))
        self._buffers(subset="surface")
        self.assertEqual(self.batch_render.gaussians.xyz.shape[0], 2)
        self._buffers()
        self.assertEqual(self.batch_render.gaussians.xyz.shape[0], 6)

    def test_register_subset_rejects_wrong_length_and_empty_masks(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected 6"):
            self.renderer.register_subset("surface", torch.ones(5, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "is empty"):
            self.renderer.register_subset("surface", torch.zeros(6, dtype=torch.bool))

    def test_render_buffers_rejects_unknown_camera_and_subset(self) -> None:
        with self.assertRaisesRegex(KeyError, "Unknown splat camera"):
            self.renderer.render_buffers("missing", torch.zeros(3), torch.eye(3))
        with self.assertRaisesRegex(KeyError, "Unknown splat subset"):
            self._buffers(subset="missing")


if __name__ == "__main__":
    unittest.main()
