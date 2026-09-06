from __future__ import annotations

import sys
import types
import unittest

import torch

# Avoid loading optional CUDA rasterizers for this API-shape unit test.
_rasterizer = types.ModuleType("diff_surfel_rasterization")
_rasterizer.GaussianRasterizationSettings = object
_rasterizer.GaussianRasterizer = object
sys.modules.setdefault("diff_surfel_rasterization", _rasterizer)
_simple_knn = types.ModuleType("simple_knn")
_simple_knn.distCUDA2 = lambda value: value
sys.modules.setdefault("simple_knn", _simple_knn)

from robotarena360.render.gaussian_depth_splat_renderer import GaussianDepthSplatRenderer


class _Camera:
    def set_extrinsics(self, rot, pos) -> None:
        self.extrinsics = (rot.clone(), pos.clone())


class _Model:
    def __init__(self) -> None:
        self.early_return = None

    def render(self, camera, background, *, early_return):
        self.early_return = early_return
        return {
            "render": torch.zeros((3, 4, 5)),
            "rend_alpha": torch.ones((1, 4, 5)),
            "surf_depth": torch.full((1, 4, 5), 2.0),
            "surf_normal": torch.zeros((3, 4, 5)),
        }


class GaussianDepthSplatRendererTests(unittest.TestCase):
    def _renderer(self):
        renderer = GaussianDepthSplatRenderer.__new__(GaussianDepthSplatRenderer)
        renderer.cameras = {"camera": _Camera()}
        renderer.big_model = _Model()
        renderer.subset_models = {}
        renderer.bg_color = torch.zeros(3)
        renderer.p_mat = torch.eye(3)
        return renderer

    def test_render_buffers_returns_image_layout(self) -> None:
        renderer = self._renderer()
        buffers = renderer.render_buffers("camera", torch.zeros(3), torch.eye(3))
        self.assertFalse(renderer.big_model.early_return)
        self.assertEqual(tuple(buffers["rgb"].shape), (4, 5, 3))
        self.assertEqual(tuple(buffers["alpha"].shape), (4, 5, 1))
        self.assertEqual(tuple(buffers["depth"].shape), (4, 5, 1))
        self.assertEqual(tuple(buffers["normal"].shape), (4, 5, 3))

    def test_render_buffers_can_use_persistent_subset(self) -> None:
        renderer = self._renderer()
        subset_model = _Model()
        renderer.subset_models = {"surface": subset_model}
        renderer.render_buffers("camera", torch.zeros(3), torch.eye(3), subset="surface")
        self.assertIsNone(renderer.big_model.early_return)
        self.assertFalse(subset_model.early_return)

    def test_render_buffers_forwards_nonzero_depth_ratio_only(self) -> None:
        class _RatioModel(_Model):
            def __init__(self) -> None:
                super().__init__()
                self.kwargs = None

            def render(self, camera, background, **kwargs):
                self.kwargs = dict(kwargs)
                return super().render(camera, background, early_return=kwargs["early_return"])

        renderer = self._renderer()
        model = _RatioModel()
        renderer.big_model = model
        renderer.render_buffers("camera", torch.zeros(3), torch.eye(3))
        self.assertEqual(model.kwargs, {"early_return": False})
        renderer.render_buffers("camera", torch.zeros(3), torch.eye(3), depth_ratio=1.0)
        self.assertEqual(model.kwargs, {"early_return": False, "depth_ratio": 1.0})

    def test_render_buffers_rejects_unknown_camera(self) -> None:
        renderer = self._renderer()
        renderer.cameras = {}
        with self.assertRaisesRegex(KeyError, "Unknown splat camera"):
            renderer.render_buffers("missing", torch.zeros(3), torch.eye(3))


if __name__ == "__main__":
    unittest.main()
