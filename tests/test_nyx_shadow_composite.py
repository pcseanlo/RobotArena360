import unittest
import types

import numpy as np
import torch

from robotarena360.render.gaussian_shadow import erode_binary_mask
from robotarena360.render.nyx_shadow_composite import (
    _composite_coverage_foreground,
    _composite_decontaminated_foreground,
    _entity_segmentation_ids,
    composite_receiver_shadow,
    resolve_nyx_shadow_composite_bg,
    shadow_factor_from_receiver_luminance,
    NyxReceiverShadowCompositor,
)


class NyxShadowCompositeTests(unittest.TestCase):
    def test_supersampled_segmentation_produces_subpixel_coverage(self) -> None:
        class Camera:
            cam_resolution = (2, 1)
            cam_fov = 60.0

        class SegCamera:
            _attached_link = None
            _eden_matte_scale = 2

            def render(self, **_kwargs):
                segmentation = np.array(
                    [[43, 42, 42, 42], [0, 43, 42, 42]],
                    dtype=np.int32,
                )
                return None, None, segmentation

        receiver = types.SimpleNamespace(idx=7)
        foreground = types.SimpleNamespace(idx=8)
        env = types.SimpleNamespace(
            cameras={"camera": Camera()},
            entities={"receiver": receiver, "robot": foreground},
            scene=types.SimpleNamespace(segmentation_idx_dict={42: 7, 43: 8}),
        )
        compositor = NyxReceiverShadowCompositor(
            env=env,
            camera_name="camera",
            receiver_names=["receiver"],
            foreground_names=["robot"],
            background_path=None,
            segmentation_camera=SegCamera(),
            matte_scale=2,
        )

        segmentation = compositor.segmentation_map()

        self.assertEqual(segmentation.shape, (1, 2))
        self.assertTrue(np.allclose(compositor._last_foreground_coverage, [[0.5, 0.0]]))
        self.assertTrue(np.allclose(compositor._last_receiver_coverage, [[0.25, 1.0]]))

    def test_coverage_matte_replaces_receiver_color_without_bright_halo(self) -> None:
        gaussian = np.full((9, 9, 3), 100.0, dtype=np.float32)
        nyx = np.empty_like(gaussian)
        nyx[:] = [0.0, 200.0, 200.0]
        coverage = np.zeros((9, 9), dtype=np.float32)
        coverage[2:7, 2:7] = 0.5
        coverage[3:6, 3:6] = 1.0
        nyx[3:6, 3:6] = [40.0, 40.0, 40.0]
        nyx[coverage == 0.5] = [20.0, 120.0, 120.0]

        out = _composite_coverage_foreground(gaussian, nyx, coverage)

        self.assertTrue(np.array_equal(out[0, 0], gaussian[0, 0]))
        self.assertTrue(np.array_equal(out[4, 4], nyx[4, 4]))
        self.assertLess(float(np.max(out[2, 4])), 80.0)
        self.assertLess(float(np.max(out[2, 4]) - np.min(out[2, 4])), 8.0)

    def test_entity_segmentation_collects_every_link_and_geometry_id(self) -> None:
        env = types.SimpleNamespace(
            entities={
                "robot": types.SimpleNamespace(idx=7),
                "object": types.SimpleNamespace(idx=8),
            },
            scene=types.SimpleNamespace(
                segmentation_idx_dict={
                    41: (7, 0, 0),
                    42: (7, 1, 0),
                    43: (7, 1, 1),
                    51: (8, 0, 0),
                }
            ),
        )

        ids = _entity_segmentation_ids(env, ["robot"])

        self.assertTrue(np.array_equal(ids, np.array([41, 42, 43], dtype=np.int64)))

    def test_auto_background_path_resolution(self) -> None:
        path = resolve_nyx_shadow_composite_bg(
            "auto",
            scene_data_dir="/data",
            scene_type="DROID",
            scene_name="droid34",
        )

        self.assertIsNone(path)

    def test_auto_background_does_not_require_scene_routing(self) -> None:
        self.assertIsNone(
            resolve_nyx_shadow_composite_bg(
                "auto",
                scene_data_dir=None,
                scene_type=None,
                scene_name=None,
            )
        )

    def test_explicit_background_path_is_returned(self) -> None:
        self.assertEqual(
            resolve_nyx_shadow_composite_bg(
                "/tmp/reference.png",
                scene_data_dir=None,
                scene_type=None,
                scene_name=None,
            ),
            "/tmp/reference.png",
        )

    def test_background_png_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "background.png"):
            resolve_nyx_shadow_composite_bg(
                "/tmp/scene_background/droid2/background.png",
                scene_data_dir=None,
                scene_type=None,
                scene_name=None,
            )

    def test_shadow_factor_darkens_receiver_patch(self) -> None:
        rgb = np.full((41, 41, 3), 200, dtype=np.uint8)
        rgb[16:25, 16:25] = 80
        mask = np.ones((41, 41), dtype=bool)

        factor = shadow_factor_from_receiver_luminance(rgb, mask, strength=1.0, radius=5)

        self.assertLess(float(factor[20, 20]), 0.70)
        self.assertGreater(float(factor[4, 4]), 0.90)

    def test_shadow_factor_ignores_broad_receiver_gradient(self) -> None:
        gradient = np.linspace(80, 220, 61, dtype=np.float32)[None, :, None]
        rgb = np.repeat(gradient, 61, axis=0)
        rgb = np.repeat(rgb, 3, axis=2).astype(np.uint8)
        mask = np.ones((61, 61), dtype=bool)

        factor = shadow_factor_from_receiver_luminance(rgb, mask, strength=1.0, radius=9)

        self.assertGreater(float(np.percentile(factor[mask], 5)), 0.90)

    def test_shadow_factor_keeps_local_shadow_on_gradient(self) -> None:
        gradient = np.linspace(120, 220, 61, dtype=np.float32)[None, :, None]
        rgb = np.repeat(gradient, 61, axis=0)
        rgb = np.repeat(rgb, 3, axis=2)
        rgb[26:35, 26:35] *= 0.45
        rgb = rgb.astype(np.uint8)
        mask = np.ones((61, 61), dtype=bool)

        factor = shadow_factor_from_receiver_luminance(rgb, mask, strength=1.0, radius=9)

        self.assertLess(float(factor[30, 30]), 0.80)
        self.assertGreater(float(factor[30, 5]), 0.90)

    def test_shadow_factor_does_not_reveal_receiver_boundary_on_gradient(self) -> None:
        gradient = np.linspace(90, 220, 71, dtype=np.float32)[None, :, None]
        rgb = np.repeat(gradient, 71, axis=0)
        rgb = np.repeat(rgb, 3, axis=2).astype(np.uint8)
        mask = np.zeros((71, 71), dtype=bool)
        mask[8:63, 8:63] = True

        factor = shadow_factor_from_receiver_luminance(
            rgb,
            mask,
            strength=1.0,
            radius=15,
        )

        boundary = mask & ~erode_binary_mask(mask, radius=1)
        self.assertGreater(float(np.min(factor[boundary])), 0.995)
        self.assertTrue(np.array_equal(factor[~mask], np.ones(np.count_nonzero(~mask), dtype=np.float32)))

    def test_foreground_edge_rejects_mixed_nyx_receiver_spill(self) -> None:
        gaussian = np.full((21, 21, 3), 100, dtype=np.float32)
        nyx = np.empty_like(gaussian)
        nyx[:] = [220, 180, 50]
        foreground = np.zeros((21, 21), dtype=bool)
        foreground[6:15, 6:15] = True
        nyx[7:14, 7:14] = [30, 30, 30]
        # 50% foreground coverage, pre-composited by Nyx against its gold proxy.
        nyx[foreground & ~erode_binary_mask(foreground, radius=1)] = [125, 105, 40]

        out = _composite_decontaminated_foreground(
            gaussian,
            nyx,
            foreground,
            radius=1,
        )

        self.assertTrue(np.allclose(out[10, 10], [30, 30, 30], atol=1.0))
        # RGB-only alpha estimation is used as a classifier, not to invent an
        # intermediate color. The confidently mixed pixel returns exactly to
        # the supplied Gaussian/shadow background.
        self.assertTrue(np.array_equal(out[6, 10], gaussian[6, 10]))
        self.assertTrue(np.array_equal(out[0, 0], gaussian[0, 0]))

    def test_foreground_edge_does_not_brighten_fully_covered_object_pixel(self) -> None:
        gaussian = np.empty((21, 21, 3), dtype=np.float32)
        gaussian[:] = [210, 155, 55]
        nyx = np.empty_like(gaussian)
        nyx[:] = [170, 120, 40]
        foreground = np.zeros((21, 21), dtype=bool)
        foreground[6:15, 6:15] = True
        nyx[foreground] = [55, 60, 65]

        out = _composite_decontaminated_foreground(
            gaussian,
            nyx,
            foreground,
            radius=1,
        )

        self.assertTrue(np.allclose(out[6, 10], [55, 60, 65], atol=1.0))

    def test_receiver_surface_boundary_does_not_fade_at_foreground_hole(self) -> None:
        rgb = np.full((71, 71, 3), 220, dtype=np.uint8)
        receiver = np.zeros((71, 71), dtype=bool)
        receiver[8:63, 8:63] = True
        receiver[31:40, 31:40] = False
        rgb[22:49, 22:49] = 70
        surface = np.zeros_like(receiver)
        surface[8:63, 8:63] = True

        hole_faded = shadow_factor_from_receiver_luminance(
            rgb,
            receiver,
            radius=15,
        )
        contact_preserved = shadow_factor_from_receiver_luminance(
            rgb,
            receiver,
            radius=15,
            surface_boundary_mask=surface,
        )

        self.assertGreater(float(hole_faded[30, 35]), 0.95)
        self.assertLess(float(contact_preserved[30, 35]), 0.60)

    def test_dark_foreground_rgb_is_not_mistaken_for_receiver_shadow(self) -> None:
        rgb = np.full((71, 71, 3), 220, dtype=np.uint8)
        receiver = np.zeros((71, 71), dtype=bool)
        receiver[8:63, 8:63] = True
        receiver[31:40, 31:40] = False
        rgb[31:40, 31:40] = 10
        surface = np.zeros_like(receiver)
        surface[8:63, 8:63] = True

        factor = shadow_factor_from_receiver_luminance(
            rgb,
            receiver,
            radius=15,
            surface_boundary_mask=surface,
        )

        self.assertGreater(float(np.min(factor[receiver])), 0.995)

    def test_composite_replaces_only_receiver_pixels(self) -> None:
        rgb = np.full((41, 41, 3), 220, dtype=np.uint8)
        rgb[16:25, 16:25] = 80
        background = np.full((41, 41, 3), 120, dtype=np.uint8)
        mask = np.zeros((41, 41), dtype=bool)
        mask[8:33, 8:33] = True

        out = composite_receiver_shadow(rgb, mask, background, strength=1.0)

        self.assertTrue(np.array_equal(out[0, 0], rgb[0, 0]))
        self.assertFalse(np.array_equal(out[20, 20], rgb[20, 20]))
        self.assertLess(int(out[20, 20, 0]), int(background[20, 20, 0]))

    def test_composite_no_mask_is_no_op(self) -> None:
        rgb = np.full((4, 4, 3), 100, dtype=np.uint8)
        background = np.full((4, 4, 3), 200, dtype=np.uint8)

        out = composite_receiver_shadow(rgb, np.zeros((4, 4), dtype=bool), background)

        self.assertTrue(np.array_equal(out, rgb))

    def test_composite_can_use_live_inpaint_background(self) -> None:
        yy, xx = np.mgrid[:21, :21]
        rgb = np.stack(
            [
                80 + xx * 2,
                90 + yy * 2,
                np.full_like(xx, 130),
            ],
            axis=-1,
        ).astype(np.uint8)
        rgb[8:13, 8:13] = 40
        mask = np.zeros((21, 21), dtype=bool)
        mask[7:14, 7:14] = True

        out = composite_receiver_shadow(rgb, mask, None, strength=0.35)

        self.assertEqual(out.shape, rgb.shape)
        self.assertTrue(np.array_equal(out[0, 0], rgb[0, 0]))
        self.assertFalse(np.array_equal(out[10, 10], rgb[10, 10]))
        self.assertGreater(int(out[10, 10, 0]), int(rgb[10, 10, 0]))

    def test_clean_background_uses_gaussian_renderer_without_moving_entities(self) -> None:
        class Entity:
            idx = 7

            def __init__(self):
                self.set_calls = 0

            def set_pos(self, _value):
                self.set_calls += 1

        entity = Entity()

        class Camera:
            cam_resolution = (5, 5)
            _uses_sensor_backend = False
            _is_recording = False

            def render_rgb(self):
                return np.full((5, 5, 3), 220, dtype=np.uint8)

        class SegCamera:
            _attached_link = None

            def get_transform(self):
                return np.eye(4, dtype=np.float32)

        class GaussianRenderer:
            def __init__(self):
                self.calls = 0

            def render(self, name, pos, rot):
                self.calls += 1
                self.last_call = (name, np.asarray(pos), np.asarray(rot))
                return torch.full((5, 5, 3), 100.0 / 255.0, dtype=torch.float32)

        gaussian = GaussianRenderer()

        env = types.SimpleNamespace(
            cameras={"camera": Camera()},
            entities={"receiver": entity},
            scene=types.SimpleNamespace(segmentation_idx_dict={42: 7}),
        )
        compositor = NyxReceiverShadowCompositor(
            env=env,
            camera_name="camera",
            receiver_names=["receiver"],
            background_path=None,
            clean_rerender=True,
            segmentation_camera=SegCamera(),
            geometry_mode="plane-catcher",
            geometry_renderer=gaussian,
            geometry_camera_name="camera",
            cache_clean_background=True,
        )
        first = compositor._render_clean_background()
        second = compositor._render_clean_background()

        self.assertTrue(torch.allclose(first, torch.full_like(first, 100.0 / 255.0)))
        self.assertIs(first, second)
        self.assertEqual(gaussian.calls, 1)
        self.assertEqual(gaussian.last_call[0], "camera")
        self.assertEqual(entity.set_calls, 0)

    def test_geometry_mode_fails_closed_without_gaussian_background(self) -> None:
        class Camera:
            cam_resolution = (5, 5)
            _uses_sensor_backend = False
            _is_recording = False

            def render_rgb(self):
                return np.full((5, 5, 3), 220, dtype=np.uint8)

        class SegCamera:
            _attached_link = None

            def render(self, **kwargs):
                return None, None, np.full((5, 5), 42, dtype=np.int32), None

        env = types.SimpleNamespace(
            cameras={"camera": Camera()},
            entities={"receiver": types.SimpleNamespace(idx=7)},
            scene=types.SimpleNamespace(segmentation_idx_dict={42: 7}),
        )
        compositor = NyxReceiverShadowCompositor(
            env=env,
            camera_name="camera",
            receiver_names=["receiver"],
            background_path=None,
            clean_rerender=True,
            segmentation_camera=SegCamera(),
            geometry_mode="plane-catcher",
        )
        compositor.install()

        with self.assertRaisesRegex(RuntimeError, "failed closed"):
            env.cameras["camera"].render_rgb()

    def test_native_catcher_transfers_nyx_shadow_without_showing_proxy_color(self) -> None:
        class Camera:
            cam_resolution = (61, 61)
            _uses_sensor_backend = False
            _is_recording = False

            def render_rgb(self):
                rgb = np.full((61, 61, 3), 210, dtype=np.uint8)
                rgb[25:36, 25:36] = 70
                rgb[2:7, 2:7] = [240, 80, 40]
                return rgb

        class SegCamera:
            _attached_link = None

            def render(self, **kwargs):
                segmentation = np.full((61, 61), 42, dtype=np.int32)
                segmentation[2:7, 2:7] = 43
                return None, None, segmentation, None

            def get_transform(self):
                return np.eye(4, dtype=np.float32)

        class GaussianRenderer:
            def render(self, name, pos, rot):
                return torch.full((61, 61, 3), 120.0 / 255.0, dtype=torch.float32)

        env = types.SimpleNamespace(
            cameras={"camera": Camera()},
            entities={
                "receiver": types.SimpleNamespace(idx=7),
                "robot": types.SimpleNamespace(idx=8),
            },
            scene=types.SimpleNamespace(segmentation_idx_dict={42: 7, 43: 8}),
        )
        compositor = NyxReceiverShadowCompositor(
            env=env,
            camera_name="camera",
            receiver_names=["receiver"],
            foreground_names=["robot"],
            background_path=None,
            clean_rerender=True,
            segmentation_camera=SegCamera(),
            geometry_mode="native-catcher",
            geometry_renderer=GaussianRenderer(),
            geometry_camera_name="camera",
        )
        compositor.install()

        out = env.cameras["camera"].render_rgb()

        self.assertTrue(np.array_equal(out[4, 4], np.array([240, 80, 40], dtype=np.uint8)))
        self.assertTrue(np.allclose(out[55, 55], np.array([120, 120, 120]), atol=2.0))
        self.assertLess(int(out[30, 30, 0]), 100)

    def test_plane_catcher_uses_light_depth_and_preserves_foreground(self) -> None:
        class Entity:
            def __init__(self, idx):
                self.idx = idx
                self.pos = torch.zeros((1, 3))

            def get_pos(self):
                return self.pos

            def set_pos(self, value):
                self.pos = value.clone()

        receiver = Entity(7)
        foreground = Entity(8)

        class Camera:
            cam_resolution = (5, 5)
            cam_fov = 90.0
            _uses_sensor_backend = False
            _is_recording = False

            def render_rgb(self):
                value = 100 if float(receiver.pos[0, 2]) < -100.0 else 220
                return np.full((5, 5, 3), value, dtype=np.uint8)

        class SegCamera:
            _attached_link = None

            def render(self, **kwargs):
                segmentation = np.full((5, 5), 42, dtype=np.int32)
                segmentation[0, 0] = 43
                return None, None, segmentation, None

            def get_pos(self):
                return np.array([[0.0, 0.0, 1.0]])

            def get_lookat(self):
                return np.array([[0.0, 0.0, 0.0]])

            def get_up(self):
                return np.array([[0.0, 1.0, 0.0]])

            def get_transform(self):
                return np.eye(4, dtype=np.float32)

        class GaussianRenderer:
            def render(self, name, pos, rot):
                return torch.full((5, 5, 3), 100.0 / 255.0, dtype=torch.float32)

        class LightCamera:
            def __init__(self):
                self.calls = 0

            def render(self, **kwargs):
                self.calls += 1
                depth = np.full((5, 5), np.inf, dtype=np.float32)
                segmentation = np.zeros((5, 5), dtype=np.int32)
                depth[1:4, 1:4] = 1.0
                segmentation[1:4, 1:4] = 43
                return None, depth, segmentation, None

        light = LightCamera()
        footprint = {
            "plane_origin": [0.0, 0.0, 0.0],
            "plane_normal": [0.0, 0.0, 1.0],
            "basis_u": [1.0, 0.0, 0.0],
            "basis_v": [0.0, 1.0, 0.0],
            "uv_lo": [-2.0, -2.0],
            "grid_size": 4.0,
            "occupied_cells_rc": [[0, 0]],
        }
        env = types.SimpleNamespace(
            cameras={"camera": Camera()},
            entities={"receiver": receiver, "robot": foreground},
            scene=types.SimpleNamespace(segmentation_idx_dict={42: 7, 43: 8}),
        )
        compositor = NyxReceiverShadowCompositor(
            env=env,
            camera_name="camera",
            receiver_names=["receiver"],
            foreground_names=["robot"],
            foreground_feather_radius=0,
            background_path=None,
            clean_rerender=True,
            segmentation_camera=SegCamera(),
            geometry_mode="plane-catcher",
            geometry_renderer=GaussianRenderer(),
            geometry_camera_name="camera",
            lighting_footprint=footprint,
            light_camera={
                "camera": light,
                "position": (0.0, 0.0, 2.0),
                "lookat": (0.0, 0.0, 0.0),
                "up": (0.0, 1.0, 0.0),
                "fov": 90.0,
            },
        )
        compositor.install()

        out = env.cameras["camera"].render_rgb()

        self.assertEqual(light.calls, 1)
        self.assertTrue(np.array_equal(out[0, 0], np.array([220, 220, 220], dtype=np.uint8)))
        self.assertLess(int(out[2, 2, 0]), 100)
        self.assertTrue(torch.allclose(receiver.pos, torch.zeros_like(receiver.pos)))

    def _gbuffer_fixture(self, *, size: int = 9):
        class Camera:
            cam_resolution = (size, size)
            cam_fov = 90.0
            _uses_sensor_backend = False
            _is_recording = False

            def render_rgb(self):
                return np.full((size, size, 3), 220, dtype=np.uint8)

        class SegCamera:
            _attached_link = None

            def render(self, **kwargs):
                segmentation = np.full((size, size), 42, dtype=np.int32)
                segmentation[0, 0] = 43
                return None, None, segmentation, None

            def get_pos(self):
                return np.array([[0.0, 0.0, 1.0]])

            def get_lookat(self):
                return np.array([[0.0, 0.0, 0.0]])

            def get_up(self):
                return np.array([[0.0, 1.0, 0.0]])

            def get_transform(self):
                return np.eye(4, dtype=np.float32)

        class GaussianRenderer:
            def __init__(self):
                self.buffer_calls = []

            def render(self, name, pos, rot):
                return torch.full((size, size, 3), 100.0 / 255.0, dtype=torch.float32)

            def render_buffers(self, name, pos, rot, *, subset=None, depth_ratio=0.0):
                self.buffer_calls.append({"subset": subset, "depth_ratio": depth_ratio})
                # Camera at z=1 looking straight down at the plane z=0 with a
                # 90 degree fov: camera-axis depth is exactly 1 everywhere.
                normal = torch.zeros((size, size, 3))
                normal[..., 2] = 1.0
                return {
                    "rgb": torch.zeros((size, size, 3)),
                    "depth": torch.ones((size, size, 1)),
                    "alpha": torch.ones((size, size, 1)),
                    "normal": normal,
                }

        class LightCamera:
            def __init__(self):
                self.calls = 0

            def render(self, **kwargs):
                self.calls += 1
                depth = np.full((64, 64), np.inf, dtype=np.float32)
                segmentation = np.zeros((64, 64), dtype=np.int32)
                depth[24:40, 24:40] = 1.0  # occluder one metre below the light
                segmentation[24:40, 24:40] = 43
                return None, depth, segmentation, None

        footprint = {
            "plane_origin": [0.0, 0.0, 0.0],
            "plane_normal": [0.0, 0.0, 1.0],
            "basis_u": [1.0, 0.0, 0.0],
            "basis_v": [0.0, 1.0, 0.0],
            "boundary_uv": [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        }
        env = types.SimpleNamespace(
            cameras={"camera": Camera()},
            entities={
                "receiver": types.SimpleNamespace(idx=7),
                # A foreground body whose AABB covers world (-0.3..-0.15, 0.15..0.3, z) under
                # the occluder: receivers inside it must never be shadowed.
                "robot": types.SimpleNamespace(
                    idx=8,
                    get_AABB=lambda: torch.tensor([[-0.3, 0.15, -0.05], [-0.15, 0.3, 0.1]]),
                ),
            },
            scene=types.SimpleNamespace(segmentation_idx_dict={42: 7, 43: 8}),
        )
        light = LightCamera()
        renderer = GaussianRenderer()
        holder = {
            "camera": light,
            "position": (0.0, 0.0, 2.0),
            "lookat": (0.0, 0.0, 0.0),
            "up": (0.0, 1.0, 0.0),
            "fov": 90.0,
        }
        compositor = NyxReceiverShadowCompositor(
            env=env,
            camera_name="camera",
            receiver_names=["receiver"],
            foreground_names=["robot"],
            background_path=None,
            clean_rerender=True,
            segmentation_camera=SegCamera(),
            geometry_mode="gaussian-gbuffer",
            geometry_renderer=renderer,
            geometry_camera_name="camera",
            lighting_footprint=footprint,
            light_camera=holder,
            temporal_history_weight=0.5,
            temporal_mode="screen",
        )
        compositor.install()
        return env, compositor, renderer, light, holder

    def test_gaussian_gbuffer_uses_fullscene_buffers_and_preserves_foreground(self) -> None:
        env, compositor, renderer, light, holder = self._gbuffer_fixture()

        out = env.cameras["camera"].render_rgb()

        self.assertEqual(renderer.buffer_calls, [{"subset": None, "depth_ratio": 1.0}])
        self.assertEqual(light.calls, 1)
        self.assertEqual(holder["_compositors"], [compositor])
        # Foreground pixel keeps the Nyx colour; the centre of the table is shadowed.
        self.assertTrue(np.array_equal(out[0, 0], np.array([220, 220, 220], dtype=np.uint8)))
        self.assertLess(int(out[4, 4, 0]), 60)
        # Far corner of the table (inside the light frustum, outside the occluder) stays lit.
        self.assertTrue(np.allclose(out[7, 7], np.array([100, 100, 100]), atol=2.0))
        # Pixel (3, 3) unprojects to world (-0.22, 0.22, 0): under the occluder like the
        # centre pixel, but inside the robot AABB, so it must stay unshadowed.
        self.assertFalse(bool(compositor._prev_raw_valid[3, 3]))
        self.assertTrue(np.allclose(out[3, 3], np.array([100, 100, 100]), atol=2.0))
        self.assertLess(int(out[5, 5, 0]), 60)

        # A second frame from the same static pose reuses the cached G-buffer,
        # is bit-identical before temporal filtering, and feeds the flicker metric.
        out_again = env.cameras["camera"].render_rgb()
        self.assertEqual(len(renderer.buffer_calls), 1)
        self.assertTrue(np.array_equal(out, out_again))
        report = compositor.flicker_report()
        self.assertEqual(report["frames"], 2)
        self.assertEqual(report["frames_static"], 1)
        self.assertEqual(report["flicker_raw"], 0.0)
        self.assertEqual(report["flicker_post"], 0.0)

        compositor.reset_temporal_history()
        self.assertIsNone(compositor._previous_shadow_factor)
        self.assertIsNone(compositor._prev_pose_key)

    def test_refit_light_frustum_updates_camera_and_holder(self) -> None:
        from robotarena360.render.nyx_shadow_composite import collect_foreground_world_points, refit_nyx_shadow_light_frustum

        class LightCamera:
            def __init__(self):
                self.pose = None
                self.fov = None

            def set_pose(self, pos=None, lookat=None, up=None):
                self.pose = (pos, lookat, up)

            def set_params(self, fov=None):
                self.fov = fov

        def link(lo, hi):
            return types.SimpleNamespace(get_AABB=lambda: torch.tensor([[lo, hi]], dtype=torch.float32))

        robot = types.SimpleNamespace(
            idx=8,
            links=[
                link([-0.1, -0.1, 0.0], [0.1, 0.1, 0.4]),
                link([-0.2, -0.2, -2.0], [0.2, 0.2, -1.5]),  # base column far below the table
                link([5.0, 5.0, 0.0], [5.2, 5.2, 0.2]),  # far outside the footprint margin
            ],
        )
        cup = types.SimpleNamespace(idx=9, get_AABB=lambda: torch.tensor([[0.3, 0.2, 0.0], [0.4, 0.3, 0.1]]))
        env = types.SimpleNamespace(entities={"robot": robot, "cup": cup})
        footprint = {
            "plane_origin": [0.0, 0.0, 0.0],
            "basis_u": [1.0, 0.0, 0.0],
            "basis_v": [0.0, 1.0, 0.0],
            "boundary_uv": [[-0.5, -0.4], [0.5, -0.4], [0.5, 0.4], [-0.5, 0.4]],
        }
        points = collect_foreground_world_points(env, ["robot", "cup"], footprint=footprint, z_floor=-0.05)
        self.assertEqual(points.shape, (4 + 8 + 8, 3))

        camera = LightCamera()
        resets = []
        holder = {
            "camera": camera,
            "position": (0.0, 0.0, 3.0),
            "lookat": (0.0, 0.0, 0.0),
            "up": (0.0, 1.0, 0.0),
            "fov": 90.0,
            "_foreground_depth": np.zeros((2, 2)),
            "_depth_consumers": {"camera"},
            "_compositors": [types.SimpleNamespace(reset_temporal_history=lambda: resets.append(1))],
        }
        changed = refit_nyx_shadow_light_frustum(
            env, holder, foreground_names=["robot", "cup"], lighting_footprint=footprint, mode="episode", reason="t"
        )
        self.assertTrue(changed)
        self.assertLess(holder["fov"], 45.0)
        self.assertEqual(camera.fov, holder["fov"])
        self.assertEqual(camera.pose[0], (0.0, 0.0, 3.0))
        self.assertNotIn("_foreground_depth", holder)
        self.assertEqual(holder["_depth_consumers"], set())
        self.assertEqual(holder["_fit_count"], 1)
        self.assertEqual(resets, [1])

        # Adaptive mode keeps a frustum that still contains every point.
        fov_before = holder["fov"]
        self.assertFalse(
            refit_nyx_shadow_light_frustum(
                env, holder, foreground_names=["robot", "cup"], lighting_footprint=footprint, mode="adaptive", reason="t"
            )
        )
        self.assertEqual(holder["fov"], fov_before)
        self.assertEqual(resets, [1])
        # ... and only grows when a new point leaves it.
        env.entities["far"] = types.SimpleNamespace(
            idx=10, get_AABB=lambda: torch.tensor([[0.9, 0.9, 0.0], [1.0, 1.0, 0.5]])
        )
        self.assertTrue(
            refit_nyx_shadow_light_frustum(
                env, holder, foreground_names=["robot", "cup", "far"], lighting_footprint=footprint, mode="adaptive", reason="t"
            )
        )
        self.assertGreater(holder["fov"], fov_before)
        self.assertEqual(resets, [1, 1])

    def test_refit_handles_genesis_without_set_params_and_links_without_collision(self) -> None:
        from robotarena360.render.nyx_shadow_composite import collect_foreground_world_points, refit_nyx_shadow_light_frustum

        class Rasterizer:
            def __init__(self):
                self.updates = []

            def update_camera(self, camera):
                self.updates.append(float(camera.fov))

        class PinnedLightCamera:
            """Genesis 1.2 style: read-only fov property, no set_params."""

            def __init__(self):
                self._fov = 90.0
                self._rasterizer = Rasterizer()
                self.pose = None

            @property
            def fov(self):
                return self._fov

            def set_pose(self, pos=None, lookat=None, up=None):
                self.pose = (pos, lookat, up)

        def raise_no_collision():
            raise RuntimeError("Link has no collision geometries.")

        robot = types.SimpleNamespace(
            idx=8,
            links=[
                types.SimpleNamespace(get_AABB=lambda: torch.tensor([[[-0.1, -0.1, 0.0], [0.1, 0.1, 0.4]]])),
                types.SimpleNamespace(
                    get_AABB=raise_no_collision,
                    get_vAABB=lambda: torch.tensor([[0.2, 0.2, 0.0], [0.3, 0.3, 0.2]]),
                ),
                types.SimpleNamespace(get_AABB=raise_no_collision),
            ],
        )
        env = types.SimpleNamespace(entities={"robot": robot})
        footprint = {
            "plane_origin": [0.0, 0.0, 0.0],
            "basis_u": [1.0, 0.0, 0.0],
            "basis_v": [0.0, 1.0, 0.0],
            "boundary_uv": [[-0.5, -0.4], [0.5, -0.4], [0.5, 0.4], [-0.5, 0.4]],
        }
        points = collect_foreground_world_points(env, ["robot"], footprint=footprint, z_floor=-0.05)
        self.assertEqual(points.shape, (4 + 8 + 8, 3))

        camera = PinnedLightCamera()
        holder = {"camera": camera, "position": (0.0, 0.0, 3.0), "lookat": (0.0, 0.0, 0.0), "up": (0.0, 1.0, 0.0), "fov": 90.0}
        self.assertTrue(
            refit_nyx_shadow_light_frustum(env, holder, foreground_names=["robot"], lighting_footprint=footprint, reason="t")
        )
        self.assertLess(camera.fov, 45.0)
        self.assertEqual(camera.fov, holder["fov"])
        self.assertEqual(camera._rasterizer.updates, [camera.fov])
        self.assertEqual(camera.pose[0], (0.0, 0.0, 3.0))


if __name__ == "__main__":
    unittest.main()
