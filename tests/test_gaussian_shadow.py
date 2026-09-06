import unittest

import numpy as np

from robotarena360.render.gaussian_shadow import (
    build_table_bounce_spot_lights,
    camera_basis,
    composite_shadow_layers,
    erode_binary_mask,
    footprint_mask_from_world_points,
    intersect_rays_with_plane,
    pinhole_rays_world,
    reproject_shadow_history,
    measure_table_bounce_response,
    shadow_factor_from_light_depth,
    temporal_stabilize_shadow,
    unproject_camera_depth,
)


class GaussianShadowTests(unittest.TestCase):
    @staticmethod
    def _plane_points(width: int = 5, height: int = 5) -> np.ndarray:
        origin, rays = pinhole_rays_world(
            width=width,
            height=height,
            fov_y_deg=60.0,
            position=np.array([0.0, 0.0, 1.0]),
            lookat=np.array([0.0, 0.0, 0.0]),
            up=np.array([0.0, 1.0, 0.0]),
        )
        points, _ = intersect_rays_with_plane(
            origin,
            rays,
            plane_origin=np.zeros(3),
            plane_normal=np.array([0.0, 0.0, 1.0]),
        )
        return points

    def test_reprojected_history_clamps_disocclusion_trails(self) -> None:
        current = np.ones((5, 5), dtype=np.float32)
        previous = np.zeros_like(current)
        valid = np.ones_like(current, dtype=bool)
        camera = {
            "position": np.array([0.0, 0.0, 1.0]),
            "lookat": np.array([0.0, 0.0, 0.0]),
            "up": np.array([0.0, 1.0, 0.0]),
            "fov_y_deg": 60.0,
        }
        result = reproject_shadow_history(
            current,
            previous,
            self._plane_points(),
            valid,
            previous_valid_mask=valid,
            previous_camera=camera,
            current_camera=camera,
            history_weight=0.5,
        )
        self.assertTrue(np.array_equal(result, current))

    def test_reprojected_history_rejects_camera_cut(self) -> None:
        current = np.full((5, 5), 0.8, dtype=np.float32)
        previous = np.zeros_like(current)
        valid = np.ones_like(current, dtype=bool)
        previous_camera = {
            "position": np.array([0.0, 0.0, 1.0]),
            "lookat": np.array([0.0, 0.0, 0.0]),
            "up": np.array([0.0, 1.0, 0.0]),
            "fov_y_deg": 60.0,
        }
        current_camera = dict(previous_camera)
        current_camera["position"] = np.array([1.0, 0.0, 1.0])
        result = reproject_shadow_history(
            current,
            previous,
            self._plane_points(),
            valid,
            previous_valid_mask=valid,
            previous_camera=previous_camera,
            current_camera=current_camera,
            history_weight=0.5,
        )
        self.assertTrue(np.array_equal(result, current))

    def test_main_and_wrist_queries_share_world_space_visibility(self) -> None:
        receiver = np.array([[[0.0, 0.0, 0.0]]], dtype=np.float64)
        depth = np.full((5, 5), np.inf, dtype=np.float64)
        depth[2, 2] = 1.0
        factor_a = shadow_factor_from_light_depth(
            receiver,
            depth,
            light_position=np.array([0.0, 0.0, 2.0]),
            light_lookat=np.array([0.0, 0.0, 0.0]),
            light_up=np.array([0.0, 1.0, 0.0]),
            pcf_radius=0,
        )
        factor_b = shadow_factor_from_light_depth(
            receiver.copy(),
            depth,
            light_position=np.array([0.0, 0.0, 2.0]),
            light_lookat=np.array([0.0, 0.0, 0.0]),
            light_up=np.array([0.0, 1.0, 0.0]),
            pcf_radius=0,
        )
        self.assertEqual(float(factor_a[0, 0]), 0.0)
        self.assertTrue(np.array_equal(factor_a, factor_b))

    def test_plane_and_depth_unprojection_reconstruct_same_surface(self) -> None:
        origin, rays = pinhole_rays_world(
            width=3,
            height=3,
            fov_y_deg=60.0,
            position=np.array([0.0, 0.0, 1.0]),
            lookat=np.array([0.0, 0.0, 0.0]),
            up=np.array([0.0, 1.0, 0.0]),
        )
        plane_points, plane_valid = intersect_rays_with_plane(
            origin,
            rays,
            plane_origin=np.zeros(3),
            plane_normal=np.array([0.0, 0.0, 1.0]),
        )
        _, _, forward = camera_basis(origin, np.zeros(3), np.array([0.0, 1.0, 0.0]))
        depth = (plane_points - origin) @ forward
        depth_points, depth_valid = unproject_camera_depth(depth, rays, origin=origin, forward=forward)
        self.assertTrue(np.array_equal(plane_valid, depth_valid))
        self.assertTrue(np.allclose(plane_points[plane_valid], depth_points[depth_valid]))

    def test_concave_grid_footprint_rejects_missing_corner(self) -> None:
        footprint = {
            "plane_origin": [0.0, 0.0, 0.0],
            "basis_u": [1.0, 0.0, 0.0],
            "basis_v": [0.0, 1.0, 0.0],
            "uv_lo": [0.0, 0.0],
            "grid_size": 1.0,
            "occupied_cells_rc": [[0, 0], [1, 0], [1, 1]],
        }
        points = np.array([[[0.5, 0.5, 0.0], [1.5, 0.5, 0.0], [1.5, 1.5, 0.0]]])
        mask = footprint_mask_from_world_points(points, footprint)
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[0, 1])
        self.assertTrue(mask[0, 2])

    def test_compositor_never_changes_outside_receiver_or_foreground(self) -> None:
        clean = np.full((3, 3, 3), 100, dtype=np.uint8)
        bounce = np.full((3, 3, 3), 200, dtype=np.uint8)
        factor = np.ones((3, 3), dtype=np.float32)
        factor[1, 1] = 0.5
        receiver = np.zeros((3, 3), dtype=bool)
        receiver[1, 1] = True
        foreground = np.zeros((3, 3), dtype=bool)
        foreground[0, 0] = True
        out = composite_shadow_layers(clean, bounce, factor, receiver, foreground)
        self.assertTrue(np.array_equal(out[2, 2], clean[2, 2]))
        self.assertEqual(int(out[1, 1, 0]), 50)
        self.assertEqual(int(out[0, 0, 0]), 200)

    def test_temporal_history_only_applies_inside_valid_mask(self) -> None:
        current = np.ones((2, 2), dtype=np.float32)
        previous = np.zeros((2, 2), dtype=np.float32)
        valid = np.array([[True, False], [False, False]])
        result = temporal_stabilize_shadow(current, previous, valid, history_weight=0.5)
        self.assertEqual(float(result[0, 0]), 0.5)
        self.assertEqual(float(result[1, 1]), 1.0)

    def test_depth_confidence_mask_erodes_boundaries(self) -> None:
        mask = np.ones((5, 5), dtype=bool)
        eroded = erode_binary_mask(mask, radius=1)
        self.assertEqual(int(eroded.sum()), 9)
        self.assertTrue(eroded[2, 2])
        self.assertFalse(eroded[0, 0])

    def test_bounce_probe_detects_colored_foreground_response(self) -> None:
        neutral = np.full((4, 4, 3), 100, dtype=np.uint8)
        colored = neutral.copy()
        colored[..., 0] = 150
        metrics = measure_table_bounce_response(neutral, colored, np.ones((4, 4), dtype=bool))
        self.assertTrue(metrics["supported"])
        self.assertGreater(metrics["mean_linear_rgb_delta"][0], 0.0)

    def test_bounce_spot_fallback_uses_table_color(self) -> None:
        footprint = {"vertices_world": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]}
        lights = build_table_bounce_spot_lights(
            footprint,
            {"albedo_linear": [0.7, 0.2, 0.1]},
            total_intensity=4.0,
        )
        self.assertEqual(len(lights), 4)
        self.assertEqual(lights[0]["color"], (0.7, 0.2, 0.1))
        self.assertEqual(sum(light["intensity"] for light in lights), 4.0)


if __name__ == "__main__":
    unittest.main()
