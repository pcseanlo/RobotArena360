import math
import unittest

import numpy as np
import torch

from robotarena360.render.gaussian_shadow_gbuffer import (
    GBufferShadowParams,
    LightFrustum,
    fit_light_frustum,
    flicker_update,
    footprint_world_vertices,
    foreground_world_points_from_aabbs,
    frustum_contains_points,
    gbuffer_receiver_geometry,
    pinhole_rays_torch,
    shadow_factor_gbuffer,
)

LIGHT = LightFrustum(
    position=(0.0, 0.0, 2.0),
    lookat=(0.0, 0.0, 0.0),
    up=(0.0, 1.0, 0.0),
    fov_y_deg=60.0,
    width=128,
    height=128,
)
CAMERA = {"position": (0.0, -1.0, 1.0), "lookat": (0.0, 0.0, 0.0), "up": (0.0, 0.0, 1.0), "fov": 60.0}
IMAGE = (96, 96)


def _sphere_light_depth(center, radius, frustum=LIGHT) -> torch.Tensor:
    """Light-axis depth of a sphere seen from the light; inf elsewhere."""
    origin, rays, forward = pinhole_rays_torch(
        width=frustum.width,
        height=frustum.height,
        fov_y_deg=frustum.fov_y_deg,
        position=frustum.position,
        lookat=frustum.lookat,
        up=frustum.up,
        device="cpu",
    )
    if center is None:
        return torch.full((frustum.height, frustum.width), float("inf"))
    c = torch.tensor(center, dtype=torch.float32)
    oc = origin - c
    b = (rays * oc).sum(-1)
    disc = b * b - ((oc * oc).sum() - radius * radius)
    hit = disc > 0
    t = -b - torch.sqrt(torch.clamp(disc, min=0.0))
    depth = torch.where(hit & (t > 0), t * (rays @ forward), torch.full_like(t, float("inf")))
    return depth


def _plane_gbuffer(height=IMAGE[0], width=IMAGE[1]):
    origin, rays, forward = pinhole_rays_torch(
        width=width,
        height=height,
        fov_y_deg=CAMERA["fov"],
        position=CAMERA["position"],
        lookat=CAMERA["lookat"],
        up=CAMERA["up"],
        device="cpu",
    )
    t = -origin[2] / rays[..., 2]
    depth = t * (rays @ forward)
    alpha = torch.ones_like(depth)
    normal = torch.zeros((height, width, 3))
    normal[..., 2] = 1.0
    return depth, alpha, normal


def _geometry():
    depth, alpha, normal = _plane_gbuffer()
    return gbuffer_receiver_geometry(
        depth,
        alpha,
        normal,
        cam_position=CAMERA["position"],
        cam_lookat=CAMERA["lookat"],
        cam_up=CAMERA["up"],
        fov_y_deg=CAMERA["fov"],
    )


def _pixel_for_point(geometry, target) -> tuple[int, int]:
    points = geometry["points"]
    dist = torch.linalg.norm(points - torch.tensor(target, dtype=torch.float32), dim=-1)
    dist[~geometry["valid"]] = float("inf")
    index = int(torch.argmin(dist))
    return index // points.shape[1], index % points.shape[1]


class GBufferGeometryTests(unittest.TestCase):
    def test_plane_unprojects_to_world_and_keeps_normals(self) -> None:
        geometry = _geometry()
        valid = geometry["valid"]
        self.assertGreater(int(valid.sum()), 0.8 * valid.numel())
        self.assertTrue(torch.allclose(geometry["points"][valid][:, 2], torch.zeros(1), atol=1e-4))
        self.assertTrue(torch.allclose(geometry["normals"][valid][:, 2], torch.ones(1), atol=1e-5))

    def test_receiver_geometry_rejects_edges_and_low_alpha(self) -> None:
        depth, alpha, normal = _plane_gbuffer()
        depth = depth.clone()
        alpha = alpha.clone()
        depth[40:, :] += 0.5  # depth discontinuity along row 40
        alpha[10, 10] = 0.1
        geometry = gbuffer_receiver_geometry(
            depth,
            alpha,
            normal,
            cam_position=CAMERA["position"],
            cam_lookat=CAMERA["lookat"],
            cam_up=CAMERA["up"],
            fov_y_deg=CAMERA["fov"],
        )
        valid = geometry["valid"]
        edge = geometry["edge"]
        self.assertFalse(bool(valid[10, 10]))
        # Depth discontinuities stay valid receivers but are flagged as edges.
        self.assertTrue(bool(valid[39, 48]) and bool(edge[39, 48]))
        self.assertTrue(bool(valid[40, 48]) and bool(edge[40, 48]))
        self.assertTrue(bool(valid[20, 48]) and not bool(edge[20, 48]))
        self.assertTrue(bool(valid[60, 48]) and not bool(edge[60, 48]))
        self.assertFalse(bool(valid[0, :].any()))
        self.assertFalse(bool(valid[:, -1].any()))

    def test_smooth_edge_factor_fills_edges_from_trusted_neighbours(self) -> None:
        from robotarena360.render.gaussian_shadow_gbuffer import points_inside_boxes, smooth_edge_factor

        factor = torch.zeros((5, 5))
        factor[2, 2] = 1.0  # a lit streak caused by an unreliable edge pixel inside a shadow
        edge = torch.zeros((5, 5), dtype=torch.bool)
        edge[2, 2] = True
        valid = torch.ones((5, 5), dtype=torch.bool)
        smoothed = smooth_edge_factor(factor, edge, valid)
        self.assertEqual(float(smoothed[2, 2]), 0.0)
        self.assertEqual(float(smoothed[1, 1]), 0.0)
        # Without trusted neighbours the pixel keeps its own value.
        alone = smooth_edge_factor(factor, torch.ones((5, 5), dtype=torch.bool), valid)
        self.assertEqual(float(alone[2, 2]), 1.0)

        points = torch.zeros((2, 3, 3))
        points[0, 0] = torch.tensor([0.5, 0.5, 0.05])
        points[1, 2] = torch.tensor([0.5, 0.5, 0.30])
        inside = points_inside_boxes(points, [np.array([[0.4, 0.4, 0.0], [0.6, 0.6, 0.1]])], pad=0.01)
        self.assertTrue(bool(inside[0, 0]))
        self.assertFalse(bool(inside[1, 2]))
        self.assertFalse(bool(inside[0, 1]))


class GBufferShadowTests(unittest.TestCase):
    def test_lit_plane_is_acne_free(self) -> None:
        geometry = _geometry()
        result = shadow_factor_gbuffer(
            geometry["points"],
            geometry["normals"],
            geometry["valid"],
            _sphere_light_depth(None, 0.0),
            LIGHT,
        )
        self.assertTrue(torch.all(result["factor"] == 1.0))
        # A thin flat occluder slab at the plane height must also not self-shadow
        # the receiver where it does not cover it (bias sanity on a grazing map).
        depth = _sphere_light_depth(None, 0.0)
        depth[:8, :8] = 1.999  # far corner blocker, essentially on the plane
        result = shadow_factor_gbuffer(
            geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT
        )
        row, col = _pixel_for_point(geometry, (0.0, 0.0, 0.0))
        self.assertEqual(float(result["factor"][row, col]), 1.0)

    def test_sphere_casts_shadow_under_it_only(self) -> None:
        geometry = _geometry()
        depth = _sphere_light_depth((0.0, 0.0, 0.15), 0.1)
        result = shadow_factor_gbuffer(
            geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT
        )
        row, col = _pixel_for_point(geometry, (0.0, 0.0, 0.0))
        self.assertLess(float(result["factor"][row, col]), 0.2)
        row, col = _pixel_for_point(geometry, (0.4, 0.3, 0.0))
        self.assertEqual(float(result["factor"][row, col]), 1.0)
        self.assertTrue(bool(result["valid_light"][row, col]))

    def _transition_width(self, bottom_height: float) -> int:
        geometry = _geometry()
        depth = _sphere_light_depth((0.0, 0.0, bottom_height + 0.1), 0.1)
        result = shadow_factor_gbuffer(
            geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT
        )
        row, _ = _pixel_for_point(geometry, (0.0, 0.0, 0.0))
        line = result["factor"][row]
        return int(((line > 0.05) & (line < 0.95)).sum())

    def test_penumbra_grows_with_occluder_height(self) -> None:
        near = self._transition_width(0.02)
        far = self._transition_width(0.6)
        self.assertGreater(far, near)
        self.assertGreaterEqual(near, 2)

    def test_disabled_pcss_keeps_a_fixed_filter_radius(self) -> None:
        geometry = _geometry()
        params = GBufferShadowParams(light_radius_world=0.0)
        depth = _sphere_light_depth((0.0, 0.0, 0.6 + 0.1), 0.1)
        result = shadow_factor_gbuffer(
            geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT, params
        )
        valid = geometry["valid"] & result["valid_light"]
        self.assertTrue(torch.allclose(result["penumbra_world"][valid], torch.tensor(params.filter_radius_world)))

    def test_normal_smoothing_removes_wrinkle_noise_but_keeps_walls(self) -> None:
        from robotarena360.render.gaussian_shadow_gbuffer import smooth_normals

        depth, alpha, normal = _plane_gbuffer()
        noisy = normal.clone()
        generator = torch.Generator().manual_seed(0)
        noisy[..., :2] = torch.randn(noisy.shape[:2] + (2,), generator=generator) * 0.8
        noisy = noisy / torch.linalg.norm(noisy, dim=-1, keepdim=True)
        geometry = gbuffer_receiver_geometry(
            depth,
            alpha,
            noisy,
            cam_position=CAMERA["position"],
            cam_lookat=CAMERA["lookat"],
            cam_up=CAMERA["up"],
            fov_y_deg=CAMERA["fov"],
        )
        valid = geometry["valid"]
        self.assertGreater(float(geometry["normals"][valid][:, 2].min()), 0.85)
        # A sharp orientation change (wall next to table) survives smoothing.
        wall = torch.zeros((20, 20, 3))
        wall[:, :10, 2] = 1.0
        wall[:, 10:, 0] = 1.0
        smoothed = smooth_normals(wall, torch.ones((20, 20), dtype=torch.bool), radius=2)
        self.assertGreater(float(smoothed[10, 2, 2]), 0.99)
        self.assertGreater(float(smoothed[10, 17, 0]), 0.99)
        self.assertTrue(torch.equal(smooth_normals(wall, torch.ones((20, 20), dtype=torch.bool), radius=0), wall))

    def test_nl_gate_keeps_grazing_surface_unshadowed_and_ignores_normal_sign(self) -> None:
        geometry = _geometry()
        depth = _sphere_light_depth((0.0, 0.0, 0.15), 0.1)
        # Normals perpendicular to each pixel's own light direction: gate -> untouched.
        to_light = torch.tensor(LIGHT.position) - geometry["points"]
        to_light = to_light / torch.linalg.norm(to_light, dim=-1, keepdim=True)
        grazing = torch.cross(to_light, torch.tensor([0.0, 1.0, 0.0]).expand_as(to_light), dim=-1)
        grazing = grazing / torch.clamp(torch.linalg.norm(grazing, dim=-1, keepdim=True), min=1e-8)
        result = shadow_factor_gbuffer(geometry["points"], grazing, geometry["valid"], depth, LIGHT)
        self.assertTrue(torch.all(result["factor"] == 1.0))
        flipped = shadow_factor_gbuffer(geometry["points"], -geometry["normals"], geometry["valid"], depth, LIGHT)
        upright = shadow_factor_gbuffer(geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT)
        self.assertTrue(torch.allclose(flipped["factor"], upright["factor"]))

    def test_static_inputs_are_bitwise_stable(self) -> None:
        geometry = _geometry()
        depth = _sphere_light_depth((0.05, -0.02, 0.2), 0.1)
        first = shadow_factor_gbuffer(geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT)
        second = shadow_factor_gbuffer(geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT)
        self.assertTrue(torch.equal(first["factor"], second["factor"]))

    def test_contact_ao_darkens_only_near_contact(self) -> None:
        geometry = _geometry()
        params = GBufferShadowParams(contact_ao_strength=0.5, light_radius_world=0.0)
        depth = _sphere_light_depth((0.0, 0.0, 0.1005), 0.1)
        result = shadow_factor_gbuffer(
            geometry["points"], geometry["normals"], geometry["valid"], depth, LIGHT, params
        )
        row, col = _pixel_for_point(geometry, (0.0, 0.0, 0.0))
        self.assertLess(float(result["factor"][row, col]), 0.6)
        row, col = _pixel_for_point(geometry, (0.4, 0.3, 0.0))
        self.assertEqual(float(result["factor"][row, col]), 1.0)

    def test_receiver_outside_frustum_stays_lit(self) -> None:
        geometry = _geometry()
        narrow = LightFrustum(LIGHT.position, LIGHT.lookat, LIGHT.up, 10.0, LIGHT.width, LIGHT.height)
        depth = _sphere_light_depth((0.0, 0.0, 0.15), 0.1, narrow)
        result = shadow_factor_gbuffer(geometry["points"], geometry["normals"], geometry["valid"], depth, narrow)
        row, col = _pixel_for_point(geometry, (0.4, 0.3, 0.0))
        self.assertFalse(bool(result["valid_light"][row, col]))
        self.assertEqual(float(result["factor"][row, col]), 1.0)


class FrustumFitTests(unittest.TestCase):
    def test_fit_light_frustum_covers_aabb_corners(self) -> None:
        aabbs = [np.array([[-0.3, -0.2, 0.0], [0.4, 0.5, 0.3]]), np.array([[0.1, -0.6, 0.0], [0.2, -0.5, 0.8]])]
        points = foreground_world_points_from_aabbs(aabbs, pad=0.1)
        self.assertEqual(points.shape, (16, 3))
        lookat, fov, up = fit_light_frustum((0.0, 0.0, 3.0), points, pad_deg=4.0)
        self.assertTrue(frustum_contains_points((0.0, 0.0, 3.0), lookat, fov, points, margin_deg=1.5))
        self.assertLess(fov, 60.0)
        self.assertGreater(fov, 10.0)
        self.assertLess(abs(float(np.dot(up, (lookat - np.array([0.0, 0.0, 3.0]))))), 0.99)

    def test_fit_light_frustum_clamps_and_handles_parallel_up(self) -> None:
        points = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
        lookat, fov, up = fit_light_frustum((0.0, 0.0, 3.0), points, min_fov_deg=12.0, up=(0.0, 0.0, 1.0))
        self.assertEqual(fov, 12.0)
        self.assertTrue(np.allclose(lookat, [0.0, 0.0, 2.0], atol=1e-3))
        self.assertLess(abs(float(np.dot(up, [0.0, 0.0, -1.0]))), 0.99)
        wide = np.array([[-50.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
        _, fov, _ = fit_light_frustum((0.0, 0.0, 3.0), wide, max_fov_deg=120.0)
        self.assertEqual(fov, 120.0)

    def test_footprint_world_vertices_from_uv(self) -> None:
        footprint = {
            "plane_origin": [1.0, 2.0, 0.5],
            "basis_u": [1.0, 0.0, 0.0],
            "basis_v": [0.0, 1.0, 0.0],
            "boundary_uv": [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]],
        }
        vertices = footprint_world_vertices(footprint)
        self.assertTrue(np.allclose(vertices[1], [2.0, 1.0, 0.5]))
        footprint["vertices_world"] = [[9.0, 9.0, 9.0]] * 3
        self.assertTrue(np.allclose(footprint_world_vertices(footprint)[0], [9.0, 9.0, 9.0]))


class NyxShadowRatioTests(unittest.TestCase):
    def test_estimate_nyx_shadow_ratio_recovers_proxy_darkening(self) -> None:
        from robotarena360.render.gaussian_shadow_gbuffer import estimate_nyx_shadow_ratio

        height, width = 120, 160
        factor = np.ones((height, width), dtype=np.float32)
        factor[40:80, 50:110] = 0.0
        proxy = np.ones((height, width), dtype=bool)
        bounce = np.full((height, width, 3), 160.0, dtype=np.float32)
        bounce[40:80, 50:110] *= 0.85  # Nyx darkens its proxy by 15% in the shadow
        ratio = estimate_nyx_shadow_ratio(bounce, proxy, factor)
        self.assertIsNotNone(ratio)
        self.assertAlmostEqual(ratio, 0.85, places=2)
        # Too few shadowed proxy pixels -> no estimate.
        self.assertIsNone(estimate_nyx_shadow_ratio(bounce, proxy, np.ones_like(factor)))
        # Proxy hidden under the shadow (mask false there) -> no estimate either.
        hidden = proxy.copy()
        hidden[40:80, 50:110] = False
        self.assertIsNone(estimate_nyx_shadow_ratio(bounce, hidden, factor))


class FlickerMetricTests(unittest.TestCase):
    def test_flicker_update_counts_pixels_valid_in_both_frames(self) -> None:
        previous = np.ones((4, 4), dtype=np.float32)
        current = np.ones((4, 4), dtype=np.float32)
        current[0, 0] = 0.5
        current[1, 1] = 0.0
        valid = np.ones((4, 4), dtype=bool)
        previous_valid = valid.copy()
        previous_valid[1, 1] = False
        total, count = flicker_update(previous, previous_valid, current, valid)
        self.assertEqual(count, 15)
        self.assertAlmostEqual(total, 0.5, places=6)
        self.assertEqual(flicker_update(None, None, current, valid), (0.0, 0))


if __name__ == "__main__":
    unittest.main()
