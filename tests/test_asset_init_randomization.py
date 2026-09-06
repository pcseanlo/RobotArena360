import json
import math
import os
import tempfile
import unittest

import numpy as np

from robotarena360.physics.asset_init_randomization import (
    GOAL_CONSTRAINTS,
    KeepOn,
    NotInside,
    NotNearRegion,
    NotPastHalf,
    NotStacked,
    ObjectPlacementSpec,
    PlacementRegion,
    RandomizationConfig,
    classify_supports,
    footprint_boundary_world_xy,
    load_placement_region,
    load_row_to_count,
    quat_mul_wxyz,
    resolve_goal_constraints,
    sample_episode_poses,
    yaw_quat_wxyz,
)
from robotarena360.physics.init_collision_guard import BackgroundSupportQuery, quat_wxyz_to_matrix


TABLE_TOP = 0.05


def _box_vertices(cx, cy, half_xy, height, bottom_z=TABLE_TOP):
    hx, hy = half_xy
    verts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for z in (bottom_z, bottom_z + height):
                verts.append([cx + sx * hx, cy + sy * hy, z])
    return np.array(verts, dtype=np.float64)


def _spec(key, count, name, cx, cy, half_xy=(0.04, 0.04), height=0.08, bottom_z=TABLE_TOP, quat=(1, 0, 0, 0)):
    verts = _box_vertices(cx, cy, half_xy, height, bottom_z)
    return ObjectPlacementSpec.from_world_vertices(
        safe_key=key,
        count=count,
        object_name=name,
        vertices_world=verts,
        base_pos=(cx, cy, bottom_z + 0.5 * height),
        base_quat_wxyz=quat,
    )


def _region(x0=0.3, x1=0.9, y0=-0.5, y1=0.5, reach=(0.25, 1.2)):
    polygon = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return PlacementRegion(
        polygon_xy=polygon,
        table_top_z=TABLE_TOP,
        source="test",
        robot_base_xy=(0.0, 0.0),
        reach_min=reach[0],
        reach_max=reach[1],
        bounds_xy=(x0, x1, y0, y1),
    )


def _flat_table_query(x0=0.0, x1=1.5, y0=-1.0, y1=1.0, z=TABLE_TOP):
    tris = np.array(
        [
            [[x0, y0, z], [x1, y0, z], [x1, y1, z]],
            [[x0, y0, z], [x1, y1, z], [x0, y1, z]],
        ],
        dtype=np.float64,
    )
    return BackgroundSupportQuery.from_arrays(tris, footprint_margin=0.01)


def _corners(pose):
    lo, hi = pose.aabb_min, pose.aabb_max
    return np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]], [hi[0], lo[1]]])


class QuaternionTests(unittest.TestCase):
    def test_yaw_only_composition_keeps_up_vector(self) -> None:
        base = np.array([0.7071067811865476, 0.7071067811865476, 0.0, 0.0])  # 90deg about x
        base_up = quat_wxyz_to_matrix(base) @ np.array([0.0, 1.0, 0.0])
        for yaw in (-2.0, -0.3, 0.0, 0.7, 3.0):
            q = quat_mul_wxyz(yaw_quat_wxyz(yaw), base)
            up = quat_wxyz_to_matrix(q) @ np.array([0.0, 1.0, 0.0])
            self.assertAlmostEqual(float(up[2]), float(base_up[2]), places=9)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=9)

    def test_yaw_quat_matches_scipy(self) -> None:
        rot = quat_wxyz_to_matrix(yaw_quat_wxyz(0.5))
        expected = np.array([[math.cos(0.5), -math.sin(0.5), 0], [math.sin(0.5), math.cos(0.5), 0], [0, 0, 1]])
        np.testing.assert_allclose(rot, expected, atol=1e-12)


class RegionTests(unittest.TestCase):
    def test_signed_distance_and_margin(self) -> None:
        region = _region()
        self.assertTrue(region.contains(np.array([[0.6, 0.0]]), 0.1))
        self.assertFalse(region.contains(np.array([[0.32, 0.0]]), 0.05))
        self.assertFalse(region.contains(np.array([[0.2, 0.0]]), 0.0))
        d = region.signed_distance(np.array([[0.6, 0.45], [1.0, 0.0]]))
        self.assertAlmostEqual(float(d[0]), 0.05)
        self.assertAlmostEqual(float(d[1]), -0.1)

    def test_load_region_prefers_physics_footprint_and_plane_fit_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plane = os.path.join(tmp, "plane.json")
            receiver = os.path.join(tmp, "receiver.json")
            with open(plane, "w") as f:
                json.dump(
                    {
                        "selected": {
                            "center": [0.6, 0.0, 0.0],
                            "size": [0.6, 1.0, 0.01],
                            "quat_wxyz": [1, 0, 0, 0],
                            "basis_u": [1, 0, 0],
                            "basis_v": [0, 1, 0],
                            "extents": [0.6, 1.0],
                        }
                    },
                    f,
                )
            with open(receiver, "w") as f:
                json.dump(
                    {
                        "selected": {
                            "footprints": {
                                "physics": {
                                    "vertices_world": [
                                        [0.35, -0.4, 0.05],
                                        [0.85, -0.4, 0.05],
                                        [0.85, 0.4, 0.05],
                                        [0.35, 0.4, 0.05],
                                    ]
                                }
                            }
                        }
                    },
                    f,
                )
            region = load_placement_region(
                table_top_z=0.05,
                robot_name="franka",
                receiver_descriptor_path=receiver,
                plane_fit_descriptor_path=plane,
                reach_cap=0.7,
            )
        self.assertTrue(region.source.startswith("physics_footprint"))
        self.assertEqual(len(region.polygon_xy), 4)
        self.assertAlmostEqual(region.bounds_xy[0], 0.3)
        self.assertAlmostEqual(region.bounds_xy[3], 0.5)
        self.assertEqual(region.reach_max, 0.7)
        self.assertEqual(region.reach_min, 0.30)

    def test_footprint_ring_comes_from_boundary_uv_not_vertex_order(self) -> None:
        # Rotated table basis; vertices_world deliberately scrambled (as in real descriptors).
        c, s = math.cos(0.3), math.sin(0.3)
        u, v = [c, s, 0.0], [-s, c, 0.0]
        ring_uv = [[0.3, -0.5], [0.9, -0.5], [0.9, 0.5], [0.3, 0.5]]
        origin = [0.0, 0.0, 0.05]
        scrambled = [ring_uv[2], ring_uv[0], ring_uv[3], ring_uv[1]]
        footprint = {
            "plane_origin": origin,
            "basis_u": u,
            "basis_v": v,
            "boundary_uv": ring_uv,
            "vertices_world": [[a * c - b * s, a * s + b * c, 0.05] for a, b in scrambled],
        }
        ring = footprint_boundary_world_xy(footprint)
        expected = np.array([[a * c - b * s, a * s + b * c] for a, b in ring_uv])
        np.testing.assert_allclose(ring, expected, atol=1e-12)
        region = PlacementRegion(ring, 0.05, "t", (0.0, 0.0), 0.1, 2.0, (0, 1, -1, 1))
        centre_uv = np.array([0.6, 0.0])
        centre = np.array([[centre_uv[0] * c - centre_uv[1] * s, centre_uv[0] * s + centre_uv[1] * c]])
        self.assertTrue(region.contains(centre, 0.25))
        # Without boundary_uv the convex hull of the scrambled vertices is used.
        del footprint["boundary_uv"]
        hull = footprint_boundary_world_xy(footprint)
        self.assertEqual(len(hull), 4)
        self.assertTrue(PlacementRegion(hull, 0.05, "t", (0.0, 0.0), 0.1, 2.0, (0, 1, -1, 1)).contains(centre, 0.25))

    def test_load_region_requires_a_descriptor(self) -> None:
        with self.assertRaises(ValueError):
            load_placement_region(table_top_z=0.0, robot_name="franka")


class SamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.region = _region()
        self.query = _flat_table_query()
        self.specs = {
            "obj_cup": _spec("obj_cup", 0, "cup", 0.55, 0.15),
            "obj_bowl": _spec("obj_bowl", 1, "bowl", 0.65, -0.15, half_xy=(0.07, 0.07), height=0.06),
            "obj_mallet": _spec("obj_mallet", 2, "mallet", 0.45, -0.3, half_xy=(0.15, 0.05), height=0.05),
        }

    def _sample(self, seed=0, **overrides):
        config = RandomizationConfig(seed=seed, **overrides)
        rng = np.random.default_rng(seed)
        log: list[str] = []
        placed = sample_episode_poses(
            self.specs, self.region, rng, config, background_query=self.query, log=log
        )
        return placed, log, config

    def test_all_generic_constraints_hold(self) -> None:
        for seed in range(6):
            placed, log, config = self._sample(seed=seed, xy_range=0.15, yaw_range_deg=90.0)
            self.assertEqual([p.status for p in placed], ["sampled"] * 3, log)
            for pose in placed:
                self.assertTrue(self.region.contains(_corners(pose), config.table_margin))
                self.assertTrue(self.region.reachable(pose.pos[:2]))
                self.assertLessEqual(abs(pose.yaw_delta_rad), math.radians(90.0) + 1e-9)
                self.assertLessEqual(float(np.linalg.norm(pose.xy_delta)), 0.15 + 1e-9)
                # Rests on the table top.
                self.assertAlmostEqual(float(pose.aabb_min[2]), TABLE_TOP + config.support_clearance, places=6)
                up = quat_wxyz_to_matrix(pose.quat_wxyz) @ np.array([0.0, 0.0, 1.0])
                self.assertAlmostEqual(float(up[2]), 1.0, places=9)
            for i, a in enumerate(placed):
                for b in placed[i + 1 :]:
                    separated = (
                        a.aabb_max[0] + config.min_gap <= b.aabb_min[0]
                        or b.aabb_max[0] + config.min_gap <= a.aabb_min[0]
                        or a.aabb_max[1] + config.min_gap <= b.aabb_min[1]
                        or b.aabb_max[1] + config.min_gap <= a.aabb_min[1]
                    )
                    self.assertTrue(separated, (a.safe_key, b.safe_key))

    def test_table_mode_spreads_over_the_whole_table_and_can_swap_spots(self) -> None:
        centres = {k: [] for k in self.specs}
        for seed in range(12):
            placed, log, config = self._sample(seed=seed, mode="table", yaw_range_deg=180.0)
            self.assertEqual([p.status for p in placed], ["sampled"] * 3, log)
            for pose in placed:
                self.assertTrue(self.region.contains(_corners(pose), config.table_margin))
                self.assertTrue(self.region.reachable(pose.pos[:2]))
                self.assertAlmostEqual(float(pose.aabb_min[2]), TABLE_TOP + config.support_clearance, places=6)
                centres[pose.safe_key].append(pose.pos[:2].copy())
            for i, a in enumerate(placed):
                for b in placed[i + 1 :]:
                    self.assertTrue(
                        a.aabb_max[0] + config.min_gap <= b.aabb_min[0]
                        or b.aabb_max[0] + config.min_gap <= a.aabb_min[0]
                        or a.aabb_max[1] + config.min_gap <= b.aabb_min[1]
                        or b.aabb_max[1] + config.min_gap <= a.aabb_min[1]
                    )
        # Far beyond a 6 cm jitter: the cup ranges over most of the reachable table.
        cup = np.array(centres["obj_cup"])
        self.assertGreater(float(np.ptp(cup[:, 0])), 0.25)
        self.assertGreater(float(np.ptp(cup[:, 1])), 0.4)
        # ... and sometimes lands on the bowl's original side of the table.
        self.assertTrue(np.any(cup[:, 1] < -0.1))

    def test_cluster_mode_stays_near_the_layout_centroid(self) -> None:
        centroid = np.mean([s.base_pos[:2] for s in self.specs.values()], axis=0)
        swapped_sides = 0
        for seed in range(12):
            placed, log, config = self._sample(
                seed=seed, mode="cluster", cluster_radius=0.2, cluster_center_jitter=0.05, yaw_range_deg=180.0
            )
            self.assertEqual([p.status for p in placed], ["sampled"] * 3, log)
            self.assertTrue(any("cluster centre" in line for line in log))
            for pose in placed:
                # nominal radius + centre jitter, or the widened radius if the layout was crowded
                limit = (0.2 if pose.attempts <= config.max_attempts // 2 else 0.4) + 0.05
                self.assertLessEqual(float(np.linalg.norm(pose.pos[:2] - centroid)), limit + 1e-9)
                self.assertTrue(self.region.contains(_corners(pose), config.table_margin))
            cup = next(p for p in placed if p.safe_key == "obj_cup")
            if cup.pos[1] < 0.0:
                swapped_sides += 1
        self.assertGreater(swapped_sides, 0)  # still rearranges, not just jitters

    def test_shuffle_mode_deals_original_positions_to_other_objects(self) -> None:
        originals = {k: s.base_pos[:2] for k, s in self.specs.items()}
        swapped = 0
        for seed in range(10):
            placed, log, config = self._sample(seed=seed, mode="shuffle", xy_range=0.0, yaw_range_deg=0.0)
            for pose in placed:
                self.assertEqual(pose.status, "sampled", log)
                dists = [float(np.linalg.norm(pose.pos[:2] - o)) for o in originals.values()]
                if pose.attempts <= config.max_attempts // 2:
                    # Dealt spot accepted: exactly one of the original spots (no jitter requested).
                    self.assertLess(min(dists), 1e-9)
                else:
                    # Dealt spot infeasible (e.g. the bowl does not fit where the cup was):
                    # fell back to uniform table sampling, still on the table.
                    self.assertTrue(self.region.contains(_corners(pose), config.table_margin))
                if float(np.linalg.norm(pose.pos[:2] - originals[pose.safe_key])) > 1e-6:
                    swapped += 1
        self.assertGreater(swapped, 0)

    def test_same_seed_is_deterministic(self) -> None:
        a, _, _ = self._sample(seed=3)
        b, _, _ = self._sample(seed=3)
        for pa, pb in zip(a, b):
            np.testing.assert_array_equal(pa.pos, pb.pos)
            np.testing.assert_array_equal(pa.quat_wxyz, pb.quat_wxyz)
        c, _, _ = self._sample(seed=4)
        self.assertFalse(all(np.allclose(pa.pos, pc.pos) for pa, pc in zip(a, c)))

    def test_infeasible_region_falls_back_to_original(self) -> None:
        self.region = _region(reach=(0.05, 0.10))  # nothing on the table is reachable
        placed, log, _ = self._sample(seed=0)
        self.assertEqual({p.status for p in placed}, {"fallback_original"})
        for pose in placed:
            np.testing.assert_array_equal(pose.pos, self.specs[pose.safe_key].base_pos)
            self.assertIn("reach", pose.reject_reasons)
        self.assertTrue(any("no valid pose" in line for line in log))

    def test_raised_background_support_is_rejected(self) -> None:
        # A 5 cm-high box on the table where the cup would otherwise land.
        z = TABLE_TOP + 0.05
        bump = np.array(
            [
                [[0.45, 0.05, z], [0.65, 0.05, z], [0.65, 0.25, z]],
                [[0.45, 0.05, z], [0.65, 0.25, z], [0.45, 0.25, z]],
            ]
        )
        base = np.array(
            [
                [[0.0, -1.0, TABLE_TOP], [1.5, -1.0, TABLE_TOP], [1.5, 1.0, TABLE_TOP]],
                [[0.0, -1.0, TABLE_TOP], [1.5, 1.0, TABLE_TOP], [0.0, 1.0, TABLE_TOP]],
            ]
        )
        self.query = BackgroundSupportQuery.from_arrays(np.concatenate([base, bump]), footprint_margin=0.01)
        self.specs = {"obj_cup": _spec("obj_cup", 0, "cup", 0.55, 0.15)}
        # Yaw-only sampling keeps the cup over the bump: every attempt must be rejected.
        placed, log, _ = self._sample(seed=1, xy_range=0.0, max_attempts=10)
        cup = placed[0]
        self.assertEqual(cup.status, "fallback_original", log)
        self.assertGreater(
            cup.reject_reasons.get("raised_support", 0) + cup.reject_reasons.get("penetration", 0), 0
        )
        # With room to move, the cup ends up on the table proper, never on the bump.
        for seed in range(5):
            placed, _, config = self._sample(seed=seed, xy_range=0.25)
            cup = placed[0]
            self.assertEqual(cup.status, "sampled")
            self.assertAlmostEqual(float(cup.aabb_min[2]), TABLE_TOP + config.support_clearance, places=6)
            lo, hi = cup.aabb_min, cup.aabb_max
            on_bump = lo[0] < 0.65 and hi[0] > 0.45 and lo[1] < 0.25 and hi[1] > 0.05
            self.assertFalse(on_bump, (seed, lo, hi))

    def test_stacked_objects_ride_with_their_supporter(self) -> None:
        self.specs["obj_lid"] = _spec("obj_lid", 3, "lid", 0.65, -0.15, half_xy=(0.03, 0.03), height=0.02, bottom_z=TABLE_TOP + 0.06)
        # A plate resting on a thin mat (both essentially at table height) is also a rider.
        self.specs["obj_mat"] = _spec("obj_mat", 4, "mat", 0.6, 0.35, half_xy=(0.12, 0.10), height=0.004)
        self.specs["obj_plate"] = _spec("obj_plate", 5, "plate", 0.58, 0.33, half_xy=(0.04, 0.04), height=0.01, bottom_z=TABLE_TOP + 0.004)
        attached, skipped = classify_supports(self.specs, self.region, RandomizationConfig())
        self.assertEqual(attached, {"obj_lid": "obj_bowl", "obj_plate": "obj_mat"})
        self.assertEqual(skipped, [])
        placed, _, _ = self._sample(seed=2, xy_range=0.1, yaw_range_deg=60.0)
        by_key = {p.safe_key: p for p in placed}
        lid, bowl = by_key["obj_lid"], by_key["obj_bowl"]
        self.assertEqual(lid.status, "attached")
        self.assertEqual(lid.anchor, "obj_bowl")
        self.assertEqual(lid.yaw_delta_rad, bowl.yaw_delta_rad)
        offset = self.specs["obj_lid"].base_pos - self.specs["obj_bowl"].base_pos
        np.testing.assert_allclose(lid.pos - bowl.pos, offset, atol=1e-9)  # zero XY offset → unchanged

    def test_off_table_object_jitters_on_its_own_support(self) -> None:
        # A cloth surface 3 cm below the wooden top, beside the table polygon (y < -0.5).
        cloth_z = TABLE_TOP - 0.03
        cloth = np.array(
            [
                [[0.2, -1.0, cloth_z], [1.0, -1.0, cloth_z], [1.0, -0.5, cloth_z]],
                [[0.2, -1.0, cloth_z], [1.0, -0.5, cloth_z], [0.2, -0.5, cloth_z]],
            ]
        )
        top = np.array(
            [
                [[0.2, -0.5, TABLE_TOP], [1.0, -0.5, TABLE_TOP], [1.0, 1.0, TABLE_TOP]],
                [[0.2, -0.5, TABLE_TOP], [1.0, 1.0, TABLE_TOP], [0.2, 1.0, TABLE_TOP]],
            ]
        )
        self.query = BackgroundSupportQuery.from_arrays(np.concatenate([top, cloth]), footprint_margin=0.01)
        # Load-time collision correction leaves objects a support-clearance above their support.
        self.specs = {
            "obj_bowl": _spec("obj_bowl", 0, "bowl", 0.6, -0.7, half_xy=(0.05, 0.05), height=0.05, bottom_z=cloth_z + 0.0005)
        }
        for seed in range(5):
            placed, log, config = self._sample(seed=seed, xy_range=0.08)
            bowl = placed[0]
            self.assertEqual(bowl.status, "sampled", log)
            self.assertTrue(any("outside the table polygon" in line for line in log))
            self.assertAlmostEqual(float(bowl.aabb_min[2]), cloth_z + config.support_clearance, places=6)
            self.assertLess(float(bowl.aabb_max[1]), -0.5)  # never climbs onto the wooden top
        # A bowl left floating 12 cm above the cloth by load-time placement is still sampled
        # (it drops during warmup, as in stock runs); 30 cm above means a missing support,
        # and the sampler gives up early rather than spending every attempt on raycasts.
        self.specs = {"obj_bowl": _spec("obj_bowl", 0, "bowl", 0.6, -0.7, half_xy=(0.05, 0.05), height=0.05, bottom_z=cloth_z + 0.12)}
        placed, _, _ = self._sample(seed=0, xy_range=0.05)
        self.assertEqual(placed[0].status, "sampled")
        self.assertAlmostEqual(float(placed[0].aabb_min[2]), cloth_z + 0.12, places=6)
        self.specs = {"obj_bowl": _spec("obj_bowl", 0, "bowl", 0.6, -0.7, half_xy=(0.05, 0.05), height=0.05, bottom_z=cloth_z + 0.30)}
        placed, _, _ = self._sample(seed=0, xy_range=0.05)
        self.assertEqual(placed[0].status, "fallback_original")
        self.assertIn("support_height", placed[0].reject_reasons)
        self.assertLess(placed[0].attempts, 40)
        # Without a background query the object is left where it is.
        self.query = None
        placed, log, _ = self._sample(seed=0, xy_range=0.08)
        self.assertEqual(placed[0].status, "frozen_off_table")

    def test_below_surface_distractor_is_left_alone(self) -> None:
        self.specs["obj_ghost"] = _spec("obj_ghost", 4, "ghost", 0.5, 0.0, bottom_z=-1.3)
        placed, _, _ = self._sample(seed=0)
        ghost = [p for p in placed if p.safe_key == "obj_ghost"][0]
        self.assertEqual(ghost.status, "skipped_below_surface")
        np.testing.assert_array_equal(ghost.pos, self.specs["obj_ghost"].base_pos)


class GoalConstraintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.region = _region()
        self.query = _flat_table_query()

    def _run(self, specs, constraints, seed=0, **overrides):
        config = RandomizationConfig(seed=seed, **overrides)
        log: list[str] = []
        placed = sample_episode_poses(
            specs,
            self.region,
            np.random.default_rng(seed),
            config,
            background_query=self.query,
            goal_constraints=constraints,
            log=log,
        )
        return {p.safe_key: p for p in placed}, log, config

    def test_not_inside_keeps_actor_out_of_receptacle(self) -> None:
        specs = {
            "obj_bowl": _spec("obj_bowl", 0, "bowl", 0.6, 0.0, half_xy=(0.08, 0.08), height=0.06),
            "obj_block": _spec("obj_block", 1, "block", 0.6, 0.12, half_xy=(0.02, 0.02), height=0.04),
        }
        constraints = [(NotInside(1, 0), {"actor": "obj_block", "receptacle": "obj_bowl"})]
        for seed in range(8):
            by_key, _, config = self._run(specs, constraints, seed=seed, xy_range=0.25)
            block, bowl = by_key["obj_block"], by_key["obj_bowl"]
            self.assertEqual(block.status, "sampled")
            c = block.pos[:2]
            inside = (
                bowl.aabb_min[0] - config.goal_margin <= c[0] <= bowl.aabb_max[0] + config.goal_margin
                and bowl.aabb_min[1] - config.goal_margin <= c[1] <= bowl.aabb_max[1] + config.goal_margin
            )
            self.assertFalse(inside)

    def test_not_past_half_respects_v2_half_line(self) -> None:
        # droid4-like: single mug near the midline, goal = right (-y) past 15% of the half.
        specs = {"obj_mug": _spec("obj_mug", 0, "mug", 0.6, -0.05)}
        constraints = [(NotPastHalf(0, "right", 0.15), {"actor": "obj_mug"})]
        x0, x1, y0, y1 = self.region.bounds_xy
        boundary = 0.5 * (y0 + y1) - 0.15 * 0.5 * (y1 - y0)
        for seed in range(10):
            by_key, _, config = self._run(specs, constraints, seed=seed, xy_range=0.3)
            mug = by_key["obj_mug"]
            self.assertEqual(mug.status, "sampled")
            self.assertGreaterEqual(float(mug.pos[1]), boundary + 0.03 + config.goal_margin - 1e-9)

    def test_not_near_region_keeps_distance(self) -> None:
        specs = {"obj_mug": _spec("obj_mug", 0, "mug", 0.6, 0.3)}
        constraints = [(NotNearRegion(0, (0.25, 0.80), (-0.60, -0.10), 0.15), {"actor": "obj_mug"})]
        for seed in range(6):
            by_key, _, config = self._run(specs, constraints, seed=seed, xy_range=0.5)
            c = by_key["obj_mug"].pos[:2]
            dy = max(-0.60 - c[1], c[1] - (-0.10), 0.0)
            dx = max(0.25 - c[0], c[0] - 0.80, 0.0)
            self.assertGreaterEqual(math.hypot(dx, dy), 0.15 + config.goal_margin - 1e-9)

    def test_keep_on_moves_towel_with_mat(self) -> None:
        specs = {
            "obj_mat": _spec("obj_mat", 1, "mat", 0.6, 0.0, half_xy=(0.15, 0.1), height=0.005),
            "obj_towel": _spec("obj_towel", 2, "towel", 0.55, 0.02, half_xy=(0.05, 0.05), height=0.01, bottom_z=TABLE_TOP + 0.005),
        }
        constraints = [(KeepOn(2, 1), {"actor": "obj_towel", "support": "obj_mat"})]
        by_key, _, _ = self._run(specs, constraints, seed=1, xy_range=0.1, yaw_range_deg=45.0)
        mat, towel = by_key["obj_mat"], by_key["obj_towel"]
        self.assertEqual(towel.status, "attached")
        self.assertEqual(towel.anchor, "obj_mat")
        self.assertEqual(towel.yaw_delta_rad, mat.yaw_delta_rad)
        # The towel's offset from the mat is the original offset rotated by the shared yaw.
        c, s = math.cos(mat.yaw_delta_rad), math.sin(mat.yaw_delta_rad)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        expected = mat.pos + rot @ (specs["obj_towel"].base_pos - specs["obj_mat"].base_pos)
        np.testing.assert_allclose(towel.pos, expected, atol=1e-9)

    def test_not_stacked_detaches_a_pre_stacked_pair(self) -> None:
        specs = {
            "obj_bowl": _spec("obj_bowl", 1, "bowl", 0.6, 0.0, half_xy=(0.08, 0.08), height=0.06),
            "obj_cup": _spec("obj_cup", 0, "cup", 0.6, 0.0, half_xy=(0.03, 0.03), height=0.08, bottom_z=TABLE_TOP + 0.06),
        }
        constraints = [(NotStacked(0, 1), {"a": "obj_cup", "b": "obj_bowl"})]
        by_key, log, config = self._run(specs, constraints, seed=0, xy_range=0.3)
        self.assertTrue(any("starts stacked" in line for line in log))
        cup, bowl = by_key["obj_cup"], by_key["obj_bowl"]
        self.assertEqual(cup.status, "sampled")
        self.assertAlmostEqual(float(cup.aabb_min[2]), TABLE_TOP + config.support_clearance, places=6)
        separated = (
            cup.aabb_max[0] + config.goal_margin <= bowl.aabb_min[0]
            or bowl.aabb_max[0] + config.goal_margin <= cup.aabb_min[0]
            or cup.aabb_max[1] + config.goal_margin <= bowl.aabb_min[1]
            or bowl.aabb_max[1] + config.goal_margin <= cup.aabb_min[1]
        )
        self.assertTrue(separated)

    def test_ignore_goal_constraints_flag(self) -> None:
        specs = {"obj_mug": _spec("obj_mug", 0, "mug", 0.6, -0.4)}
        constraints = [(NotPastHalf(0, "right", 0.15), {"actor": "obj_mug"})]
        by_key, _, _ = self._run(specs, constraints, seed=0, xy_range=0.0)
        self.assertEqual(by_key["obj_mug"].status, "fallback_original")
        by_key, _, _ = self._run(specs, constraints, seed=0, xy_range=0.0, ignore_goal_constraints=True)
        self.assertEqual(by_key["obj_mug"].status, "sampled")

    def test_resolve_maps_rows_through_counts_and_warns_on_unknown_scene(self) -> None:
        specs = {"obj_a": _spec("obj_a", 5, "bowl", 0.6, 0.0), "obj_b": _spec("obj_b", 7, "block", 0.5, 0.2)}
        resolved, warnings = resolve_goal_constraints("droid2", specs, row_to_count={0: 5, 2: 7})
        self.assertEqual(resolved, [(NotInside(2, 0), {"actor": "obj_b", "receptacle": "obj_a"})])
        self.assertEqual(warnings, [])
        resolved, warnings = resolve_goal_constraints("droid2", specs, row_to_count={0: 5})
        self.assertEqual(resolved, [])
        self.assertTrue(warnings and "not spawned" in warnings[0])
        resolved, warnings = resolve_goal_constraints("nonexistent", specs)
        self.assertEqual(resolved, [])
        self.assertTrue(warnings and "no goal constraints" in warnings[0])

    def test_goal_table_matches_scene_metadata_when_available(self) -> None:
        root = "/home/pangchil/user_data/scene_generation/data/DROID"
        expected_names = {
            "droid2": {2: "stuffed tiger", 0: "black bowl"},
            "droid69": {0: "orange cup", 1: "black bowl"},
            "droid820": {0: "black bowl", 2: "red block", 3: "green block", 4: "yellow block"},
            "droid1142": {1: "orange cup", 0: "black bowl"},
            "droid45": {2: "cloth", 1: "placemat"},
            "droid34": {3: "black mug"},
        }
        checked = 0
        for scene, names in expected_names.items():
            path = os.path.join(root, scene, "masks", "physical_properties.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                rows = json.load(f)
            for row, name in names.items():
                self.assertEqual(rows[row]["object_name"], name, (scene, row))
            self.assertEqual(load_row_to_count(os.path.join(root, scene)), {i: i for i in range(len(rows))})
            checked += 1
        if checked == 0:
            self.skipTest("scene metadata root not available")
        self.assertEqual(len(GOAL_CONSTRAINTS), 21)


if __name__ == "__main__":
    unittest.main()
