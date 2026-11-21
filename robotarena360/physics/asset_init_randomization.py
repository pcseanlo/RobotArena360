"""Semantically constrained per-episode randomization of scene-object initial poses.

Used by ``robotarena360/evaluator.py --asset-init-randomization``.  The module is
deliberately free of ``eden``/``genesis`` imports so it can be unit-tested outside the
simulator container; it only relies on numpy, scipy (through ``init_collision_guard``)
and trimesh (to read object meshes once at load time).

What the sampler guarantees for every accepted pose
---------------------------------------------------
* Orientation is changed by a yaw about world +z only, composed on top of the optimized
  (upright) orientation, so a cup or bowl can never end up on its side or upside down.
* The object's XY footprint stays inside the fitted table-top polygon (with a margin) and
  its centre stays inside the robot's reachable annulus.
* The object rests on the table: z is re-derived with the same background support query
  used by the evaluator at load time, and a sample is rejected if it would rest on a
  raised background feature or penetrate one.
* Objects never interpenetrate each other (XY AABB separation ≥ ``min_gap``).
* Objects that originally rest on another object (stacked, or a towel on a mat) move
  rigidly with their supporter; objects spawned below the table (inert distractors) are
  left untouched.
* The task's success condition is not already satisfied at t0: per-scene goal-region
  constraints transcribed from ``manip-eureka-droid/v2/tasks/<scene>.py`` reject e.g. a
  block starting inside the bowl, a mug already on the "left side of the table", or a cup
  hovering over the pour target.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Union

import numpy as np

from robotarena360.physics.init_collision_guard import (
    DEFAULT_GLB_FRONT,
    DEFAULT_GLB_UP,
    BackgroundSupportQuery,
    align_up_and_front,
    corrected_init_position,
    load_combined_mesh,
    quat_wxyz_to_matrix,
    transform_vertices,
)


# ---------------------------------------------------------------------------
# Small quaternion helpers (wxyz, Hamilton product; same convention as the evaluator's
# ``quat_mul_np`` / ``quat_z_rot``).
# ---------------------------------------------------------------------------
def quat_mul_wxyz(q1, q2) -> np.ndarray:
    w1, x1, y1, z1 = np.asarray(q1, dtype=np.float64).reshape(4)
    w2, x2, y2, z2 = np.asarray(q2, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def yaw_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = 0.5 * float(yaw_rad)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def yaw_matrix(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Table-top placement region
# ---------------------------------------------------------------------------
def _polygon_signed_distance(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Signed distance from points to a simple polygon boundary; positive inside."""
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    a = poly
    b = np.roll(poly, -1, axis=0)
    edge = b - a
    edge_len2 = np.maximum(np.einsum("ij,ij->i", edge, edge), 1e-18)
    # Distance to each edge segment.
    rel = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("pij,ij->pi", rel, edge) / edge_len2[None, :], 0.0, 1.0)
    closest = a[None, :, :] + t[:, :, None] * edge[None, :, :]
    dist = np.linalg.norm(pts[:, None, :] - closest, axis=-1).min(axis=1)
    # Even-odd ray casting for containment.
    inside = np.zeros(len(pts), dtype=bool)
    for i in range(len(poly)):
        xi, yi = a[i]
        xj, yj = b[i]
        cond = (yi > pts[:, 1]) != (yj > pts[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            x_int = (xj - xi) * (pts[:, 1] - yi) / (yj - yi + 1e-18) + xi
        inside ^= cond & (pts[:, 0] < x_int)
    return np.where(inside, dist, -dist)


def _box_corners_xy(center, size, quat_wxyz=None, basis_u=None, basis_v=None, extents=None) -> np.ndarray:
    center = np.asarray(center, dtype=np.float64).reshape(3)
    if basis_u is not None and basis_v is not None and extents is not None:
        u = np.asarray(basis_u, dtype=np.float64).reshape(3)[:2]
        v = np.asarray(basis_v, dtype=np.float64).reshape(3)[:2]
        hu, hv = 0.5 * np.asarray(extents, dtype=np.float64).reshape(-1)[:2]
        signs = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]], dtype=np.float64)
        return center[None, :2] + signs[:, :1] * hu * u[None, :] + signs[:, 1:] * hv * v[None, :]
    size = np.asarray(size, dtype=np.float64).reshape(3)
    half = 0.5 * size
    corners_local = np.array(
        [[sx * half[0], sy * half[1], 0.0] for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))],
        dtype=np.float64,
    )
    if quat_wxyz is not None:
        rot = quat_wxyz_to_matrix(quat_wxyz)
        corners_local = corners_local @ rot.T
    return corners_local[:, :2] + center[None, :2]


def footprint_boundary_world_xy(footprint: dict) -> np.ndarray | None:
    """Ordered world-XY ring of a v2 ``support_aligned_polygon`` footprint.

    ``vertices_world`` in those descriptors is a triangle-mesh vertex list, *not* a ring;
    the ordered outline is ``boundary_uv`` in the plane basis (``plane_origin`` +
    ``u·basis_u`` + ``v·basis_v``). Falls back to the convex hull of ``vertices_world``
    when the boundary is missing.
    """
    boundary = np.asarray(footprint.get("boundary_uv") or [], dtype=np.float64)
    basis_u = footprint.get("basis_u")
    basis_v = footprint.get("basis_v")
    if boundary.ndim == 2 and boundary.shape[1] == 2 and len(boundary) >= 3 and basis_u and basis_v:
        origin = np.asarray(footprint.get("plane_origin") or (0.0, 0.0, 0.0), dtype=np.float64)[:2]
        u = np.asarray(basis_u, dtype=np.float64)[:2]
        v = np.asarray(basis_v, dtype=np.float64)[:2]
        return origin[None, :] + boundary[:, :1] * u[None, :] + boundary[:, 1:] * v[None, :]
    vertices = np.asarray(footprint.get("vertices_world") or [], dtype=np.float64)
    if vertices.ndim == 2 and vertices.shape[1] == 3 and len(vertices) >= 3:
        return _convex_hull_xy(vertices[:, :2])
    return None


def _convex_hull_xy(points: np.ndarray) -> np.ndarray:
    """Monotone-chain convex hull (counter-clockwise), no scipy dependency."""
    pts = sorted({(float(p[0]), float(p[1])) for p in np.asarray(points, dtype=np.float64)})
    if len(pts) < 3:
        return np.asarray(pts, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


ROBOT_BASE_XY = {
    "franka": (0.0, 0.0),
    "widowx": (0.0, 0.028),
}
ROBOT_REACH_DEFAULTS = {
    # Franka's kinematic limit is ~0.85 m; keep initial placements comfortably inside it so
    # the sampler never parks an object at the boundary of what the arm can reach.
    "franka": (0.30, 0.75),
    "widowx": (0.12, 0.45),
}


@dataclass(frozen=True)
class PlacementRegion:
    """Where objects may be initialised: table-top polygon ∩ robot reach annulus."""

    polygon_xy: np.ndarray  # (K, 2) world XY
    table_top_z: float
    source: str
    robot_base_xy: tuple[float, float]
    reach_min: float
    reach_max: float
    bounds_xy: tuple[float, float, float, float]  # (x0, x1, y0, y1) world-axis envelope

    def signed_distance(self, points_xy) -> np.ndarray:
        return _polygon_signed_distance(self.polygon_xy, points_xy)

    def contains(self, points_xy, margin: float = 0.0) -> bool:
        return bool(np.all(self.signed_distance(points_xy) >= float(margin)))

    def reachable(self, center_xy) -> bool:
        d = float(np.hypot(*(np.asarray(center_xy, dtype=np.float64)[:2] - np.asarray(self.robot_base_xy))))
        return self.reach_min <= d <= self.reach_max

    def envelope(self) -> tuple[float, float, float, float]:
        return self.bounds_xy

    def describe(self) -> str:
        x0, x1, y0, y1 = self.bounds_xy
        return (
            f"source={self.source} top_z={self.table_top_z:.4f} "
            f"envelope=x[{x0:.3f},{x1:.3f}] y[{y0:.3f},{y1:.3f}] "
            f"reach=[{self.reach_min:.2f},{self.reach_max:.2f}]m about {self.robot_base_xy}"
        )


def load_placement_region(
    *,
    table_top_z: float,
    robot_name: str,
    receiver_descriptor_path: str | None = None,
    plane_fit_descriptor_path: str | None = None,
    reach_min: float | None = None,
    reach_max: float | None = None,
    reach_cap: float | None = None,
) -> PlacementRegion:
    """Build the region from the v2 physics footprint (preferred) or the plane-fit box.

    ``bounds_xy`` (used by "left/right side of the table" goal tests) always comes from the
    plane-fit ``selected`` box when available, mirroring ``Surface.bounds_xy`` in the v2
    evaluation kit, so the half-line matches the one the scorer uses.
    """
    polygon = None
    source = "none"
    plane_bounds = None

    if plane_fit_descriptor_path and os.path.exists(plane_fit_descriptor_path):
        with open(plane_fit_descriptor_path, encoding="utf-8") as handle:
            selected = json.load(handle).get("selected") or {}
        if selected:
            corners = _box_corners_xy(
                selected["center"],
                selected.get("size", (0.0, 0.0, 0.0)),
                quat_wxyz=selected.get("quat_wxyz"),
                basis_u=selected.get("basis_u"),
                basis_v=selected.get("basis_v"),
                extents=selected.get("extents"),
            )
            plane_bounds = (
                float(corners[:, 0].min()),
                float(corners[:, 0].max()),
                float(corners[:, 1].min()),
                float(corners[:, 1].max()),
            )
            polygon = corners
            source = f"plane_fit:{os.path.basename(plane_fit_descriptor_path)}"

    if receiver_descriptor_path and os.path.exists(receiver_descriptor_path):
        with open(receiver_descriptor_path, encoding="utf-8") as handle:
            selected = json.load(handle).get("selected") or {}
        footprint = (selected.get("footprints") or {}).get("physics") or {}
        ring = footprint_boundary_world_xy(footprint)
        if ring is not None:
            polygon = ring
            source = f"physics_footprint:{os.path.basename(receiver_descriptor_path)}"

    if polygon is None:
        raise ValueError(
            "asset-init randomization needs an operation-surface descriptor "
            "(plane-fit JSON or v2 receiver JSON with a physics footprint)."
        )

    if plane_bounds is None:
        plane_bounds = (
            float(polygon[:, 0].min()),
            float(polygon[:, 0].max()),
            float(polygon[:, 1].min()),
            float(polygon[:, 1].max()),
        )

    robot_key = str(robot_name).lower()
    base_xy = ROBOT_BASE_XY.get(robot_key, (0.0, 0.0))
    default_min, default_max = ROBOT_REACH_DEFAULTS.get(robot_key, (0.2, 0.8))
    r_min = float(default_min if reach_min is None else reach_min)
    r_max = float(default_max if reach_max is None else reach_max)
    if reach_cap is not None and np.isfinite(reach_cap):
        r_max = min(r_max, float(reach_cap))
    if r_min < 0.0 or r_max <= r_min:
        raise ValueError(f"invalid reach annulus [{r_min}, {r_max}]")

    return PlacementRegion(
        polygon_xy=np.asarray(polygon, dtype=np.float64),
        table_top_z=float(table_top_z),
        source=source,
        robot_base_xy=(float(base_xy[0]), float(base_xy[1])),
        reach_min=r_min,
        reach_max=r_max,
        bounds_xy=plane_bounds,
    )


# ---------------------------------------------------------------------------
# Per-object geometry captured at load time
# ---------------------------------------------------------------------------
@dataclass
class ObjectPlacementSpec:
    """Everything needed to re-pose one object without touching the simulator."""

    safe_key: str
    count: int
    object_name: str
    base_pos: np.ndarray  # (3,) world, after load-time collision correction
    base_quat_wxyz: np.ndarray  # (4,)
    # Vertices/faces in the *base-oriented* frame centred on ``base_pos``: world vertices
    # of the optimized pose minus ``base_pos``. A candidate pose applies a yaw rotation
    # about +z to these and adds the new position.
    centered_vertices: np.ndarray  # (N, 3)
    faces: np.ndarray | None = None  # (M, 3) int
    asset_file: str = ""
    scale: float = 1.0

    @classmethod
    def from_asset(
        cls,
        *,
        safe_key: str,
        count: int,
        object_name: str,
        asset_file: str,
        scale: float,
        base_pos,
        base_quat_wxyz,
        mesh_up=DEFAULT_GLB_UP,
        mesh_front=DEFAULT_GLB_FRONT,
        max_vertices: int = 1500,
    ) -> "ObjectPlacementSpec":
        mesh = load_combined_mesh(asset_file)
        import_rot = align_up_and_front(np.asarray(mesh_up), np.asarray(mesh_front))
        base_pos_arr = np.asarray(base_pos, dtype=np.float64).reshape(3)
        world = transform_vertices(
            np.asarray(mesh.vertices, dtype=np.float64),
            scale=scale,
            root_pos=base_pos_arr,
            root_quat_wxyz=base_quat_wxyz,
            mesh_import_rot=import_rot,
        )
        faces = np.asarray(getattr(mesh, "faces", np.empty((0, 3), dtype=np.int64)), dtype=np.int64)
        spec = cls(
            safe_key=safe_key,
            count=int(count),
            object_name=str(object_name),
            base_pos=base_pos_arr,
            base_quat_wxyz=np.asarray(base_quat_wxyz, dtype=np.float64).reshape(4),
            centered_vertices=world - base_pos_arr[None, :],
            faces=faces if faces.size else None,
            asset_file=asset_file,
            scale=float(scale),
        )
        return spec.subsampled(max_vertices)

    def subsampled(self, max_vertices: int, *, bottom_slab: float = 0.02, seed: int = 0) -> "ObjectPlacementSpec":
        """Cap the vertex count used for per-attempt raycasts (deterministic subsample).

        The full bottom slab (support contacts) is always kept up to half the budget;
        the remainder is drawn uniformly from the rest of the mesh. Faces are dropped
        when subsampling because their indices no longer apply.
        """
        verts = self.centered_vertices
        if max_vertices <= 0 or len(verts) <= max_vertices:
            return self
        rng = np.random.default_rng(seed)
        min_z = float(verts[:, 2].min())
        bottom_idx = np.flatnonzero(verts[:, 2] <= min_z + max(0.0, bottom_slab))
        other_idx = np.flatnonzero(verts[:, 2] > min_z + max(0.0, bottom_slab))
        keep_bottom = min(len(bottom_idx), max(max_vertices // 2, 1))
        if keep_bottom < len(bottom_idx):
            bottom_idx = rng.choice(bottom_idx, size=keep_bottom, replace=False)
        keep_other = max(max_vertices - len(bottom_idx), 0)
        if keep_other < len(other_idx):
            other_idx = rng.choice(other_idx, size=keep_other, replace=False)
        # Always retain the extreme vertices so the AABB is unchanged.
        extremes = np.concatenate([verts.argmin(axis=0), verts.argmax(axis=0)])
        idx = np.unique(np.concatenate([bottom_idx, other_idx, extremes]))
        return ObjectPlacementSpec(
            safe_key=self.safe_key,
            count=self.count,
            object_name=self.object_name,
            base_pos=self.base_pos,
            base_quat_wxyz=self.base_quat_wxyz,
            centered_vertices=verts[idx],
            faces=None,
            asset_file=self.asset_file,
            scale=self.scale,
        )

    @classmethod
    def from_world_vertices(
        cls,
        *,
        safe_key: str,
        count: int,
        object_name: str,
        vertices_world,
        base_pos,
        base_quat_wxyz,
        faces=None,
        asset_file: str = "",
        scale: float = 1.0,
    ) -> "ObjectPlacementSpec":
        base_pos_arr = np.asarray(base_pos, dtype=np.float64).reshape(3)
        verts = np.asarray(vertices_world, dtype=np.float64).reshape(-1, 3)
        return cls(
            safe_key=safe_key,
            count=int(count),
            object_name=str(object_name),
            base_pos=base_pos_arr,
            base_quat_wxyz=np.asarray(base_quat_wxyz, dtype=np.float64).reshape(4),
            centered_vertices=verts - base_pos_arr[None, :],
            faces=None if faces is None else np.asarray(faces, dtype=np.int64),
            asset_file=asset_file,
            scale=float(scale),
        )

    # -- geometry -----------------------------------------------------------
    @property
    def base_min_z(self) -> float:
        return float(self.base_pos[2] + self.centered_vertices[:, 2].min())

    @property
    def base_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        return self.world_aabb(self.base_pos, 0.0)

    def world_vertices(self, pos, yaw_rad: float) -> np.ndarray:
        rot = yaw_matrix(yaw_rad)
        return self.centered_vertices @ rot.T + np.asarray(pos, dtype=np.float64).reshape(1, 3)

    def world_aabb(self, pos, yaw_rad: float) -> tuple[np.ndarray, np.ndarray]:
        verts = self.world_vertices(pos, yaw_rad)
        return verts.min(axis=0), verts.max(axis=0)

    def world_points(self, pos, yaw_rad: float, bottom_slab: float):
        """Mirror ``mesh_world_vertices_and_contact_points`` for a candidate pose."""
        verts = self.world_vertices(pos, yaw_rad)
        aabb_min = verts.min(axis=0)
        aabb_max = verts.max(axis=0)
        slab = max(0.0, float(bottom_slab))
        contact = verts[verts[:, 2] <= float(aabb_min[2]) + slab]
        collision = verts
        if self.faces is not None and self.faces.size:
            tri = verts[self.faces]
            centroids = tri.mean(axis=1)
            bottom = centroids[tri[:, :, 2].min(axis=1) <= float(aabb_min[2]) + slab]
            if bottom.size:
                contact = np.concatenate([contact, bottom], axis=0)
            collision = np.concatenate([verts, centroids], axis=0)
        if contact.size == 0:
            contact = verts
        return verts, contact, collision, aabb_min, aabb_max


# ---------------------------------------------------------------------------
# Goal-region constraints (transcribed from manip-eureka-droid/v2/tasks/<scene>.py)
# ---------------------------------------------------------------------------
DIRECTIONS_XY = {
    "forward": np.array([1.0, 0.0]),
    "back": np.array([-1.0, 0.0]),
    "left": np.array([0.0, 1.0]),
    "right": np.array([0.0, -1.0]),
}


@dataclass(frozen=True)
class NotInside:
    """Actor must not start inside/over the receptacle (``place_in``/``pour``/``scrub``)."""

    actor: int
    receptacle: int


@dataclass(frozen=True)
class NotStacked:
    """Neither object may start on top of / nested in the other (``stack``)."""

    a: int
    b: int


@dataclass(frozen=True)
class NotPastHalf:
    """Actor centre must not already be past ``fraction`` of the half-table in ``direction``.

    Mirrors ``in_half(actor, direction, fraction)``: boundary = mid + sign·fraction·half on
    the plane-fit envelope; the strict curve is zero for signed ≤ −0.03.
    """

    actor: int
    direction: str
    fraction: float
    band: float = 0.03


@dataclass(frozen=True)
class NotNearRegion:
    """Actor centre must stay farther than ``distance`` from a static world rectangle."""

    actor: int
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    distance: float


@dataclass(frozen=True)
class KeepOn:
    """Actor rides on ``support`` (a towel on its mat): it is moved rigidly with it."""

    actor: int
    support: int


GoalConstraint = Union[NotInside, NotStacked, NotPastHalf, NotNearRegion, KeepOn]

# Object indices are rows of ``masks/physical_properties.json`` (v2 SPEC §1.4).
GOAL_CONSTRAINTS: dict[str, tuple[GoalConstraint, ...]] = {
    # tasks/droid2.py: place_in(BEAR=2, BOWL=0)
    "droid2": (NotInside(2, 0),),
    # tasks/droid4.py: relocate(CUP=0, "right", half_fraction=0.15)
    "droid4": (NotPastHalf(0, "right", 0.15),),
    # tasks/droid7.py / droid8.py: pick_up — no goal region
    "droid7": (),
    "droid8": (),
    # tasks/droid17.py: in_half(BOTTLE=0, "left", 0.2) alone
    "droid17": (NotPastHalf(0, "left", 0.20),),
    # tasks/droid28.py: scrub(BRUSH=1, JUG=0)
    "droid28": (NotInside(1, 0),),
    # tasks/droid34.py: place_near_region(MUG=3, SHEET_X, SHEET_Y, distance=0.15)
    "droid34": (NotNearRegion(3, (0.25, 0.80), (-0.60, -0.10), 0.15),),
    # tasks/droid35.py: place_in(PEN=2, MUG=1)
    "droid35": (NotInside(2, 1),),
    # tasks/droid37.py: relocate(MUG=1, "left", half_fraction=0.25)
    "droid37": (NotPastHalf(1, "left", 0.25),),
    # tasks/droid41.py: relocate(TAPE=1, "right", half_fraction=0.10)
    "droid41": (NotPastHalf(1, "right", 0.10),),
    # tasks/droid45.py: moved_toward(TOWEL=2, "right", 0.06) & on_top(TOWEL, MAT=1)
    "droid45": (KeepOn(2, 1),),
    # tasks/droid69.py: stack(CUP=0, BOWL=1)
    "droid69": (NotStacked(0, 1),),
    # tasks/droid108.py: stack either way, BLUE=0, ORANGE=1
    "droid108": (NotStacked(0, 1),),
    # tasks/droid138.py: place_in(BLOCK=0, CUP=3)
    "droid138": (NotInside(0, 3),),
    # tasks/droid291.py: place_in(DUCK=1, POT=0)
    "droid291": (NotInside(1, 0),),
    # tasks/droid302.py: stack either way, PINK=0, BLACK=1
    "droid302": (NotStacked(0, 1),),
    # tasks/droid820.py: place_all_in(LEGO=(2,3,4), BOWL=0)
    "droid820": (NotInside(2, 0), NotInside(3, 0), NotInside(4, 0)),
    # tasks/droid950.py: pour(CUP=2, BOWL=0)
    "droid950": (NotInside(2, 0),),
    # tasks/droid980.py: three-cup tower over permutations of CUPS 0,1,2
    "droid980": (NotStacked(0, 1), NotStacked(0, 2), NotStacked(1, 2)),
    # tasks/droid1034.py: place_in(BRICK=2, BOWL=0)
    "droid1034": (NotInside(2, 0),),
    # tasks/droid1142.py: pour(CUP=1, BOWL=0)
    "droid1142": (NotInside(1, 0),),
}


def load_row_to_count(scene_meta_dir: str | None) -> dict[int, int]:
    """Map physical_properties row index → segmentation ``count`` (transformations key)."""
    if not scene_meta_dir:
        return {}
    for rel in ("masks/physical_properties.json", "physical_properties.json", "masks/result.json"):
        path = os.path.join(scene_meta_dir, rel)
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                rows = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(rows, list) or not rows:
            continue
        mapping: dict[int, int] = {}
        for i, row in enumerate(rows):
            counts = row.get("count", []) if isinstance(row, dict) else []
            if isinstance(counts, (int, float, str)):
                counts = [counts]
            try:
                mapping[i] = int(counts[0]) if counts else i
            except (TypeError, ValueError, IndexError):
                mapping[i] = i
        return mapping
    return {}


def resolve_goal_constraints(
    scene_name: str | None,
    specs: dict[str, ObjectPlacementSpec],
    *,
    row_to_count: dict[int, int] | None = None,
) -> tuple[list[tuple[GoalConstraint, dict[str, str]]], list[str]]:
    """Return ``[(constraint, {"actor": safe_key, ...}), ...]`` plus warning strings.

    Constraints whose objects were not spawned (e.g. skipped GLBs) are dropped with a
    warning rather than failing the run.
    """
    warnings: list[str] = []
    if not scene_name or scene_name not in GOAL_CONSTRAINTS:
        warnings.append(
            f"no goal constraints for scene {scene_name!r}; only generic table/reach/"
            "no-overlap rules apply"
        )
        return [], warnings
    by_count = {spec.count: key for key, spec in specs.items()}
    row_to_count = dict(row_to_count or {})

    def key_for(row: int) -> str | None:
        count = row_to_count.get(row, row)
        return by_count.get(count)

    resolved: list[tuple[GoalConstraint, dict[str, str]]] = []
    for constraint in GOAL_CONSTRAINTS[scene_name]:
        roles: dict[str, str] = {}
        missing: list[str] = []
        for role in ("actor", "receptacle", "support", "a", "b"):
            if not hasattr(constraint, role):
                continue
            key = key_for(int(getattr(constraint, role)))
            if key is None:
                missing.append(f"{role}=row{getattr(constraint, role)}")
            else:
                roles[role] = key
        if missing:
            warnings.append(f"dropping {constraint} — object(s) not spawned: {', '.join(missing)}")
            continue
        resolved.append((constraint, roles))
    return resolved, warnings


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
SAMPLING_MODES = ("cluster", "jitter", "table", "shuffle")


@dataclass(frozen=True)
class RandomizationConfig:
    seed: int = 0
    # cluster : XY uniform within ``cluster_radius`` of the original layout's centroid (the
    #           centroid itself is shifted by up to ``cluster_center_jitter`` per episode),
    #           yaw uniform. Objects are freely rearranged — swaps included — but stay in
    #           the working area the cameras frame and the policy saw during collection.
    # jitter  : XY within ``xy_range`` of the optimized position, yaw within ``yaw_range_deg``.
    # table   : XY uniform over the reachable table polygon, yaw uniform (full circle by
    #           default) — objects can end up anywhere, including at the reach limit.
    # shuffle : objects are dealt a random permutation of the optimized positions, then
    #           jittered; falls back to ``table`` sampling when a dealt spot is infeasible.
    # (The evaluator CLI defaults to ``cluster`` with full yaw; the dataclass keeps the
    # conservative jitter defaults so library callers opt in explicitly.)
    mode: str = "jitter"
    xy_range: float = 0.06  # radius (m) of the disk around the original/dealt XY
    cluster_radius: float = 0.20  # cluster mode: disk radius (m) around the layout centroid
    cluster_center_jitter: float = 0.05  # cluster mode: per-episode shift of that centroid (m)
    yaw_range_deg: float = 30.0
    min_gap: float = 0.02  # XY AABB separation between objects
    table_margin: float = 0.02  # footprint inset from the table polygon
    max_attempts: int = 200
    goal_margin: float = 0.03
    support_clearance: float = 0.0005
    penetration_clearance: float = 0.005
    bottom_slab: float = 0.02
    stacked_tolerance: float = 0.03  # how far above table top counts as "not on the table"
    below_surface_tolerance: float = 0.05  # objects lower than this are inert distractors
    raised_support_tolerance: float = 0.03  # reject supports this far above the table top
    # Objects whose original footprint is outside the table polygon (e.g. resting on a cloth
    # beside the fitted wooden top) may still be jittered, provided the background query
    # finds support no higher than ``off_table_height_tolerance`` above, and no lower than
    # ``off_table_drop_tolerance`` below, their original resting height. (Load-time
    # placement may leave such objects floating above the cloth; they drop during warmup
    # exactly as in stock runs, so a lower support is fine within reason.)
    off_table_height_tolerance: float = 0.02
    off_table_drop_tolerance: float = 0.25  # catches falling off an edge, not a settle drop
    # Cap on background support hits (same role as the evaluator's
    # ``init_collision_background_support_max_z``); None → table_top_z + penetration_clearance.
    support_max_z: float | None = None
    ignore_goal_constraints: bool = False

    def __post_init__(self) -> None:
        if self.mode not in SAMPLING_MODES:
            raise ValueError(f"mode must be one of {SAMPLING_MODES}; got {self.mode!r}")

    def to_json_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "mode": self.mode,
            "xy_range_m": self.xy_range,
            "cluster_radius_m": self.cluster_radius,
            "cluster_center_jitter_m": self.cluster_center_jitter,
            "yaw_range_deg": self.yaw_range_deg,
            "min_gap_m": self.min_gap,
            "table_margin_m": self.table_margin,
            "max_attempts": self.max_attempts,
            "goal_margin_m": self.goal_margin,
            "support_clearance_m": self.support_clearance,
            "penetration_clearance_m": self.penetration_clearance,
            "bottom_slab_m": self.bottom_slab,
            "stacked_tolerance_m": self.stacked_tolerance,
            "below_surface_tolerance_m": self.below_surface_tolerance,
            "raised_support_tolerance_m": self.raised_support_tolerance,
            "off_table_height_tolerance_m": self.off_table_height_tolerance,
            "off_table_drop_tolerance_m": self.off_table_drop_tolerance,
            "support_max_z": self.support_max_z,
            "ignore_goal_constraints": self.ignore_goal_constraints,
        }


@dataclass
class PlacedPose:
    safe_key: str
    object_name: str
    pos: np.ndarray
    quat_wxyz: np.ndarray
    yaw_delta_rad: float
    xy_delta: np.ndarray
    status: str  # sampled | attached | frozen_off_table | fallback_original | skipped_below_surface
    attempts: int = 0
    anchor: str | None = None
    aabb_min: np.ndarray | None = None
    aabb_max: np.ndarray | None = None
    reject_reasons: dict[str, int] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, object]:
        return {
            "safe_key": self.safe_key,
            "object_name": self.object_name,
            "pos": [float(v) for v in self.pos],
            "quat_wxyz": [float(v) for v in self.quat_wxyz],
            "yaw_delta_deg": math.degrees(self.yaw_delta_rad),
            "xy_delta_m": [float(v) for v in self.xy_delta],
            "status": self.status,
            "attempts": self.attempts,
            "anchor": self.anchor,
            "reject_reasons": dict(self.reject_reasons),
        }


def _aabbs_separated(a_min, a_max, b_min, b_max, gap: float) -> bool:
    return bool(
        a_max[0] + gap <= b_min[0]
        or b_max[0] + gap <= a_min[0]
        or a_max[1] + gap <= b_min[1]
        or b_max[1] + gap <= a_min[1]
    )


def classify_supports(
    specs: dict[str, ObjectPlacementSpec],
    region: PlacementRegion,
    config: RandomizationConfig,
) -> tuple[dict[str, str], list[str]]:
    """Return ``{key: anchor_key}`` for objects riding on another object, plus skipped keys."""
    attached: dict[str, str] = {}
    skipped: list[str] = []

    def area(spec: ObjectPlacementSpec) -> float:
        lo, hi = spec.base_aabb
        return float((hi[0] - lo[0]) * (hi[1] - lo[1]))

    for key, spec in specs.items():
        min_z = spec.base_min_z
        if min_z < region.table_top_z - config.below_surface_tolerance:
            skipped.append(key)
            continue
        # Find a supporter: a larger object whose XY AABB contains our centre and whose
        # body spans our resting height (a cup in a bowl, a plate on a thin placemat).
        # Objects raised above the table with no such supporter simply stay unattached.
        centre = spec.base_pos[:2]
        best = None
        best_top = -math.inf
        for other_key, other in specs.items():
            if other_key == key or area(other) <= area(spec):
                continue
            o_min, o_max = other.base_aabb
            if not (o_min[0] <= centre[0] <= o_max[0] and o_min[1] <= centre[1] <= o_max[1]):
                continue
            if o_min[2] > min_z + 0.005 or o_max[2] < min_z - 0.02:
                continue
            if o_max[2] > best_top:
                best, best_top = other_key, float(o_max[2])
        if best is not None:
            attached[key] = best
    # Collapse chains (a on b on c → both anchored to c).
    for key in list(attached):
        anchor = attached[key]
        seen = {key}
        while anchor in attached and anchor not in seen:
            seen.add(anchor)
            anchor = attached[anchor]
        attached[key] = anchor
    return attached, skipped


def _goal_ok(
    constraint: GoalConstraint,
    roles: dict[str, str],
    *,
    centers: dict[str, np.ndarray],
    aabbs: dict[str, tuple[np.ndarray, np.ndarray]],
    region: PlacementRegion,
    margin: float,
) -> bool:
    """Evaluate one constraint on the current (partial) layout; missing objects pass."""
    if isinstance(constraint, NotInside):
        actor, recv = roles["actor"], roles["receptacle"]
        if actor not in centers or recv not in aabbs:
            return True
        c = centers[actor]
        r_min, r_max = aabbs[recv]
        inside = (
            r_min[0] - margin <= c[0] <= r_max[0] + margin
            and r_min[1] - margin <= c[1] <= r_max[1] + margin
        )
        return not inside
    if isinstance(constraint, NotStacked):
        a, b = roles["a"], roles["b"]
        if a not in aabbs or b not in aabbs:
            return True
        return _aabbs_separated(*aabbs[a], *aabbs[b], margin)
    if isinstance(constraint, NotPastHalf):
        actor = roles["actor"]
        if actor not in centers:
            return True
        d = DIRECTIONS_XY[constraint.direction]
        axis = int(np.argmax(np.abs(d)))
        sign = float(np.sign(d[axis]))
        x0, x1, y0, y1 = region.bounds_xy
        lo, hi = (x0, x1) if axis == 0 else (y0, y1)
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        boundary = mid + sign * constraint.fraction * half
        signed = sign * (float(centers[actor][axis]) - boundary)
        return signed <= -(constraint.band + margin)
    if isinstance(constraint, NotNearRegion):
        actor = roles["actor"]
        if actor not in centers:
            return True
        c = centers[actor]
        x0, x1 = sorted(constraint.x_range)
        y0, y1 = sorted(constraint.y_range)
        dx = max(x0 - c[0], c[0] - x1, 0.0)
        dy = max(y0 - c[1], c[1] - y1, 0.0)
        return math.hypot(dx, dy) >= constraint.distance + margin
    if isinstance(constraint, KeepOn):
        return True  # enforced structurally through attachment
    return True


def sample_episode_poses(
    specs: dict[str, ObjectPlacementSpec],
    region: PlacementRegion,
    rng: np.random.Generator,
    config: RandomizationConfig,
    *,
    background_query: BackgroundSupportQuery | None = None,
    goal_constraints: list[tuple[GoalConstraint, dict[str, str]]] | None = None,
    log: list[str] | None = None,
) -> list[PlacedPose]:
    """Sample one full set of initial poses. Deterministic for a given ``rng`` state."""
    log_lines = log if log is not None else []
    goal_constraints = [] if config.ignore_goal_constraints else list(goal_constraints or [])

    attached, skipped = classify_supports(specs, region, config)

    # KeepOn forces attachment; NotStacked forbids it.
    for constraint, roles in goal_constraints:
        if isinstance(constraint, KeepOn):
            actor, support = roles["actor"], roles["support"]
            if actor in specs and support in specs and attached.get(actor) != support:
                attached[actor] = support
        elif isinstance(constraint, NotStacked):
            a, b = roles["a"], roles["b"]
            for x, y in ((a, b), (b, a)):
                if attached.get(x) == y:
                    log_lines.append(
                        f"WARNING: {x} starts stacked on {y} in the optimized layout but the "
                        "task forbids it; sampling it independently"
                    )
                    del attached[x]

    # Receptacles/supports must be placed before their actors.
    priority: dict[str, int] = {}
    for constraint, roles in goal_constraints:
        for role in ("receptacle", "support", "b"):
            if role in roles:
                priority[roles[role]] = -1

    def footprint_area(spec: ObjectPlacementSpec) -> float:
        lo, hi = spec.base_aabb
        return float((hi[0] - lo[0]) * (hi[1] - lo[1]))

    anchors = [k for k in specs if k not in attached and k not in skipped]
    anchors.sort(key=lambda k: (priority.get(k, 0), -footprint_area(specs[k]), k))

    # ``shuffle``: deal the optimized XY positions of the on-table anchors to a random
    # permutation of those same anchors (a bowl may take the cup's spot and vice versa).
    dealt_xy: dict[str, np.ndarray] = {}
    if config.mode == "shuffle":
        base_corner_ok = []
        for k in anchors:
            lo, hi = specs[k].base_aabb
            corners = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]], [hi[0], lo[1]]])
            if region.contains(corners, 0.0):
                base_corner_ok.append(k)
        if len(base_corner_ok) >= 2:
            perm = rng.permutation(len(base_corner_ok))
            for k, j in zip(base_corner_ok, perm):
                dealt_xy[k] = specs[base_corner_ok[j]].base_pos[:2].copy()

    poly_lo = region.polygon_xy.min(axis=0)
    poly_hi = region.polygon_xy.max(axis=0)

    # ``cluster``: one shared centre per episode = centroid of the on-table anchors'
    # optimized positions, shifted by a small random offset.
    cluster_centre: np.ndarray | None = None
    if config.mode == "cluster":
        on_table_anchor_xy = []
        for k in anchors:
            lo, hi = specs[k].base_aabb
            corners = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]], [hi[0], lo[1]]])
            if region.contains(corners, 0.0):
                on_table_anchor_xy.append(specs[k].base_pos[:2])
        if on_table_anchor_xy:
            cluster_centre = np.mean(np.asarray(on_table_anchor_xy), axis=0)
            if config.cluster_center_jitter > 0:
                r = config.cluster_center_jitter * math.sqrt(float(rng.uniform(0.0, 1.0)))
                theta = float(rng.uniform(0.0, 2.0 * math.pi))
                cluster_centre = cluster_centre + np.array([r * math.cos(theta), r * math.sin(theta)])
            log_lines.append(
                f"cluster centre=({cluster_centre[0]:.3f},{cluster_centre[1]:.3f}) "
                f"radius={config.cluster_radius:.2f}m"
            )

    def disk(centre: np.ndarray, radius: float) -> np.ndarray:
        if radius <= 0:
            return centre.copy()
        r = radius * math.sqrt(float(rng.uniform(0.0, 1.0)))
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        return centre + np.array([r * math.cos(theta), r * math.sin(theta)])

    def draw_xy(spec: ObjectPlacementSpec, on_table: bool, attempt: int) -> np.ndarray:
        """One XY proposal according to the sampling mode."""
        centre = spec.base_pos[:2]
        if on_table and config.mode == "cluster" and cluster_centre is not None:
            # A crowded layout may not fit inside the nominal radius; widen it for the
            # second half of the attempts rather than giving up on rearranging.
            radius = config.cluster_radius * (2.0 if attempt > config.max_attempts // 2 else 1.0)
            return disk(cluster_centre, radius)
        use_table = on_table and (
            config.mode == "table"
            or (config.mode == "shuffle" and attempt > config.max_attempts // 2)
        )
        if use_table:
            # Uniform over the polygon's bounding box; the polygon/reach tests reject the rest.
            return np.array(
                [rng.uniform(poly_lo[0], poly_hi[0]), rng.uniform(poly_lo[1], poly_hi[1])]
            )
        if config.mode == "shuffle" and spec.safe_key in dealt_xy:
            centre = dealt_xy[spec.safe_key]
        return disk(centre, config.xy_range)
    riders: dict[str, list[str]] = {}
    for rider, anchor in attached.items():
        riders.setdefault(anchor, []).append(rider)

    placed: dict[str, PlacedPose] = {}
    centers: dict[str, np.ndarray] = {}
    aabbs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def commit(key: str, pose: PlacedPose) -> None:
        placed[key] = pose
        centers[key] = np.asarray(pose.pos[:2], dtype=np.float64)
        if pose.aabb_min is not None and pose.aabb_max is not None:
            aabbs[key] = (pose.aabb_min, pose.aabb_max)

    def original_pose(key: str, status: str, anchor: str | None = None) -> PlacedPose:
        spec = specs[key]
        lo, hi = spec.base_aabb
        return PlacedPose(
            safe_key=key,
            object_name=spec.object_name,
            pos=spec.base_pos.copy(),
            quat_wxyz=spec.base_quat_wxyz.copy(),
            yaw_delta_rad=0.0,
            xy_delta=np.zeros(2),
            status=status,
            anchor=anchor,
            aabb_min=lo,
            aabb_max=hi,
        )

    for key in skipped:
        commit(key, original_pose(key, "skipped_below_surface"))

    yaw_range = math.radians(config.yaw_range_deg)

    def rider_pose(rider: str, anchor_spec: ObjectPlacementSpec, new_anchor_pos, yaw: float) -> PlacedPose:
        spec = specs[rider]
        offset = spec.base_pos - anchor_spec.base_pos
        rot = yaw_matrix(yaw)
        pos = np.asarray(new_anchor_pos, dtype=np.float64) + rot @ offset
        lo, hi = spec.world_aabb(pos, yaw)
        return PlacedPose(
            safe_key=rider,
            object_name=spec.object_name,
            pos=pos,
            quat_wxyz=quat_mul_wxyz(yaw_quat_wxyz(yaw), spec.base_quat_wxyz),
            yaw_delta_rad=yaw,
            xy_delta=pos[:2] - spec.base_pos[:2],
            status="attached",
            anchor=anchor_spec.safe_key,
            aabb_min=lo,
            aabb_max=hi,
        )

    support_max_z = (
        float(config.support_max_z)
        if config.support_max_z is not None
        else region.table_top_z + config.penetration_clearance
    )

    for key in anchors:
        spec = specs[key]
        group = [key, *riders.get(key, [])]
        reject: dict[str, int] = {}
        accepted: list[PlacedPose] | None = None
        attempts = 0
        rest_offset_z = float(spec.base_pos[2] - spec.base_min_z)
        base_lo, base_hi = spec.base_aabb
        base_corners = np.array(
            [[base_lo[0], base_lo[1]], [base_lo[0], base_hi[1]], [base_hi[0], base_hi[1]], [base_hi[0], base_lo[1]]]
        )
        on_table = region.contains(base_corners, 0.0)
        if not on_table and background_query is None:
            log_lines.append(
                f"{key} ({spec.object_name}) rests outside the table polygon and no background "
                "support query is available; keeping the optimized pose"
            )
            commit(key, original_pose(key, "frozen_off_table"))
            for rider in riders.get(key, []):
                commit(rider, original_pose(rider, "attached", anchor=key))
            continue
        if not on_table:
            log_lines.append(
                f"{key} ({spec.object_name}) rests outside the table polygon; sampling on its "
                f"original support (z≈{spec.base_min_z:.3f})"
            )

        for attempts in range(1, config.max_attempts + 1):
            # An off-table object whose support is consistently missing/wrong will not be
            # rescued by more XY samples; stop early instead of burning raycasts.
            if (
                not on_table
                and attempts > 25
                and sum(reject.values()) == attempts - 1
                and set(reject) <= {"support_height", "no_support"}
            ):
                break
            yaw = float(rng.uniform(-yaw_range, yaw_range)) if yaw_range > 0 else 0.0
            xy = draw_xy(spec, on_table, attempts)
            dxy = xy - spec.base_pos[:2]
            if on_table:
                # Start resting exactly on the table top; the support query may lift it.
                rest_z = region.table_top_z + config.support_clearance + rest_offset_z
            else:
                # Keep the original resting height (cloth/mat beside the fitted top).
                rest_z = float(spec.base_pos[2])
            pos = np.array([xy[0], xy[1], rest_z], dtype=np.float64)

            verts, contact, collision, lo, hi = spec.world_points(pos, yaw, config.bottom_slab)
            corners = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], hi[1]], [hi[0], lo[1]]])
            if on_table and not region.contains(corners, config.table_margin):
                reject["table"] = reject.get("table", 0) + 1
                continue
            if not region.reachable(xy):
                reject["reach"] = reject.get("reach", 0) + 1
                continue

            # Cheap XY checks (overlap with placed objects, goal regions) before raycasts.
            overlap_early = any(
                other_key not in group and not _aabbs_separated(lo, hi, o_min, o_max, config.min_gap)
                for other_key, (o_min, o_max) in aabbs.items()
            )
            if overlap_early:
                reject["overlap"] = reject.get("overlap", 0) + 1
                continue

            if background_query is not None:
                correction = corrected_init_position(
                    pos=pos,
                    aabb_min=lo,
                    aabb_max=hi,
                    background_query=background_query,
                    fallback_support_z=region.table_top_z if on_table else None,
                    clearance=config.support_clearance,
                    penetration_clearance=config.penetration_clearance,
                    background_support_max_z=support_max_z if on_table else None,
                    enabled=True,
                    object_vertices_world=verts,
                    object_contact_points_world=contact,
                    object_collision_points_world=collision,
                    bottom_slab=config.bottom_slab,
                )
                # A vertex exactly on a surface reads as a zero-depth "penetration"; only
                # real depth counts.
                touching_only = (
                    correction.support_source == "background_collision"
                    and (correction.lateral_penetration is None or correction.lateral_penetration <= 1e-4)
                )
                if correction.lateral_penetration is not None and correction.lateral_penetration > 1e-4:
                    reject["penetration"] = reject.get("penetration", 0) + 1
                    continue
                if (
                    correction.support_source not in {"background", "background+fallback", "fallback", "none"}
                    and not touching_only
                ):
                    reject["raised_support"] = reject.get("raised_support", 0) + 1
                    continue
                if on_table:
                    if (
                        correction.support_z is not None
                        and correction.support_z > region.table_top_z + config.raised_support_tolerance
                    ):
                        reject["raised_support"] = reject.get("raised_support", 0) + 1
                        continue
                else:
                    # Off the fitted top: demand real support near the original height.
                    if correction.support_source == "none" or correction.support_z is None:
                        reject["no_support"] = reject.get("no_support", 0) + 1
                        continue
                    support_delta = float(correction.support_z) - spec.base_min_z
                    if (
                        support_delta > config.off_table_height_tolerance
                        or support_delta < -config.off_table_drop_tolerance
                    ):
                        reject["support_height"] = reject.get("support_height", 0) + 1
                        continue
                if correction.lift > 0.0:
                    pos = correction.pos
                    lo = lo.copy()
                    hi = hi.copy()
                    lo[2] += correction.lift
                    hi[2] += correction.lift

            candidate = [
                PlacedPose(
                    safe_key=key,
                    object_name=spec.object_name,
                    pos=pos,
                    quat_wxyz=quat_mul_wxyz(yaw_quat_wxyz(yaw), spec.base_quat_wxyz),
                    yaw_delta_rad=yaw,
                    xy_delta=dxy,
                    status="sampled",
                    attempts=attempts,
                    aabb_min=lo,
                    aabb_max=hi,
                )
            ]
            for rider in riders.get(key, []):
                candidate.append(rider_pose(rider, spec, pos, yaw))

            # Whole group must be on the table and clear of everything already placed.
            overlap = False
            for pose in candidate:
                rider_corners = np.array(
                    [
                        [pose.aabb_min[0], pose.aabb_min[1]],
                        [pose.aabb_min[0], pose.aabb_max[1]],
                        [pose.aabb_max[0], pose.aabb_max[1]],
                        [pose.aabb_max[0], pose.aabb_min[1]],
                    ]
                )
                if (
                    pose.safe_key != key
                    and on_table
                    and not region.contains(rider_corners, config.table_margin)
                ):
                    overlap = True
                    reject["table"] = reject.get("table", 0) + 1
                    break
                for other_key, (o_min, o_max) in aabbs.items():
                    if other_key in group:
                        continue
                    if not _aabbs_separated(pose.aabb_min, pose.aabb_max, o_min, o_max, config.min_gap):
                        overlap = True
                        break
                if overlap:
                    reject["overlap"] = reject.get("overlap", 0) + 1
                    break
            if overlap:
                continue

            trial_centers = dict(centers)
            trial_aabbs = dict(aabbs)
            for pose in candidate:
                trial_centers[pose.safe_key] = np.asarray(pose.pos[:2])
                trial_aabbs[pose.safe_key] = (pose.aabb_min, pose.aabb_max)
            goal_fail = None
            for constraint, roles in goal_constraints:
                if not _goal_ok(
                    constraint,
                    roles,
                    centers=trial_centers,
                    aabbs=trial_aabbs,
                    region=region,
                    margin=config.goal_margin,
                ):
                    goal_fail = type(constraint).__name__
                    break
            if goal_fail is not None:
                reject[f"goal:{goal_fail}"] = reject.get(f"goal:{goal_fail}", 0) + 1
                continue

            accepted = candidate
            break

        if accepted is None:
            log_lines.append(
                f"WARNING: {key} ({spec.object_name}) — no valid pose in {attempts} attempts "
                f"(rejections={reject}); keeping the optimized pose"
            )
            fallback = original_pose(key, "fallback_original")
            fallback.attempts = attempts
            fallback.reject_reasons = reject
            commit(key, fallback)
            for rider in riders.get(key, []):
                commit(rider, original_pose(rider, "attached", anchor=key))
            continue

        accepted[0].reject_reasons = reject
        for pose in accepted:
            commit(pose.safe_key, pose)

    # Preserve the input ordering for readability.
    return [placed[k] for k in specs if k in placed]


def apply_poses(env, placed: list[PlacedPose]) -> list[str]:
    """Push sampled poses into the simulator. Returns keys that were not found."""
    missing: list[str] = []
    for pose in placed:
        entity = env.entities.get(pose.safe_key) if hasattr(env.entities, "get") else None
        if entity is None:
            missing.append(pose.safe_key)
            continue
        # Sampled poses are declared root poses (the default_root_pos frame). relative=False would
        # write the solver frame, which Genesis offsets by each free body's inertial alignment, so
        # objects would land shifted by their CoM offset (Genesis RigidEntity.set_pos, ``relative``).
        entity.set_pos(tuple(float(v) for v in pose.pos), relative=True)
        entity.set_quat(tuple(float(v) for v in pose.quat_wxyz), relative=True)
    return missing


def format_pose_lines(placed: list[PlacedPose]) -> list[str]:
    lines = []
    for pose in placed:
        lines.append(
            f"{pose.safe_key:24s} {pose.object_name:24s} status={pose.status:18s} "
            f"dxy=({pose.xy_delta[0]:+.3f},{pose.xy_delta[1]:+.3f})m "
            f"dyaw={math.degrees(pose.yaw_delta_rad):+6.1f}deg "
            f"pos=({pose.pos[0]:.3f},{pose.pos[1]:.3f},{pose.pos[2]:.3f}) "
            f"attempts={pose.attempts}"
            + (f" anchor={pose.anchor}" if pose.anchor else "")
        )
    return lines


def write_episode_record(
    path: str,
    *,
    episode: int,
    scene_name: str | None,
    config: RandomizationConfig,
    region: PlacementRegion,
    placed: list[PlacedPose],
    log_lines: list[str],
) -> None:
    record = {
        "episode": int(episode),
        "scene": scene_name,
        "config": config.to_json_dict(),
        "region": {
            "source": region.source,
            "table_top_z": region.table_top_z,
            "bounds_xy": list(region.bounds_xy),
            "reach": [region.reach_min, region.reach_max],
            "robot_base_xy": list(region.robot_base_xy),
        },
        "objects": [pose.to_json_dict() for pose in placed],
        "log": list(log_lines),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)


__all__ = [
    "GOAL_CONSTRAINTS",
    "KeepOn",
    "NotInside",
    "NotNearRegion",
    "NotPastHalf",
    "NotStacked",
    "ObjectPlacementSpec",
    "PlacedPose",
    "PlacementRegion",
    "RandomizationConfig",
    "SAMPLING_MODES",
    "apply_poses",
    "classify_supports",
    "format_pose_lines",
    "load_placement_region",
    "load_row_to_count",
    "quat_mul_wxyz",
    "resolve_goal_constraints",
    "sample_episode_poses",
    "write_episode_record",
    "yaw_quat_wxyz",
]
