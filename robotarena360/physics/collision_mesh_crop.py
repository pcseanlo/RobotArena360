"""Crop large scene collision meshes to the robot-reachable workspace."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from robotarena360.physics.init_collision_guard import (
    DEFAULT_GLB_FRONT,
    DEFAULT_GLB_UP,
    align_up_and_front,
    load_combined_mesh,
    resolve_eden_asset_path,
    transform_vertices,
)


IDENTITY_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)
GLB_WORLDSPACE_LOAD_QUAT_WXYZ = (0.7071067811865476, -0.7071067811865475, 0.0, 0.0)
IDENTITY_UP = (0, 0, 1)
IDENTITY_FRONT = (1, 0, 0)


@dataclass(frozen=True)
class CollisionMeshCropResult:
    mesh_path: str
    original_mesh_path: str
    used_crop: bool
    load_scale: float
    load_pos: tuple[float, float, float]
    load_quat_wxyz: tuple[float, float, float, float]
    load_up: tuple[float, float, float]
    load_front: tuple[float, float, float]
    baked_world_space: bool
    original_face_count: int
    cropped_face_count: int
    bounds_min: tuple[float, float, float] | None
    bounds_max: tuple[float, float, float] | None
    reason: str


def _safe_float_token(value: float) -> str:
    return f"{float(value):.3f}".replace("-", "m").replace(".", "p")


def _jsonable_array(values: Any) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def _vec3_tuple(values: Any) -> tuple[float, float, float]:
    vals = _jsonable_array(values)
    if len(vals) != 3:
        raise ValueError(f"Expected 3 values, got {len(vals)}")
    return (vals[0], vals[1], vals[2])


def _quat_tuple(values: Any) -> tuple[float, float, float, float]:
    vals = _jsonable_array(values)
    if len(vals) != 4:
        raise ValueError(f"Expected 4 quaternion values, got {len(vals)}")
    return (vals[0], vals[1], vals[2], vals[3])


# Where and when the source mesh sat on the machine that built a cache entry. Pre-cropped colliders ship
# with the assets, built elsewhere, so these differ on every install; comparing them made every run
# rebuild the shipped crop and overwrite it in the asset folder. The source size and every crop and
# placement parameter still have to match.
_MACHINE_LOCAL_METADATA_KEYS = frozenset({"source", "source_mtime_ns"})


def _metadata_matches(path: str, metadata: dict[str, Any]) -> bool:
    meta_path = path + ".json"
    if not os.path.exists(path) or not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
    except Exception:
        return False
    if not isinstance(existing, dict):
        return False

    def portable(entry: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in entry.items() if key not in _MACHINE_LOCAL_METADATA_KEYS}

    return portable(existing) == portable(metadata)


def _write_metadata(path: str, metadata: dict[str, Any]) -> None:
    with open(path + ".json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def _mesh_bounds(mesh) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    bounds = np.asarray(mesh.bounds, dtype=np.float64).reshape(2, 3)
    return tuple(float(v) for v in bounds[0]), tuple(float(v) for v in bounds[1])


def _clean_mesh(mesh):
    if mesh is None:
        return None
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return None
    try:
        nondegenerate = mesh.nondegenerate_faces()
        mesh.update_faces(nondegenerate)
    except Exception:
        pass
    try:
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return None
    return mesh


def _clip_polygon_to_halfspace(
    polygon: list[np.ndarray],
    *,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    eps: float = 1e-9,
) -> list[np.ndarray]:
    if not polygon:
        return []

    def signed_distance(point: np.ndarray) -> float:
        return float(np.dot(point - plane_origin, plane_normal))

    clipped: list[np.ndarray] = []
    prev = polygon[-1]
    prev_dist = signed_distance(prev)
    prev_inside = prev_dist >= -eps
    for curr in polygon:
        curr_dist = signed_distance(curr)
        curr_inside = curr_dist >= -eps

        if curr_inside != prev_inside:
            denom = prev_dist - curr_dist
            if abs(denom) > eps:
                t = prev_dist / denom
                clipped.append(prev + t * (curr - prev))
        if curr_inside:
            clipped.append(curr)

        prev = curr
        prev_dist = curr_dist
        prev_inside = curr_inside
    return clipped


def _clip_mesh_to_halfspace(mesh, *, plane_origin: np.ndarray, plane_normal: np.ndarray):
    import trimesh

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    new_vertices: list[np.ndarray] = []
    new_faces: list[list[int]] = []

    for face in faces:
        polygon = [vertices[int(i)] for i in face]
        clipped = _clip_polygon_to_halfspace(
            polygon,
            plane_origin=plane_origin,
            plane_normal=plane_normal,
        )
        if len(clipped) < 3:
            continue
        base_idx = len(new_vertices)
        new_vertices.extend(clipped)
        for i in range(1, len(clipped) - 1):
            new_faces.append([base_idx, base_idx + i, base_idx + i + 1])

    if not new_faces:
        return None
    clipped_mesh = trimesh.Trimesh(
        vertices=np.asarray(new_vertices, dtype=np.float64),
        faces=np.asarray(new_faces, dtype=np.int64),
        process=False,
    )
    try:
        clipped_mesh.merge_vertices(digits_vertex=10)
    except Exception:
        pass
    return _clean_mesh(clipped_mesh)


def transform_mesh_to_world(
    mesh_path: str,
    *,
    scene_scale: float,
    root_pos: np.ndarray | tuple[float, float, float],
    root_quat_wxyz: np.ndarray | tuple[float, float, float, float],
    mesh_up: tuple[float, float, float] = DEFAULT_GLB_UP,
    mesh_front: tuple[float, float, float] = DEFAULT_GLB_FRONT,
):
    """Load a mesh and bake Eden's import/root transform into its vertices."""
    import trimesh

    mesh = load_combined_mesh(mesh_path)
    if len(mesh.faces) == 0:
        raise ValueError(f"Collision mesh has no faces: {mesh_path}")

    mesh_import_rot = align_up_and_front(np.asarray(mesh_up), np.asarray(mesh_front))
    vertices_world = transform_vertices(
        np.asarray(mesh.vertices, dtype=np.float64),
        scale=float(scene_scale),
        root_pos=root_pos,
        root_quat_wxyz=root_quat_wxyz,
        mesh_import_rot=mesh_import_rot,
    )
    return trimesh.Trimesh(
        vertices=vertices_world,
        faces=np.asarray(mesh.faces, dtype=np.int64),
        process=False,
    )


def crop_mesh_to_reachable_cylinder(
    mesh,
    *,
    radius: float = 1.10,
    z_min: float = -0.15,
    z_max: float = 1.45,
    sides: int = 24,
):
    """Clip a world-space mesh by a vertical regular-polygon cylinder."""
    if radius <= 0.0:
        raise ValueError(f"collision crop radius must be positive, got {radius}")
    if z_max <= z_min:
        raise ValueError(f"collision crop z_max must be greater than z_min, got {z_min}, {z_max}")
    if sides < 4:
        raise ValueError(f"collision crop sides must be >= 4, got {sides}")

    clipped = mesh.copy()
    # The side planes use the polygon apothem so the polygon vertices lie on
    # the requested radius, keeping the crop inside the nominal reach radius.
    apothem = float(radius) * math.cos(math.pi / int(sides))
    for i in range(int(sides)):
        theta = 2.0 * math.pi * i / int(sides)
        outward = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
        inward = -outward
        origin = outward * apothem
        clipped = _clip_mesh_to_halfspace(
            clipped,
            plane_origin=origin,
            plane_normal=inward,
        )
        clipped = _clean_mesh(clipped)
        if clipped is None:
            return None

    clipped = _clip_mesh_to_halfspace(
        clipped,
        plane_origin=np.array([0.0, 0.0, float(z_min)], dtype=np.float64),
        plane_normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    clipped = _clean_mesh(clipped)
    if clipped is None:
        return None

    clipped = _clip_mesh_to_halfspace(
        clipped,
        plane_origin=np.array([0.0, 0.0, float(z_max)], dtype=np.float64),
        plane_normal=np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )
    return _clean_mesh(clipped)


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorized even/odd point-in-polygon test in plane-local UV coordinates."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(polygon) < 3:
        return np.zeros(len(points), dtype=bool)
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = (yi > y) != (yj > y)
        x_cross = (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi
        inside ^= crosses & (x < x_cross)
        j = i
    return inside


def mask_support_faces_under_footprint(
    mesh,
    footprint: dict[str, Any],
    *,
    vertical_band: float = 0.05,
    minimum_normal_alignment: float = 0.75,
):
    """Remove upward background support faces covered by a fitted surface.

    This operates on an already world-space collision mesh. Only nearly
    coplanar upward-facing faces whose centers lie inside the padded physics
    footprint are removed; walls and other scene collision remain untouched.
    """
    vertices_uv = footprint.get("boundary_uv") or footprint.get("vertices_uv")
    if not vertices_uv:
        raise ValueError("Physics footprint has no boundary_uv/vertices_uv polygon")
    origin = np.asarray(footprint["plane_origin"], dtype=np.float64)
    normal = np.asarray(footprint["plane_normal"], dtype=np.float64)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    basis_u = np.asarray(footprint["basis_u"], dtype=np.float64)
    basis_v = np.asarray(footprint["basis_v"], dtype=np.float64)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    rel = centers - origin
    distance = rel @ normal
    uv = np.column_stack((rel @ basis_u, rel @ basis_v))
    covered = _points_in_polygon(uv, np.asarray(vertices_uv, dtype=np.float64))
    covered &= np.abs(distance) <= float(vertical_band)
    covered &= (face_normals @ normal) >= float(minimum_normal_alignment)
    masked = mesh.copy()
    masked.update_faces(~covered)
    masked = _clean_mesh(masked)
    if masked is None:
        raise ValueError("Background support masking removed the entire collision mesh")
    return masked, int(covered.sum())


def build_surface_masked_collision_mesh(
    crop_result: CollisionMeshCropResult,
    *,
    receiver_descriptor_path: str,
    cache_dir: str,
    vertical_band: float = 0.05,
) -> CollisionMeshCropResult:
    """Cache a cropped collider with duplicate table support faces removed."""
    if not crop_result.baked_world_space:
        raise ValueError("Surface masking requires a baked world-space collision crop")
    with open(receiver_descriptor_path, "r", encoding="utf-8") as handle:
        descriptor = json.load(handle)
    footprint = ((descriptor.get("selected") or {}).get("footprints") or {}).get("physics")
    if not footprint:
        raise ValueError("Receiver descriptor has no selected physics footprint")
    os.makedirs(cache_dir, exist_ok=True)
    source_stat = os.stat(crop_result.mesh_path)
    descriptor_stat = os.stat(receiver_descriptor_path)
    metadata = {
        "version": 1,
        "source": os.path.abspath(crop_result.mesh_path),
        "source_mtime_ns": int(source_stat.st_mtime_ns),
        "descriptor": os.path.abspath(receiver_descriptor_path),
        "descriptor_mtime_ns": int(descriptor_stat.st_mtime_ns),
        "vertical_band": float(vertical_band),
    }
    stem = os.path.splitext(os.path.basename(crop_result.mesh_path))[0]
    out_path = os.path.abspath(os.path.join(cache_dir, f"{stem}_surface_masked.glb"))
    import trimesh

    if _metadata_matches(out_path, metadata):
        masked = trimesh.load(out_path, force="mesh", process=False)
        reason = "surface_mask_cache"
    else:
        source = trimesh.load(crop_result.mesh_path, force="mesh", process=False)
        masked, removed_count = mask_support_faces_under_footprint(
            source,
            footprint,
            vertical_band=vertical_band,
        )
        masked.export(out_path)
        _write_metadata(out_path, metadata)
        reason = f"surface_mask_built:{removed_count}"
    bounds_min, bounds_max = _mesh_bounds(masked)
    return CollisionMeshCropResult(
        mesh_path=out_path,
        original_mesh_path=crop_result.original_mesh_path,
        used_crop=True,
        load_scale=1.0,
        load_pos=(0.0, 0.0, 0.0),
        load_quat_wxyz=GLB_WORLDSPACE_LOAD_QUAT_WXYZ,
        load_up=IDENTITY_UP,
        load_front=IDENTITY_FRONT,
        baked_world_space=True,
        original_face_count=crop_result.original_face_count,
        cropped_face_count=int(len(masked.faces)),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        reason=reason,
    )


def build_reachable_collision_mesh(
    collider_asset: str,
    *,
    scene_name: str | None,
    scene_scale: float,
    root_pos: np.ndarray | tuple[float, float, float],
    root_quat_wxyz: np.ndarray | tuple[float, float, float, float],
    source_mesh_up: np.ndarray | tuple[float, float, float] = DEFAULT_GLB_UP,
    source_mesh_front: np.ndarray | tuple[float, float, float] = DEFAULT_GLB_FRONT,
    cache_dir: str | None = None,
    radius: float = 1.10,
    z_min: float = -0.15,
    z_max: float = 1.45,
    sides: int = 24,
    min_faces: int = 4,
) -> CollisionMeshCropResult:
    """Build or reuse a cropped world-space collision mesh.

    On failure, returns ``used_crop=False`` and points ``mesh_path`` back to the
    resolved original collider.
    """
    original_path = resolve_eden_asset_path(collider_asset)
    if cache_dir is None:
        cache_scene = scene_name or "scene"
        cache_dir = os.path.join("optimization_results", cache_scene, "cropped_collision")
    os.makedirs(cache_dir, exist_ok=True)

    source_stat = os.stat(original_path) if os.path.exists(original_path) else None
    original_load_pos = _vec3_tuple(root_pos)
    original_load_quat = _quat_tuple(root_quat_wxyz)
    original_load_up = _vec3_tuple(source_mesh_up)
    original_load_front = _vec3_tuple(source_mesh_front)
    metadata = {
        "version": 4,
        "source": os.path.abspath(original_path),
        "source_mtime_ns": int(source_stat.st_mtime_ns) if source_stat is not None else None,
        "source_size": int(source_stat.st_size) if source_stat is not None else None,
        "baked_world_space": True,
        "scene_scale": float(scene_scale),
        "root_pos": list(original_load_pos),
        "root_quat_wxyz": list(original_load_quat),
        "source_mesh_up": list(original_load_up),
        "source_mesh_front": list(original_load_front),
        "radius": float(radius),
        "z_min": float(z_min),
        "z_max": float(z_max),
        "sides": int(sides),
    }
    out_name = (
        "reachable_collider_"
        f"r{_safe_float_token(radius)}_"
        f"z{_safe_float_token(z_min)}_{_safe_float_token(z_max)}_"
        f"s{int(sides)}.glb"
    )
    out_path = os.path.abspath(os.path.join(cache_dir, out_name))

    original_face_count = 0
    try:
        if _metadata_matches(out_path, metadata):
            import trimesh

            cached = trimesh.load(out_path, force="mesh", process=False)
            bounds_min, bounds_max = _mesh_bounds(cached)
            return CollisionMeshCropResult(
                mesh_path=out_path,
                original_mesh_path=original_path,
                used_crop=True,
                load_scale=1.0,
                load_pos=(0.0, 0.0, 0.0),
                load_quat_wxyz=GLB_WORLDSPACE_LOAD_QUAT_WXYZ,
                load_up=IDENTITY_UP,
                load_front=IDENTITY_FRONT,
                baked_world_space=True,
                original_face_count=-1,
                cropped_face_count=int(len(cached.faces)),
                bounds_min=bounds_min,
                bounds_max=bounds_max,
                reason="cache",
            )

        world_mesh = transform_mesh_to_world(
            original_path,
            scene_scale=scene_scale,
            root_pos=root_pos,
            root_quat_wxyz=root_quat_wxyz,
            mesh_up=original_load_up,
            mesh_front=original_load_front,
        )
        original_face_count = int(len(world_mesh.faces))
        cropped = crop_mesh_to_reachable_cylinder(
            world_mesh,
            radius=radius,
            z_min=z_min,
            z_max=z_max,
            sides=sides,
        )
        if cropped is None or len(cropped.faces) < int(min_faces):
            return CollisionMeshCropResult(
                mesh_path=original_path,
                original_mesh_path=original_path,
                used_crop=False,
                load_scale=float(scene_scale),
                load_pos=original_load_pos,
                load_quat_wxyz=original_load_quat,
                load_up=original_load_up,
                load_front=original_load_front,
                baked_world_space=False,
                original_face_count=original_face_count,
                cropped_face_count=0 if cropped is None else int(len(cropped.faces)),
                bounds_min=None,
                bounds_max=None,
                reason="empty_crop",
            )

        cropped.export(out_path)
        _write_metadata(out_path, metadata)
        bounds_min, bounds_max = _mesh_bounds(cropped)
        return CollisionMeshCropResult(
            mesh_path=out_path,
            original_mesh_path=original_path,
            used_crop=True,
            load_scale=1.0,
            load_pos=(0.0, 0.0, 0.0),
            load_quat_wxyz=GLB_WORLDSPACE_LOAD_QUAT_WXYZ,
            load_up=IDENTITY_UP,
            load_front=IDENTITY_FRONT,
            baked_world_space=True,
            original_face_count=original_face_count,
            cropped_face_count=int(len(cropped.faces)),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            reason="built",
        )
    except Exception as exc:
        return CollisionMeshCropResult(
            mesh_path=original_path,
            original_mesh_path=original_path,
            used_crop=False,
            load_scale=float(scene_scale),
            load_pos=original_load_pos,
            load_quat_wxyz=original_load_quat,
            load_up=original_load_up,
            load_front=original_load_front,
            baked_world_space=False,
            original_face_count=original_face_count,
            cropped_face_count=0,
            bounds_min=None,
            bounds_max=None,
            reason=f"failed: {exc}",
        )
