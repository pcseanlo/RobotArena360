"""Camera-consistent plane and Gaussian-depth shadow primitives.

The functions in this module are renderer-independent NumPy building blocks.
They intentionally operate in world/light space so a single light-depth map can
be reused by the fixed main camera and the moving wrist camera.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def erode_binary_mask(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Dependency-free square erosion used to reject uncertain depth edges."""
    result = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(radius))):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = np.logical_and.reduce(
            [padded[dy : dy + result.shape[0], dx : dx + result.shape[1]] for dy in range(3) for dx in range(3)]
        )
    return result


def camera_basis(
    position: np.ndarray,
    lookat: np.ndarray,
    up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right, up, forward unit vectors for a pinhole camera."""
    position = np.asarray(position, dtype=np.float64)
    forward = np.asarray(lookat, dtype=np.float64) - position
    forward /= max(float(np.linalg.norm(forward)), 1e-12)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    true_up = np.cross(right, forward)
    true_up /= max(float(np.linalg.norm(true_up)), 1e-12)
    return right, true_up, forward


def pinhole_rays_world(
    *,
    width: int,
    height: int,
    fov_y_deg: float,
    position: np.ndarray,
    lookat: np.ndarray,
    up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one world-space origin and HxWx3 normalized ray directions."""
    width, height = int(width), int(height)
    right, true_up, forward = camera_basis(position, lookat, up)
    tan_y = np.tan(np.deg2rad(float(fov_y_deg)) * 0.5)
    tan_x = tan_y * float(width) / max(float(height), 1.0)
    x = ((np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0) * tan_x
    y = (1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0) * tan_y
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rays = forward[None, None, :] + xx[..., None] * right + yy[..., None] * true_up
    rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
    return np.asarray(position, dtype=np.float64), rays


def intersect_rays_with_plane(
    origin: np.ndarray,
    rays: np.ndarray,
    *,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    min_distance: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect pinhole rays with a plane and return points plus valid mask."""
    origin = np.asarray(origin, dtype=np.float64)
    rays = np.asarray(rays, dtype=np.float64)
    normal = np.asarray(plane_normal, dtype=np.float64)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    denominator = rays @ normal
    numerator = float(np.dot(np.asarray(plane_origin, dtype=np.float64) - origin, normal))
    distance = np.divide(
        numerator,
        denominator,
        out=np.full(denominator.shape, np.nan, dtype=np.float64),
        where=np.abs(denominator) > 1e-8,
    )
    valid = np.isfinite(distance) & (distance > float(min_distance))
    points = origin[None, None, :] + np.nan_to_num(distance, nan=0.0)[..., None] * rays
    return points, valid


def unproject_camera_depth(
    depth: np.ndarray,
    rays: np.ndarray,
    *,
    origin: np.ndarray,
    forward: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject camera-axis depth to world space using normalized rays."""
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    rays = np.asarray(rays, dtype=np.float64)
    forward = np.asarray(forward, dtype=np.float64)
    forward /= max(float(np.linalg.norm(forward)), 1e-12)
    cosine = rays @ forward
    ray_distance = np.divide(
        depth,
        cosine,
        out=np.full(depth.shape, np.nan, dtype=np.float64),
        where=np.abs(cosine) > 1e-8,
    )
    valid = np.isfinite(ray_distance) & (ray_distance > 0.0)
    points = np.asarray(origin, dtype=np.float64)[None, None, :] + np.nan_to_num(ray_distance)[..., None] * rays
    return points, valid


def footprint_mask_from_world_points(points_world: np.ndarray, footprint: dict[str, Any]) -> np.ndarray:
    """Test points against a smooth polygon, with grid fallback for old descriptors."""
    points = np.asarray(points_world, dtype=np.float64)
    origin = np.asarray(footprint["plane_origin"], dtype=np.float64)
    u = np.asarray(footprint["basis_u"], dtype=np.float64)
    v = np.asarray(footprint["basis_v"], dtype=np.float64)
    rel = points - origin
    uv = np.stack((rel @ u, rel @ v), axis=-1)
    boundary = np.asarray(footprint.get("boundary_uv") or [], dtype=np.float64)
    if len(boundary) >= 3:
        flat = uv.reshape(-1, 2)
        x = flat[:, 0]
        y = flat[:, 1]

        def ring_mask(ring: np.ndarray) -> np.ndarray:
            inside_ring = np.zeros(len(flat), dtype=bool)
            xj, yj = ring[-1]
            for xi, yi in ring:
                crosses = (yi > y) != (yj > y)
                edge_x = (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi
                inside_ring ^= crosses & (x < edge_x)
                xj, yj = xi, yi
            return inside_ring

        inside = ring_mask(boundary)
        for hole in footprint.get("holes_uv") or []:
            hole_ring = np.asarray(hole, dtype=np.float64)
            if len(hole_ring) >= 3:
                inside &= ~ring_mask(hole_ring)
        return inside.reshape(uv.shape[:-1])
    uv_lo = np.asarray(footprint["uv_lo"], dtype=np.float64)
    grid_size = float(footprint["grid_size"])
    cells = np.floor((uv - uv_lo) / grid_size).astype(np.int64)
    occupied = {tuple(int(value) for value in cell) for cell in footprint.get("occupied_cells_rc", [])}
    flat = cells.reshape(-1, 2)
    inside = np.fromiter(((int(cell[1]), int(cell[0])) in occupied for cell in flat), dtype=bool, count=len(flat))
    return inside.reshape(cells.shape[:-1])


def project_world_to_camera(
    points_world: np.ndarray,
    *,
    width: int,
    height: int,
    fov_y_deg: float,
    position: np.ndarray,
    lookat: np.ndarray,
    up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points to floating pixel coordinates and camera-axis depth."""
    right, true_up, forward = camera_basis(position, lookat, up)
    rel = np.asarray(points_world, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    x, y, z = rel @ right, rel @ true_up, rel @ forward
    tan_y = np.tan(np.deg2rad(float(fov_y_deg)) * 0.5)
    tan_x = tan_y * float(width) / max(float(height), 1.0)
    px = (x / np.maximum(z * tan_x, 1e-12) + 1.0) * 0.5 * float(width) - 0.5
    py = (1.0 - y / np.maximum(z * tan_y, 1e-12)) * 0.5 * float(height) - 0.5
    return px, py, z


def shadow_factor_from_light_depth(
    receiver_points_world: np.ndarray,
    light_depth: np.ndarray,
    *,
    light_position: np.ndarray,
    light_lookat: np.ndarray,
    light_up: np.ndarray = np.array([0.0, 1.0, 0.0]),
    light_fov_y_deg: float = 90.0,
    valid_receiver_mask: np.ndarray | None = None,
    bias: float = 0.003,
    pcf_radius: int = 1,
) -> np.ndarray:
    """Calculate a soft direct-light visibility factor from a shared depth map."""
    depth = np.asarray(light_depth, dtype=np.float64)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    height, width = depth.shape
    px, py, receiver_depth = project_world_to_camera(
        receiver_points_world,
        width=width,
        height=height,
        fov_y_deg=light_fov_y_deg,
        position=light_position,
        lookat=light_lookat,
        up=light_up,
    )
    valid = receiver_depth > 0.0
    valid &= px >= 0.0
    valid &= px <= width - 1
    valid &= py >= 0.0
    valid &= py <= height - 1
    if valid_receiver_mask is not None:
        valid &= np.asarray(valid_receiver_mask, dtype=bool)

    factor = np.ones(receiver_depth.shape, dtype=np.float32)
    if not valid.any():
        return factor
    x0 = np.rint(px).astype(np.int64)
    y0 = np.rint(py).astype(np.int64)
    visibility_sum = np.zeros(receiver_depth.shape, dtype=np.float32)
    sample_count = 0
    for dy in range(-max(0, int(pcf_radius)), max(0, int(pcf_radius)) + 1):
        for dx in range(-max(0, int(pcf_radius)), max(0, int(pcf_radius)) + 1):
            xs = np.clip(x0 + dx, 0, width - 1)
            ys = np.clip(y0 + dy, 0, height - 1)
            occluder_depth = depth[ys, xs]
            lit = (~np.isfinite(occluder_depth)) | (occluder_depth <= 0.0) | (
                receiver_depth <= occluder_depth + float(bias)
            )
            visibility_sum += lit.astype(np.float32)
            sample_count += 1
    factor[valid] = visibility_sum[valid] / max(sample_count, 1)
    return factor


def composite_shadow_layers(
    clean_rgb: np.ndarray,
    bounce_rgb: np.ndarray,
    shadow_factor: np.ndarray,
    receiver_mask: np.ndarray,
    foreground_mask: np.ndarray,
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Combine clean Gaussian color, shadow visibility, and bounce-lit foreground."""
    clean = np.asarray(clean_rgb, dtype=np.float32)
    bounce = np.asarray(bounce_rgb, dtype=np.float32)
    receiver = np.asarray(receiver_mask, dtype=bool) & ~np.asarray(foreground_mask, dtype=bool)
    visibility = 1.0 - float(strength) * (1.0 - np.asarray(shadow_factor, dtype=np.float32))
    out = clean.copy()
    out[receiver] *= np.clip(visibility[receiver], 0.0, 1.0)[:, None]
    out[np.asarray(foreground_mask, dtype=bool)] = bounce[np.asarray(foreground_mask, dtype=bool)]
    return np.clip(out, 0.0, 255.0).astype(np.asarray(clean_rgb).dtype)


def temporal_stabilize_shadow(
    current: np.ndarray,
    previous: np.ndarray | None,
    valid_mask: np.ndarray,
    *,
    history_weight: float = 0.65,
) -> np.ndarray:
    """Blend valid shadow history without bleeding across rejected boundaries."""
    current = np.asarray(current, dtype=np.float32)
    if previous is None or np.asarray(previous).shape != current.shape:
        return current.copy()
    valid = np.asarray(valid_mask, dtype=bool)
    result = current.copy()
    weight = float(np.clip(history_weight, 0.0, 1.0))
    result[valid] = weight * np.asarray(previous, dtype=np.float32)[valid] + (1.0 - weight) * current[valid]
    return result


def _local_min_max(values: np.ndarray, radius: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return square-neighbourhood extrema without requiring scipy."""
    values = np.asarray(values, dtype=np.float32)
    radius = max(0, int(radius))
    if radius == 0:
        return values.copy(), values.copy()
    padded = np.pad(values, radius, mode="edge")
    windows = [
        padded[dy : dy + values.shape[0], dx : dx + values.shape[1]]
        for dy in range(2 * radius + 1)
        for dx in range(2 * radius + 1)
    ]
    return np.minimum.reduce(windows), np.maximum.reduce(windows)


def reproject_shadow_history(
    current: np.ndarray,
    previous: np.ndarray | None,
    receiver_points_world: np.ndarray,
    valid_mask: np.ndarray,
    *,
    previous_valid_mask: np.ndarray | None,
    previous_camera: dict[str, Any] | None,
    current_camera: dict[str, Any],
    history_weight: float,
    camera_cut_distance: float = 0.25,
    camera_cut_angle_deg: float = 20.0,
    change_rejection: float = 0.35,
) -> np.ndarray:
    """Reproject planar shadow history and reject disocclusion/camera-cut trails."""
    current = np.asarray(current, dtype=np.float32)
    points = np.asarray(receiver_points_world, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if (
        previous is None
        or previous_camera is None
        or previous_valid_mask is None
        or np.asarray(previous).shape != current.shape
        or points.shape != (*current.shape, 3)
    ):
        return current.copy()

    previous_position = np.asarray(previous_camera["position"], dtype=np.float64)
    current_position = np.asarray(current_camera["position"], dtype=np.float64)
    previous_forward = np.asarray(previous_camera["lookat"], dtype=np.float64) - previous_position
    current_forward = np.asarray(current_camera["lookat"], dtype=np.float64) - current_position
    previous_forward /= max(float(np.linalg.norm(previous_forward)), 1e-12)
    current_forward /= max(float(np.linalg.norm(current_forward)), 1e-12)
    camera_angle = np.degrees(
        np.arccos(np.clip(float(np.dot(previous_forward, current_forward)), -1.0, 1.0))
    )
    if (
        float(np.linalg.norm(current_position - previous_position)) > float(camera_cut_distance)
        or camera_angle > float(camera_cut_angle_deg)
    ):
        return current.copy()

    height, width = current.shape
    px, py, depth = project_world_to_camera(
        points,
        width=width,
        height=height,
        fov_y_deg=float(previous_camera["fov_y_deg"]),
        position=previous_position,
        lookat=np.asarray(previous_camera["lookat"], dtype=np.float64),
        up=np.asarray(previous_camera["up"], dtype=np.float64),
    )
    inside = valid & (depth > 0.0) & (px >= 0.0) & (px <= width - 1) & (py >= 0.0) & (py <= height - 1)
    x0 = np.floor(np.clip(px, 0.0, width - 1)).astype(np.int64)
    y0 = np.floor(np.clip(py, 0.0, height - 1)).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = np.clip(px - x0, 0.0, 1.0).astype(np.float32)
    wy = np.clip(py - y0, 0.0, 1.0).astype(np.float32)
    previous_array = np.asarray(previous, dtype=np.float32)
    history = (
        previous_array[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + previous_array[y0, x1] * wx * (1.0 - wy)
        + previous_array[y1, x0] * (1.0 - wx) * wy
        + previous_array[y1, x1] * wx * wy
    )
    previous_valid = np.asarray(previous_valid_mask, dtype=bool)
    # All four samples must have represented the receiver in the previous frame.
    inside &= (
        previous_valid[y0, x0]
        & previous_valid[y0, x1]
        & previous_valid[y1, x0]
        & previous_valid[y1, x1]
    )
    local_min, local_max = _local_min_max(current, radius=1)
    history = np.clip(history, local_min, local_max)
    inside &= np.abs(history - current) <= float(change_rejection)
    result = current.copy()
    weight = float(np.clip(history_weight, 0.0, 1.0))
    result[inside] = weight * history[inside] + (1.0 - weight) * current[inside]
    return result


def measure_table_bounce_response(
    neutral_rgb: np.ndarray,
    colored_rgb: np.ndarray,
    foreground_mask: np.ndarray,
    *,
    minimum_linear_delta: float = 0.01,
) -> dict[str, Any]:
    """Measure whether changing only table albedo changes foreground radiance."""
    neutral = np.asarray(neutral_rgb, dtype=np.float64)
    colored = np.asarray(colored_rgb, dtype=np.float64)
    if neutral.shape != colored.shape or neutral.ndim != 3 or neutral.shape[-1] != 3:
        raise ValueError("Bounce probe images must have matching HxWx3 shapes")
    if neutral.max(initial=0.0) > 1.5:
        neutral /= 255.0
    if colored.max(initial=0.0) > 1.5:
        colored /= 255.0

    def srgb_to_linear(values: np.ndarray) -> np.ndarray:
        return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)

    neutral_linear = srgb_to_linear(np.clip(neutral, 0.0, 1.0))
    colored_linear = srgb_to_linear(np.clip(colored, 0.0, 1.0))
    mask = np.asarray(foreground_mask, dtype=bool)
    if mask.shape != neutral.shape[:2] or not mask.any():
        raise ValueError("Bounce probe foreground mask must be non-empty and match the images")
    delta = colored_linear[mask] - neutral_linear[mask]
    mean_delta = delta.mean(axis=0)
    mean_abs_delta = float(np.mean(np.abs(delta)))
    return {
        "supported": bool(mean_abs_delta >= float(minimum_linear_delta)),
        "mean_abs_linear_delta": mean_abs_delta,
        "mean_linear_rgb_delta": mean_delta.tolist(),
        "foreground_pixel_count": int(mask.sum()),
        "threshold": float(minimum_linear_delta),
    }


def build_table_bounce_spot_lights(
    footprint: dict[str, Any],
    material: dict[str, Any],
    *,
    total_intensity: float,
) -> list[dict[str, Any]]:
    """Build a conservative four-spot approximation for missing diffuse bounce."""
    if float(total_intensity) <= 0.0:
        return []
    vertices = np.asarray(footprint.get("vertices_world") or [], dtype=np.float64)
    if len(vertices) < 3:
        return []
    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    z = float(np.median(vertices[:, 2])) + 0.005
    positions = [
        (lo[0] * 0.75 + hi[0] * 0.25, lo[1] * 0.75 + hi[1] * 0.25, z),
        (lo[0] * 0.25 + hi[0] * 0.75, lo[1] * 0.75 + hi[1] * 0.25, z),
        (lo[0] * 0.75 + hi[0] * 0.25, lo[1] * 0.25 + hi[1] * 0.75, z),
        (lo[0] * 0.25 + hi[0] * 0.75, lo[1] * 0.25 + hi[1] * 0.75, z),
    ]
    color = tuple(float(np.clip(value, 0.0, 1.0)) for value in material.get("albedo_linear", [0.5] * 3))
    intensity = float(total_intensity) / len(positions)
    return [
        {
            "type": "spot",
            "pos": tuple(float(value) for value in position),
            "dir": (0.0, 0.0, 1.0),
            "color": color,
            "intensity": intensity,
            "range": 3.0,
            "inner_angle": 55.0,
            "outer_angle": 82.0,
            "shadow": False,
        }
        for position in positions
    ]
