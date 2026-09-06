"""Deterministic G-buffer shadow kernel for the ``gaussian-gbuffer`` compositor mode.

Everything in this module is renderer independent.  Receiver geometry comes
from the 2DGS depth/normal/alpha buffers, occluder depth comes from a Genesis
rasterizer camera co-located with the Nyx key light, and the shadow test runs
in torch so that the main and wrist cameras share one light-space depth map
without any per-pixel Python work.

Compared with :func:`gaussian_shadow.shadow_factor_from_light_depth` the kernel
uses a normal-offset plus slope-scaled bias instead of a constant bias, a
bilinear "compare then weight" percentage-closer filter over a rotated Vogel
disk with a world-space radius, an optional PCSS blocker search that hardens
the penumbra near contact, and an N.L gate so surfaces that already face away
from the light are not darkened twice.  All per-pixel randomness is a hash of
the pixel coordinate, so a static camera produces a bit-identical factor on
every frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_GOLDEN_ANGLE = 2.399963229728653


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _pinhole_basis(position: Any, lookat: Any, up: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right/up/forward basis identical to :func:`gaussian_shadow.camera_basis`."""
    forward = _unit(np.asarray(lookat, dtype=np.float64) - np.asarray(position, dtype=np.float64))
    right = _unit(np.cross(forward, np.asarray(up, dtype=np.float64)))
    true_up = _unit(np.cross(right, forward))
    return right, true_up, forward


@dataclass(frozen=True)
class LightFrustum:
    """World-space pinhole light camera that produced a square light-depth map."""

    position: tuple[float, float, float]
    lookat: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_y_deg: float
    width: int
    height: int

    @classmethod
    def from_holder(cls, holder: dict[str, Any], depth_shape: tuple[int, ...]) -> "LightFrustum":
        height, width = int(depth_shape[0]), int(depth_shape[1])
        return cls(
            position=tuple(float(v) for v in holder["position"]),
            lookat=tuple(float(v) for v in holder["lookat"]),
            up=tuple(float(v) for v in holder.get("up", (0.0, 1.0, 0.0))),
            fov_y_deg=float(holder["fov"]),
            width=width,
            height=height,
        )

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _pinhole_basis(self.position, self.lookat, self.up)

    @property
    def tan_y(self) -> float:
        return math.tan(math.radians(self.fov_y_deg) * 0.5)

    @property
    def tan_x(self) -> float:
        return self.tan_y * float(self.width) / max(float(self.height), 1.0)

    def texel_world_size(self, z: torch.Tensor) -> torch.Tensor:
        """World-space size of one shadow-map texel at light-axis depth ``z``."""
        return 2.0 * z * self.tan_y / max(float(self.height), 1.0)


@dataclass(frozen=True)
class GBufferShadowParams:
    """Tunable constants of the G-buffer shadow kernel (all lengths in metres)."""

    bias_constant: float = 0.002
    bias_slope: float = 0.004
    bias_slope_max_tan: float = 5.0
    normal_offset_texels: float = 1.0
    filter_radius_world: float = 0.003
    filter_radius_max_world: float = 0.08
    light_radius_world: float = 0.05
    pcss_search_height: float = 0.6
    pcf_samples: int = 24
    blocker_samples: int = 16
    nl_gate_low: float = 0.05
    nl_gate_high: float = 0.25
    contact_ao_strength: float = 0.0
    contact_ao_radius_world: float = 0.03
    contact_ao_gap: float = 0.02


def vogel_disk_offsets(count: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Deterministic, well-distributed unit-disk offsets (golden-angle spiral)."""
    count = max(1, int(count))
    index = torch.arange(count, dtype=torch.float32, device=device)
    radius = torch.sqrt((index + 0.5) / float(count))
    theta = index * _GOLDEN_ANGLE
    return torch.stack((radius * torch.cos(theta), radius * torch.sin(theta)), dim=-1)


def pixel_rotation_angles(height: int, width: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Interleaved-gradient-noise rotation per pixel; a pure function of (x, y)."""
    ys = torch.arange(int(height), dtype=torch.float32, device=device)[:, None]
    xs = torch.arange(int(width), dtype=torch.float32, device=device)[None, :]
    noise = torch.frac(52.9829189 * torch.frac(0.06711056 * xs + 0.00583715 * ys))
    return noise * (2.0 * math.pi)


def _smoothstep(low: float, high: float, value: torch.Tensor) -> torch.Tensor:
    if high <= low:
        return (value >= high).to(value.dtype)
    t = torch.clamp((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def pinhole_rays_torch(
    *,
    width: int,
    height: int,
    fov_y_deg: float,
    position: Any,
    lookat: Any,
    up: Any,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch port of :func:`gaussian_shadow.pinhole_rays_world` (origin, rays, forward)."""
    right, true_up, forward = _pinhole_basis(position, lookat, up)
    tan_y = math.tan(math.radians(float(fov_y_deg)) * 0.5)
    tan_x = tan_y * float(width) / max(float(height), 1.0)
    x = ((torch.arange(width, dtype=dtype, device=device) + 0.5) / width * 2.0 - 1.0) * tan_x
    y = (1.0 - (torch.arange(height, dtype=dtype, device=device) + 0.5) / height * 2.0) * tan_y
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    right_t = torch.as_tensor(right, dtype=dtype, device=device)
    up_t = torch.as_tensor(true_up, dtype=dtype, device=device)
    forward_t = torch.as_tensor(forward, dtype=dtype, device=device)
    rays = forward_t[None, None, :] + xx[..., None] * right_t + yy[..., None] * up_t
    rays = rays / torch.clamp(torch.linalg.norm(rays, dim=-1, keepdim=True), min=1e-12)
    origin = torch.as_tensor(np.asarray(position, dtype=np.float64), dtype=dtype, device=device)
    return origin, rays, forward_t


def _squeeze_channel(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 3 and value.shape[-1] == 1:
        return value[..., 0]
    return value


def gbuffer_receiver_geometry(
    depth: torch.Tensor,
    alpha: torch.Tensor,
    normal: torch.Tensor,
    *,
    cam_position: Any,
    cam_lookat: Any,
    cam_up: Any,
    fov_y_deg: float,
    alpha_threshold: float = 0.35,
    depth_edge_rel: float = 0.03,
    dist: torch.Tensor | None = None,
    dist_threshold: float = 0.0,
    normal_smooth_radius: int = 4,
) -> dict[str, torch.Tensor]:
    """Turn 2DGS view-space depth/alpha/normal buffers into world receiver geometry.

    ``depth`` is camera-axis depth (HxW or HxWx1), ``alpha`` the accumulated
    opacity, and ``normal`` a world-frame normal (HxWx3, possibly alpha scaled).
    Returns ``points`` (HxWx3), unit camera-facing ``normals`` (HxWx3), a
    boolean ``valid`` mask (transparent/border pixels rejected) and an ``edge``
    mask flagging depth discontinuities.  Normals are low-pass filtered over
    ``normal_smooth_radius`` pixels because per-pixel Gaussian normals carry
    wrinkle-scale noise that would otherwise leak into the N.L gate and the
    slope-scaled bias.
    """
    depth = _squeeze_channel(torch.as_tensor(depth)).to(torch.float32)
    alpha = _squeeze_channel(torch.as_tensor(alpha)).to(torch.float32)
    device = depth.device
    height, width = (int(v) for v in depth.shape)
    origin, rays, forward = pinhole_rays_torch(
        width=width,
        height=height,
        fov_y_deg=fov_y_deg,
        position=cam_position,
        lookat=cam_lookat,
        up=cam_up,
        device=device,
    )
    cosine = rays @ forward
    safe_cosine = torch.where(cosine.abs() > 1e-8, cosine, torch.full_like(cosine, 1e-8))
    ray_distance = depth / safe_cosine
    points = origin[None, None, :] + ray_distance[..., None] * rays

    normal = torch.as_tensor(normal, dtype=torch.float32, device=device)
    if normal.ndim == 3 and normal.shape[0] == 3 and normal.shape[-1] != 3:
        normal = normal.permute(1, 2, 0)
    normal_norm = torch.linalg.norm(normal, dim=-1, keepdim=True)
    normals = normal / torch.clamp(normal_norm, min=1e-8)
    # 2DGS normals are already camera-facing; do NOT re-orient the raw
    # per-pixel normals here. On noisy input the sign test itself flips a
    # large fraction of them, which would wreck the smoothing below.

    valid = torch.isfinite(depth) & (depth > 0.0) & torch.isfinite(alpha) & (alpha >= float(alpha_threshold))
    valid &= cosine.abs() > 1e-8
    valid &= normal_norm[..., 0] > 1e-6
    edge = torch.zeros_like(valid)
    if height > 2 and width > 2:
        border = torch.zeros_like(valid)
        border[1:-1, 1:-1] = True
        valid &= border
        if depth_edge_rel > 0.0:
            padded = torch.nn.functional.pad(depth[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            neighbours = torch.stack(
                (
                    padded[:-2, 1:-1],
                    padded[2:, 1:-1],
                    padded[1:-1, :-2],
                    padded[1:-1, 2:],
                ),
                dim=0,
            )
            jump = (neighbours - depth[None]).abs().amax(dim=0)
            # Depth discontinuities (cloth folds, silhouettes) keep receiving
            # shadow; they are only flagged so their factor can be smoothed
            # from trustworthy neighbours instead of being forced lit.
            edge = valid & (jump > float(depth_edge_rel) * depth.abs())
    else:
        valid &= False
    if dist is not None and dist_threshold > 0.0:
        dist_t = _squeeze_channel(torch.as_tensor(dist, dtype=torch.float32, device=device))
        valid &= dist_t <= float(dist_threshold)
    valid &= torch.isfinite(points).all(dim=-1)
    edge &= valid
    normals = smooth_normals(normals, valid & ~edge, radius=normal_smooth_radius)
    # No re-orientation at all: at grazing view angles a slightly tilted but
    # correct normal fails any camera-facing test. The kernel uses |n.l|, so
    # the sign of the normal is irrelevant.
    return {"points": points, "normals": normals, "valid": valid, "edge": edge}


def smooth_normals(normals: torch.Tensor, weight_mask: torch.Tensor, *, radius: int = 4) -> torch.Tensor:
    """Box-filter unit normals over trusted pixels and renormalize.

    Pixels without any trusted neighbour keep their own normal.
    """
    radius = int(radius)
    if radius <= 0:
        return normals
    weight = torch.as_tensor(weight_mask, dtype=torch.float32, device=normals.device)
    kernel_size = 2 * radius + 1
    kernel = torch.ones((1, 1, kernel_size, kernel_size), dtype=torch.float32, device=normals.device)
    weighted = (normals * weight[..., None]).permute(2, 0, 1)[:, None]
    summed = torch.nn.functional.conv2d(weighted, kernel, padding=radius)[:, 0].permute(1, 2, 0)
    count = torch.nn.functional.conv2d(weight[None, None], kernel, padding=radius)[0, 0]
    norm = torch.linalg.norm(summed, dim=-1, keepdim=True)
    smoothed = summed / torch.clamp(norm, min=1e-8)
    usable = (count > 0.0) & (norm[..., 0] > 1e-6)
    return torch.where(usable[..., None], smoothed, normals)


def smooth_edge_factor(factor: torch.Tensor, edge: torch.Tensor, valid: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """Replace the factor of edge pixels by the mean of nearby non-edge receivers.

    Falls back to the pixel's own value where no trustworthy neighbour exists.
    """
    edge = torch.as_tensor(edge, dtype=torch.bool, device=factor.device)
    if not bool(edge.any()) or radius <= 0:
        return factor
    trusted = (torch.as_tensor(valid, dtype=torch.bool, device=factor.device) & ~edge).to(torch.float32)
    kernel_size = 2 * int(radius) + 1
    weight = torch.ones((1, 1, kernel_size, kernel_size), dtype=torch.float32, device=factor.device)
    summed = torch.nn.functional.conv2d((factor * trusted)[None, None], weight, padding=int(radius))[0, 0]
    count = torch.nn.functional.conv2d(trusted[None, None], weight, padding=int(radius))[0, 0]
    smoothed = torch.where(count > 0.0, summed / torch.clamp(count, min=1.0), factor)
    return torch.where(edge, smoothed, factor)


def points_inside_boxes(points: torch.Tensor, boxes: Any, *, pad: float = 0.0) -> torch.Tensor:
    """HxW mask of points inside any padded (2,3) min/max box."""
    mask = torch.zeros(points.shape[:-1], dtype=torch.bool, device=points.device)
    for box in boxes:
        b = np.asarray(box, dtype=np.float64).reshape(-1, 3)
        if b.shape[0] < 2 or not np.isfinite(b).all():
            continue
        lo = torch.as_tensor(b.min(axis=0) - float(pad), dtype=points.dtype, device=points.device)
        hi = torch.as_tensor(b.max(axis=0) + float(pad), dtype=points.dtype, device=points.device)
        mask |= ((points >= lo) & (points <= hi)).all(dim=-1)
    return mask


def _project_light(
    points: torch.Tensor,
    frustum: LightFrustum,
    basis: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    light_position: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project (N,3) world points to light pixel coordinates and light-axis depth."""
    right, up, forward = basis
    rel = points - light_position[None, :]
    x = rel @ right
    y = rel @ up
    z = rel @ forward
    safe_z = torch.clamp(z, min=1e-12)
    px = (x / (safe_z * frustum.tan_x) + 1.0) * 0.5 * float(frustum.width) - 0.5
    py = (1.0 - y / (safe_z * frustum.tan_y)) * 0.5 * float(frustum.height) - 0.5
    return px, py, z


def _gather_depth(depth_flat: torch.Tensor, width: int, height: int, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    xs = torch.clamp(xs, 0, width - 1)
    ys = torch.clamp(ys, 0, height - 1)
    return depth_flat[ys * width + xs]


def _lit(depth: torch.Tensor, z_cmp: torch.Tensor) -> torch.Tensor:
    return (~torch.isfinite(depth)) | (depth <= 0.0) | (z_cmp <= depth)


def shadow_factor_gbuffer(
    points: torch.Tensor,
    normals: torch.Tensor,
    valid: torch.Tensor,
    light_depth: torch.Tensor,
    frustum: LightFrustum,
    params: GBufferShadowParams | None = None,
) -> dict[str, torch.Tensor]:
    """Soft direct-light visibility for every valid receiver pixel.

    ``light_depth`` is the foreground-only light-axis depth map (HlxWl, ``inf``
    where nothing casts).  Returns ``factor`` (HxW, 1 where invalid or lit),
    ``valid_light`` (receiver inside the light frustum), ``n_dot_l`` and the
    ``penumbra_world`` width used for filtering.
    """
    params = params or GBufferShadowParams()
    points = torch.as_tensor(points, dtype=torch.float32)
    device = points.device
    normals = torch.as_tensor(normals, dtype=torch.float32, device=device)
    valid = torch.as_tensor(valid, dtype=torch.bool, device=device)
    depth = _squeeze_channel(torch.as_tensor(light_depth, dtype=torch.float32, device=device))
    map_height, map_width = (int(v) for v in depth.shape)
    if (map_height, map_width) != (frustum.height, frustum.width):
        raise ValueError(
            f"Light depth shape {(map_height, map_width)} does not match frustum {(frustum.height, frustum.width)}"
        )
    depth_flat = depth.reshape(-1)
    height, width = (int(v) for v in valid.shape)

    factor = torch.ones((height, width), dtype=torch.float32, device=device)
    valid_light = torch.zeros((height, width), dtype=torch.bool, device=device)
    n_dot_l = torch.zeros((height, width), dtype=torch.float32, device=device)
    penumbra = torch.zeros((height, width), dtype=torch.float32, device=device)
    index = valid.reshape(-1).nonzero(as_tuple=False)[:, 0]
    if index.numel() == 0:
        return {"factor": factor, "valid_light": valid_light, "n_dot_l": n_dot_l, "penumbra_world": penumbra}

    right, up, forward = frustum.basis()
    basis = tuple(torch.as_tensor(v, dtype=torch.float32, device=device) for v in (right, up, forward))
    light_position = torch.as_tensor(np.asarray(frustum.position, dtype=np.float64), dtype=torch.float32, device=device)

    p = points.reshape(-1, 3)[index]
    n = normals.reshape(-1, 3)[index]
    px, py, z = _project_light(p, frustum, basis, light_position)
    inside = (z > 0.0) & (px >= 0.0) & (px <= map_width - 1) & (py >= 0.0) & (py <= map_height - 1)

    to_light = light_position[None, :] - p
    to_light = to_light / torch.clamp(torch.linalg.norm(to_light, dim=-1, keepdim=True), min=1e-12)
    # |n.l|: normal sign is unreliable (2DGS normals, smoothing), and a surface
    # that truly faces away from a sim occluder is shadowed by the depth test
    # anyway, so only the grazing angle matters for the gate and the bias.
    ndl = torch.clamp((n * to_light).sum(dim=-1).abs(), 0.0, 1.0)
    n = torch.where(((n * to_light).sum(dim=-1) < 0.0)[:, None], -n, n)
    tan_theta = torch.clamp(torch.sqrt(torch.clamp(1.0 - ndl * ndl, min=0.0)) / torch.clamp(ndl, min=1e-3), max=float(params.bias_slope_max_tan))

    texel = frustum.texel_world_size(torch.clamp(z, min=1e-6))
    offset = float(params.normal_offset_texels) * texel * (1.0 - ndl)
    p_offset = p + n * offset[:, None]
    px_o, py_o, z_o = _project_light(p_offset, frustum, basis, light_position)
    z_cmp = z_o - (float(params.bias_constant) + float(params.bias_slope) * tan_theta)

    rotation = pixel_rotation_angles(height, width, device=device).reshape(-1)[index]
    cos_r, sin_r = torch.cos(rotation), torch.sin(rotation)

    def rotated(offsets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ox = offsets[None, :, 0] * cos_r[:, None] - offsets[None, :, 1] * sin_r[:, None]
        oy = offsets[None, :, 0] * sin_r[:, None] + offsets[None, :, 1] * cos_r[:, None]
        return ox, oy

    radius_world = torch.full_like(z, float(params.filter_radius_world))
    has_blocker = torch.ones_like(inside)
    light_radius = float(params.light_radius_world)
    if light_radius > 0.0 and params.blocker_samples > 0:
        d_min_guess = torch.clamp(z - float(params.pcss_search_height), min=0.05)
        search_world = light_radius * (z - d_min_guess) / torch.clamp(z, min=1e-6)
        search_tex = search_world / frustum.texel_world_size(d_min_guess)
        min_tex = float(params.filter_radius_world) / torch.clamp(texel, min=1e-9)
        search_tex = torch.clamp(torch.maximum(search_tex, min_tex), min=1.0, max=0.25 * float(map_height))
        ox, oy = rotated(vogel_disk_offsets(params.blocker_samples, device=device))
        sx = torch.round(px_o[:, None] + ox * search_tex[:, None]).to(torch.long)
        sy = torch.round(py_o[:, None] + oy * search_tex[:, None]).to(torch.long)
        sampled = _gather_depth(depth_flat, map_width, map_height, sx, sy)
        blocker = torch.isfinite(sampled) & (sampled > 0.0) & (sampled < z_cmp[:, None])
        blocker_count = blocker.sum(dim=1)
        has_blocker = blocker_count > 0
        blocker_avg = (torch.where(blocker, sampled, torch.zeros_like(sampled)).sum(dim=1)) / torch.clamp(
            blocker_count.to(torch.float32), min=1.0
        )
        penumbra_world = light_radius * (z - blocker_avg) / torch.clamp(blocker_avg, min=1e-3)
        radius_world = torch.where(
            has_blocker,
            torch.clamp(penumbra_world, float(params.filter_radius_world), float(params.filter_radius_max_world)),
            radius_world,
        )

    radius_tex = radius_world / torch.clamp(texel, min=1e-9)
    ox, oy = rotated(vogel_disk_offsets(params.pcf_samples, device=device))
    sx = px_o[:, None] + ox * radius_tex[:, None]
    sy = py_o[:, None] + oy * radius_tex[:, None]
    x0 = torch.floor(sx)
    y0 = torch.floor(sy)
    wx = (sx - x0).clamp(0.0, 1.0)
    wy = (sy - y0).clamp(0.0, 1.0)
    x0 = x0.to(torch.long)
    y0 = y0.to(torch.long)
    x1 = x0 + 1
    y1 = y0 + 1
    zc = z_cmp[:, None]
    lit00 = _lit(_gather_depth(depth_flat, map_width, map_height, x0, y0), zc).to(torch.float32)
    lit10 = _lit(_gather_depth(depth_flat, map_width, map_height, x1, y0), zc).to(torch.float32)
    lit01 = _lit(_gather_depth(depth_flat, map_width, map_height, x0, y1), zc).to(torch.float32)
    lit11 = _lit(_gather_depth(depth_flat, map_width, map_height, x1, y1), zc).to(torch.float32)
    visibility = (
        lit00 * (1.0 - wx) * (1.0 - wy)
        + lit10 * wx * (1.0 - wy)
        + lit01 * (1.0 - wx) * wy
        + lit11 * wx * wy
    ).mean(dim=1)
    visibility = torch.where(has_blocker, visibility, torch.ones_like(visibility))

    gate = _smoothstep(float(params.nl_gate_low), float(params.nl_gate_high), ndl)
    visibility = 1.0 - gate * (1.0 - visibility)

    if params.contact_ao_strength > 0.0 and params.blocker_samples > 0:
        ao_tex = torch.clamp(float(params.contact_ao_radius_world) / torch.clamp(texel, min=1e-9), min=1.0)
        ox, oy = rotated(vogel_disk_offsets(params.blocker_samples, device=device))
        sx = torch.round(px_o[:, None] + ox * ao_tex[:, None]).to(torch.long)
        sy = torch.round(py_o[:, None] + oy * ao_tex[:, None]).to(torch.long)
        sampled = _gather_depth(depth_flat, map_width, map_height, sx, sy)
        occluding = torch.isfinite(sampled) & (sampled > 0.0) & (sampled < z[:, None])
        local_min = torch.where(occluding, sampled, torch.full_like(sampled, float("inf"))).amin(dim=1)
        gap = torch.clamp(z - local_min, min=0.0)
        ao = 1.0 - float(params.contact_ao_strength) * torch.exp(-gap / max(float(params.contact_ao_gap), 1e-6))
        ao = torch.where(torch.isfinite(local_min), ao, torch.ones_like(ao))
        visibility = visibility * torch.clamp(ao, 0.0, 1.0)

    visibility = torch.where(inside, torch.clamp(visibility, 0.0, 1.0), torch.ones_like(visibility))
    factor.reshape(-1)[index] = visibility
    valid_light.reshape(-1)[index] = inside
    n_dot_l.reshape(-1)[index] = ndl
    penumbra.reshape(-1)[index] = radius_world
    return {"factor": factor, "valid_light": valid_light, "n_dot_l": n_dot_l, "penumbra_world": penumbra}


def fit_light_frustum(
    light_position: Any,
    world_points: Any,
    *,
    pad_deg: float = 4.0,
    min_fov_deg: float = 10.0,
    max_fov_deg: float = 120.0,
    up: Any = (0.0, 1.0, 0.0),
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit the narrowest square pinhole frustum at ``light_position`` around ``world_points``.

    Returns ``(lookat, fov_deg, up)``.  ``up`` is replaced when it is parallel to
    the fitted forward axis so the camera basis stays well defined.
    """
    light = np.asarray(light_position, dtype=np.float64).reshape(3)
    points = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise ValueError("fit_light_frustum needs at least one finite world point")
    directions = points - light[None, :]
    lengths = np.linalg.norm(directions, axis=1)
    keep = lengths > 1e-6
    if not keep.any():
        raise ValueError("fit_light_frustum: all points coincide with the light position")
    directions = directions[keep] / lengths[keep][:, None]
    forward = _unit(directions.mean(axis=0))
    # One refinement step toward the minimax axis: move toward the farthest direction.
    for _ in range(8):
        cosines = np.clip(directions @ forward, -1.0, 1.0)
        worst = int(np.argmin(cosines))
        candidate = _unit(forward + 0.5 * (directions[worst] - forward))
        if np.arccos(np.clip(directions @ candidate, -1.0, 1.0)).max() < np.arccos(cosines).max():
            forward = candidate
        else:
            break
    half_angle = float(np.degrees(np.arccos(np.clip(directions @ forward, -1.0, 1.0)).max()))
    fov = float(np.clip(2.0 * half_angle + float(pad_deg), float(min_fov_deg), float(max_fov_deg)))
    up_vec = _unit(np.asarray(up, dtype=np.float64))
    if abs(float(np.dot(forward, up_vec))) > 0.99:
        up_vec = np.array([1.0, 0.0, 0.0]) if abs(forward[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return light + forward, fov, up_vec


def frustum_contains_points(
    light_position: Any,
    lookat: Any,
    fov_y_deg: float,
    world_points: Any,
    *,
    margin_deg: float = 0.0,
) -> bool:
    """True when every point lies within ``fov/2 - margin`` of the frustum axis."""
    light = np.asarray(light_position, dtype=np.float64).reshape(3)
    forward = _unit(np.asarray(lookat, dtype=np.float64) - light)
    points = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
    directions = points - light[None, :]
    lengths = np.linalg.norm(directions, axis=1)
    directions = directions[lengths > 1e-6] / lengths[lengths > 1e-6][:, None]
    if len(directions) == 0:
        return True
    half_angle = np.degrees(np.arccos(np.clip(directions @ forward, -1.0, 1.0))).max()
    return bool(half_angle <= 0.5 * float(fov_y_deg) - float(margin_deg))


def foreground_world_points_from_aabbs(aabbs: list[Any], *, pad: float = 0.0) -> np.ndarray:
    """Expand (2,3) min/max boxes into their eight padded corners."""
    corners: list[np.ndarray] = []
    for aabb in aabbs:
        box = np.asarray(aabb, dtype=np.float64).reshape(-1, 3)
        if box.shape[0] < 2 or not np.isfinite(box).all():
            continue
        lo = box.min(axis=0) - float(pad)
        hi = box.max(axis=0) + float(pad)
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    corners.append(
                        np.array(
                            [hi[0] if ix else lo[0], hi[1] if iy else lo[1], hi[2] if iz else lo[2]],
                            dtype=np.float64,
                        )
                    )
    if not corners:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(corners, axis=0)


def footprint_world_vertices(footprint: dict[str, Any]) -> np.ndarray:
    """World-space vertices of the lighting footprint polygon (with holes)."""
    vertices = footprint.get("vertices_world")
    if vertices is not None and len(vertices) >= 3:
        return np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    origin = np.asarray(footprint["plane_origin"], dtype=np.float64)
    basis_u = np.asarray(footprint["basis_u"], dtype=np.float64)
    basis_v = np.asarray(footprint["basis_v"], dtype=np.float64)
    rings = [np.asarray(footprint.get("boundary_uv") or [], dtype=np.float64).reshape(-1, 2)]
    for hole in footprint.get("holes_uv") or []:
        rings.append(np.asarray(hole, dtype=np.float64).reshape(-1, 2))
    uv = np.concatenate([ring for ring in rings if len(ring)], axis=0) if any(len(r) for r in rings) else np.zeros((0, 2))
    if len(uv) == 0:
        return origin[None, :]
    return origin[None, :] + uv[:, :1] * basis_u[None, :] + uv[:, 1:2] * basis_v[None, :]


def estimate_nyx_shadow_ratio(
    bounce_rgb: np.ndarray,
    proxy_mask: np.ndarray,
    factor: np.ndarray,
    *,
    shadow_threshold: float = 0.3,
    lit_threshold: float = 0.98,
    window: int = 41,
    min_shadow_pixels: int = 300,
    min_lit_pixels: int = 2000,
) -> float | None:
    """Median luminance ratio of Nyx's proxy inside vs. beside the computed shadow.

    Nyx ray-traces the key light onto the visible proxy, so the darkening it
    produces where ``factor`` says "shadow" is the physically consistent
    contrast for the composited shadow (the robot and objects are lit with the
    same key/ambient balance).  Returns ``None`` when too few pixels qualify.
    """
    from scipy.ndimage import uniform_filter

    rgb = np.asarray(bounce_rgb, dtype=np.float32)
    if rgb.ndim == 3 and rgb.shape[-1] >= 3:
        luminance = rgb[..., :3] @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    else:
        luminance = rgb.reshape(rgb.shape[:2])
    proxy = np.asarray(proxy_mask, dtype=bool)
    factor = np.asarray(factor, dtype=np.float32)
    shadowed = proxy & (factor < float(shadow_threshold))
    lit = proxy & (factor > float(lit_threshold))
    if int(shadowed.sum()) < int(min_shadow_pixels) or int(lit.sum()) < int(min_lit_pixels):
        return None
    lit_sum = uniform_filter((luminance * lit).astype(np.float32), int(window), mode="constant")
    lit_count = uniform_filter(lit.astype(np.float32), int(window), mode="constant")
    local_lit = np.where(lit_count > 0.05, lit_sum / np.maximum(lit_count, 1e-6), np.nan)
    ratio = luminance[shadowed] / local_lit[shadowed]
    ratio = ratio[np.isfinite(ratio) & (local_lit[shadowed] > 1.0)]
    if len(ratio) < int(min_shadow_pixels):
        return None
    return float(np.clip(np.median(ratio), 0.0, 1.0))


def flicker_update(
    previous_factor: np.ndarray | None,
    previous_valid: np.ndarray | None,
    factor: np.ndarray,
    valid: np.ndarray,
) -> tuple[float, int]:
    """Sum and count of |delta factor| over pixels valid in both frames."""
    if previous_factor is None or previous_valid is None:
        return 0.0, 0
    factor = np.asarray(factor, dtype=np.float32)
    previous_factor = np.asarray(previous_factor, dtype=np.float32)
    if previous_factor.shape != factor.shape:
        return 0.0, 0
    both = np.asarray(valid, dtype=bool) & np.asarray(previous_valid, dtype=bool)
    count = int(np.count_nonzero(both))
    if count == 0:
        return 0.0, 0
    return float(np.abs(factor[both] - previous_factor[both]).sum()), count
