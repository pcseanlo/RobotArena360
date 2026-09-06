"""Final-image receiver shadow compositing for Nyx splat evaluations."""

from __future__ import annotations

import os
import time
import types
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from robotarena360.render.gaussian_shadow import (
    camera_basis,
    composite_shadow_layers,
    erode_binary_mask,
    footprint_mask_from_world_points,
    intersect_rays_with_plane,
    pinhole_rays_world,
    reproject_shadow_history,
    shadow_factor_from_light_depth,
    temporal_stabilize_shadow,
    unproject_camera_depth,
)


def resolve_nyx_shadow_composite_bg(
    bg_arg: str,
    *,
    scene_data_dir: str | None,
    scene_type: str | None,
    scene_name: str | None,
) -> str | None:
    """Resolve the replacement background image path for receiver pixels."""
    if bg_arg == "auto":
        return None
    if os.path.basename(bg_arg) == "background.png":
        raise ValueError(
            "--nyx-shadow-composite-bg must not use background.png; use 'auto' to inpaint "
            "receiver pixels from the live Nyx/Gaussian frame."
        )
    return bg_arg


def _box_filter(values: np.ndarray, radius: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if radius <= 0:
        return values.copy()
    pad = int(radius)
    padded = np.pad(values, ((pad, pad), (pad, pad)), mode="edge")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    size = 2 * pad + 1
    return (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    ) / float(size * size)


def _dilate_binary_mask(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    result = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(radius))):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = np.logical_or.reduce(
            [padded[dy : dy + result.shape[0], dx : dx + result.shape[1]] for dy in range(3) for dx in range(3)]
        )
    return result


def _composite_decontaminated_foreground(
    background_rgb: np.ndarray,
    nyx_rgb: np.ndarray,
    foreground_mask: np.ndarray,
    *,
    radius: int,
) -> np.ndarray:
    """Composite foreground with conservative rejection of Nyx edge spill.

    Nyx RGB is anti-aliased against its internal receiver/proxy, while Genesis
    segmentation contains only hard integer ids. Copying a dilated or blurred
    foreground therefore copies a bright proxy-colored ring into the Gaussian
    table. RGB alone cannot recover a trustworthy subpixel alpha value. Use the
    mixture estimate only to classify strongly supported mixed boundary pixels,
    never to synthesize a corrected RGB color. Rejected pixels fall back to the
    supplied Gaussian/shadow background, limiting any silhouette change to the
    requested inner-boundary radius.
    """
    background = np.asarray(background_rgb, dtype=np.float32)
    nyx = np.asarray(nyx_rgb, dtype=np.float32)
    foreground = np.asarray(foreground_mask, dtype=bool)
    out = background.copy()
    out[foreground] = nyx[foreground]
    if radius <= 0 or not foreground.any():
        return out

    core = erode_binary_mask(foreground, radius=int(radius))
    inner_boundary = foreground & ~core
    if not inner_boundary.any():
        return out

    # Dilate before inpainting so Nyx's anti-aliased exterior fringe is not
    # mistaken for the receiver/background color behind the object.
    hidden_nyx_background = _inpaint_receiver_background(
        nyx,
        _dilate_binary_mask(foreground, radius=1),
    )
    if not core.any():
        # Thin geometry has no trustworthy uncontaminated interior sample.
        # A hard edge is safer than inventing a receiver-colored halo.
        return out

    try:
        from scipy.ndimage import distance_transform_edt

        nearest_core = distance_transform_edt(
            ~core,
            return_distances=False,
            return_indices=True,
        )
    except Exception:
        return out

    foreground_color = nyx[tuple(nearest_core)]
    color_axis = foreground_color - hidden_nyx_background
    observed_axis = nyx - hidden_nyx_background
    denominator = np.sum(color_axis * color_axis, axis=-1)
    alpha = np.divide(
        np.sum(observed_axis * color_axis, axis=-1),
        denominator,
        out=np.ones_like(denominator, dtype=np.float32),
        where=denominator > 25.0,
    )
    alpha = np.clip(alpha, 0.0, 1.0)

    predicted = (
        alpha[..., None] * foreground_color
        + (1.0 - alpha[..., None]) * hidden_nyx_background
    )
    residual = np.linalg.norm(nyx - predicted, axis=-1)
    separation = np.sqrt(np.maximum(denominator, 0.0))
    confidence = np.clip(1.0 - residual / (0.25 * separation + 4.0), 0.0, 1.0)
    # A nearly opaque boundary pixel is retained exactly as Nyx rendered it.
    # A confidently mixed pixel is classified as background. In particular,
    # do not add (Gaussian - Nyx-background) as an RGB correction: that color
    # arithmetic was the source of the residual yellow contact halo.
    mixed = inner_boundary & (confidence >= 0.55) & (alpha < 0.95)
    out[mixed] = background[mixed]
    return out


def _composite_coverage_foreground(
    background_rgb: np.ndarray,
    nyx_rgb: np.ndarray,
    foreground_coverage: np.ndarray,
) -> np.ndarray:
    """Composite Nyx foreground using supersampled geometric coverage.

    Nyx RGB is already anti-aliased against its lighting receiver.  Given an
    independent geometric coverage estimate ``a``, replace only the receiver
    contribution: C_out = C_nyx + (1-a) * (C_gaussian - C_receiver).
    Conservative clamping prevents small projection mismatches from creating a
    bright/chromatic edge. Fully covered pixels remain exactly Nyx-rendered.
    """
    background = np.asarray(background_rgb, dtype=np.float32)
    nyx = np.asarray(nyx_rgb, dtype=np.float32)
    alpha = np.clip(np.asarray(foreground_coverage, dtype=np.float32), 0.0, 1.0)
    if alpha.shape != background.shape[:2]:
        raise ValueError(
            f"Foreground coverage shape {alpha.shape} does not match RGB shape {background.shape[:2]}"
        )
    support = alpha > 0.0
    if not support.any():
        return background.copy()
    core = alpha >= 0.999
    hidden_receiver = _inpaint_receiver_background(
        nyx,
        _dilate_binary_mask(support, radius=1),
    )
    out = background.copy()
    out[core] = nyx[core]
    boundary = support & ~core
    if boundary.any():
        corrected = nyx + (1.0 - alpha[..., None]) * (background - hidden_receiver)
        lower = np.minimum(nyx, background) - 24.0
        upper = np.maximum(nyx, background) + 24.0
        corrected = np.clip(corrected, lower, upper)
        corrected = np.clip(corrected, 0.0, 255.0)
        out[boundary] = corrected[boundary]
    return out


def _as_numpy_rgb(value: Any) -> tuple[np.ndarray, bool, str, Any, bool]:
    """Return RGB as float32 0..255 plus enough metadata to restore the input type."""
    try:
        import torch
    except Exception:  # pragma: no cover - torch is available in the evaluator.
        torch = None

    if torch is not None and isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
        kind = "torch"
        device = value.device
        dtype = value.dtype
    else:
        array = np.asarray(value)
        kind = "numpy"
        device = None
        dtype = array.dtype

    had_batch = array.ndim == 4
    if had_batch:
        if array.shape[0] != 1:
            raise ValueError(f"Nyx shadow composite expects one eval env, got batch shape {array.shape}")
        array = array[0]
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected RGB image with shape HxWx3 or 1xHxWx3, got {array.shape}")

    normalized_float = np.issubdtype(array.dtype, np.floating) and float(np.nanmax(array)) <= 1.5
    rgb_255 = array.astype(np.float32)
    if normalized_float:
        rgb_255 *= 255.0
    return rgb_255, had_batch, kind, (device, dtype), normalized_float


def _restore_rgb(
    rgb_255: np.ndarray,
    *,
    had_batch: bool,
    kind: str,
    metadata: Any,
    normalized_float: bool,
) -> Any:
    rgb = np.clip(rgb_255, 0.0, 255.0)
    device, dtype = metadata
    if normalized_float:
        rgb = rgb / 255.0
    if had_batch:
        rgb = rgb[None, ...]

    if kind == "torch":
        import torch

        return torch.as_tensor(rgb, device=device, dtype=dtype)

    if np.issubdtype(dtype, np.integer):
        return np.rint(rgb).astype(dtype)
    return rgb.astype(dtype)


def _receiver_shadow_reference_luminance(
    luma: np.ndarray,
    mask: np.ndarray,
    *,
    radius: int,
    global_ref: float,
) -> np.ndarray:
    # Extend the nearest receiver luminance across its boundary. Filling the
    # exterior with one bright global percentile creates a false dark band when
    # the real table has a broad illumination gradient, making the receiver
    # polygon visible in the final Gaussian image.
    filled = np.asarray(luma, dtype=np.float32).copy()
    try:
        from scipy.ndimage import distance_transform_edt

        nearest = distance_transform_edt(
            ~np.asarray(mask, dtype=bool),
            return_distances=False,
            return_indices=True,
        )
        outside = ~np.asarray(mask, dtype=bool)
        filled[outside] = filled[tuple(axis[outside] for axis in nearest)]
    except Exception:
        filled = np.where(mask, filled, global_ref).astype(np.float32)
    try:
        import cv2

        ksize = max(3, 2 * int(radius) + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        reference = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel)
        return cv2.GaussianBlur(reference, (0, 0), sigmaX=max(1.0, radius / 3.0))
    except Exception:
        mask_f = mask.astype(np.float32)
        local_sum = _box_filter(luma * mask_f, radius)
        local_count = np.maximum(_box_filter(mask_f, radius), 1e-4)
        return local_sum / local_count


def _receiver_interior_weight(mask: np.ndarray, fade_radius: int) -> np.ndarray:
    """Return a smooth 0..1 weight that is neutral at receiver boundaries."""
    receiver = np.asarray(mask, dtype=bool)
    if fade_radius <= 0 or not receiver.any():
        return receiver.astype(np.float32)
    try:
        import cv2

        distance = cv2.distanceTransform(receiver.astype(np.uint8), cv2.DIST_L2, 5)
    except Exception:
        from scipy.ndimage import distance_transform_edt

        distance = distance_transform_edt(receiver)
    weight = np.clip((distance - 0.5) / max(float(fade_radius), 1.0), 0.0, 1.0)
    return (weight * weight * (3.0 - 2.0 * weight)).astype(np.float32)


def shadow_factor_from_receiver_luminance(
    rgb_255: np.ndarray,
    receiver_mask: np.ndarray,
    *,
    strength: float = 1.0,
    radius: int = 31,
    edge_fade_radius: int | None = None,
    surface_boundary_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate a soft multiplicative shadow factor from visible receiver pixels.

    ``receiver_mask`` may contain foreground-occlusion holes. Those holes must
    not be interpreted as physical table boundaries, or contact shadows fade to
    white around every object. ``surface_boundary_mask`` supplies the projected
    receiver footprint used only for the outer-edge fade.
    """
    mask = np.asarray(receiver_mask, dtype=bool)
    factor = np.ones(mask.shape, dtype=np.float32)
    if not mask.any() or strength <= 0.0:
        return factor

    rgb = np.asarray(rgb_255, dtype=np.float32)
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    receiver_luma = luma[mask]
    finite_luma = receiver_luma[np.isfinite(receiver_luma)]
    if finite_luma.size == 0:
        return factor

    global_ref = max(float(np.percentile(finite_luma, 85.0)), 1.0)
    reference = _receiver_shadow_reference_luminance(
        luma,
        mask,
        radius=max(2, int(radius)),
        global_ref=global_ref,
    )
    reference = np.maximum(reference, global_ref * 0.25)
    dark_ratio = np.clip((reference - luma) / np.maximum(reference, 1.0), 0.0, 0.85)

    # Broad receiver material/lighting gradients are not cast shadows. Keep only
    # local contrast that rises above a small darkening threshold.
    shadow_amount = np.clip((dark_ratio - 0.08) / 0.42, 0.0, 1.0)
    # Foreground RGB can be much darker than the table. Do not let the box
    # filter reinterpret cup/robot color as a cast shadow around its silhouette.
    # Smooth only receiver samples and normalize for missing samples at holes.
    filter_radius = max(1, radius // 5)
    receiver_weight = _box_filter(mask.astype(np.float32), filter_radius)
    shadow_amount = np.divide(
        _box_filter(shadow_amount * mask.astype(np.float32), filter_radius),
        receiver_weight,
        out=np.zeros_like(shadow_amount, dtype=np.float32),
        where=receiver_weight > 1e-4,
    )
    fade_radius = max(2, int(radius) // 3) if edge_fade_radius is None else int(edge_fade_radius)
    boundary_mask = mask
    if surface_boundary_mask is not None:
        candidate = np.asarray(surface_boundary_mask, dtype=bool)
        if candidate.shape != mask.shape:
            raise ValueError(
                f"Surface boundary mask shape {candidate.shape} does not match receiver mask {mask.shape}"
            )
        boundary_mask = candidate
    shadow_amount *= _receiver_interior_weight(boundary_mask, fade_radius)
    receiver_factor = 1.0 - float(strength) * 0.58 * shadow_amount
    factor[mask] = np.clip(receiver_factor[mask], 0.42, 1.0)
    return factor


def _inpaint_receiver_background(rgb_255: np.ndarray, receiver_mask: np.ndarray) -> np.ndarray:
    """Approximate the hidden background for a moving camera from the live frame."""
    rgb_u8 = np.clip(rgb_255, 0, 255).astype(np.uint8)
    mask = np.asarray(receiver_mask, dtype=bool)
    if not mask.any():
        return rgb_u8.astype(np.float32)

    try:
        import cv2

        mask_u8 = mask.astype(np.uint8) * 255
        return cv2.inpaint(rgb_u8, mask_u8, 5, cv2.INPAINT_TELEA).astype(np.float32)
    except Exception:
        pass

    filled = rgb_u8.astype(np.float32)
    unknown = mask.copy()
    for _ in range(64):
        if not unknown.any():
            break
        known_f = (~unknown).astype(np.float32)
        local_count = _box_filter(known_f, 1)
        can_fill = unknown & (local_count > 1e-4)
        if not can_fill.any():
            break
        for channel in range(3):
            local_sum = _box_filter(filled[..., channel] * known_f, 1)
            filled[can_fill, channel] = local_sum[can_fill] / local_count[can_fill]
        unknown[can_fill] = False

    if unknown.any():
        known = ~unknown
        fallback = filled[known].mean(axis=0) if known.any() else np.array([0.0, 0.0, 0.0], dtype=np.float32)
        filled[unknown] = fallback
    return filled


def composite_receiver_shadow(
    rgb: Any,
    receiver_mask: np.ndarray,
    background_rgb: np.ndarray | None,
    *,
    strength: float = 1.0,
) -> Any:
    """Replace receiver pixels with background RGB multiplied by estimated shadow."""
    rgb_255, had_batch, kind, metadata, normalized_float = _as_numpy_rgb(rgb)
    mask = np.asarray(receiver_mask, dtype=bool)
    if mask.shape != rgb_255.shape[:2]:
        raise ValueError(f"Receiver mask shape {mask.shape} does not match RGB shape {rgb_255.shape[:2]}")
    if not mask.any():
        return rgb

    if background_rgb is None:
        bg = _inpaint_receiver_background(rgb_255, mask)
    else:
        bg = np.asarray(background_rgb, dtype=np.float32)
        if bg.shape != rgb_255.shape:
            raise ValueError(f"Background shape {bg.shape} does not match RGB shape {rgb_255.shape}")

    factor = shadow_factor_from_receiver_luminance(rgb_255, mask, strength=strength)
    out = rgb_255.copy()
    out[mask] = bg[mask] * factor[mask, None]
    return _restore_rgb(
        out,
        had_batch=had_batch,
        kind=kind,
        metadata=metadata,
        normalized_float=normalized_float,
    )


def _load_background(path: str, *, resolution: tuple[int, int]) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nyx shadow composite background not found: {path}")
    from PIL import Image

    width, height = resolution
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((int(width), int(height))), dtype=np.float32)


def _add_matching_segmentation_camera(env: Any, camera: Any, *, matte_scale: int = 1) -> Any:
    matte_scale = max(1, int(matte_scale))
    width, height = (int(v) for v in camera.cam_resolution)
    segmentation_camera = env.scene.add_camera(
        model=camera.model,
        pos=camera.cam_pos,
        lookat=camera.cam_lookat,
        res=(width * matte_scale, height * matte_scale),
        fov=camera.cam_fov,
        up=camera.cam_up,
        aperture=camera.cam_aperture,
        GUI=False,
        debug=False,
    )
    attach_entity_name = getattr(camera, "attach_entity_name", "")
    attach_link_name = getattr(camera, "attach_link_name", "")
    if attach_entity_name:
        entity = env.entities[attach_entity_name]
        link = entity.get_link(attach_link_name)
        segmentation_camera.attach(link, camera.attach_T)
    setattr(segmentation_camera, "_eden_matte_scale", matte_scale)
    return segmentation_camera


def prepare_nyx_receiver_shadow_segmentation_cameras(
    env: Any,
    *,
    camera_names: list[str],
    matte_scale: int = 1,
) -> dict[str, Any]:
    """Create raw Genesis segmentation cameras before scene.build()."""
    segmentation_cameras: dict[str, Any] = {}

    def add_cameras() -> None:
        for camera_name in camera_names:
            camera = env.cameras.get(camera_name)
            if camera is None:
                continue
            segmentation_cameras[camera_name] = _add_matching_segmentation_camera(
                env,
                camera,
                matte_scale=matte_scale,
            )

    env.register_pre_build_hook(add_cameras)
    return segmentation_cameras


def prepare_nyx_shadow_light_camera(
    env: Any,
    *,
    position: tuple[float, float, float],
    lookat: tuple[float, float, float],
    resolution: int = 512,
    fov: float = 90.0,
) -> dict[str, Any]:
    """Create one shared light-space depth/segmentation camera before build."""
    holder: dict[str, Any] = {}

    def add_camera() -> None:
        holder["camera"] = env.scene.add_camera(
            model="pinhole",
            pos=position,
            lookat=lookat,
            res=(int(resolution), int(resolution)),
            fov=float(fov),
            up=(0.0, 1.0, 0.0),
            aperture=0.0,
            GUI=False,
            debug=False,
        )

    env.register_pre_build_hook(add_camera)
    holder.update(
        {
            "position": tuple(float(v) for v in position),
            "lookat": tuple(float(v) for v in lookat),
            "up": (0.0, 1.0, 0.0),
            "resolution": int(resolution),
            "fov": float(fov),
        }
    )
    return holder


def _to_numpy_aabb(value: Any) -> np.ndarray | None:
    try:
        import torch
    except Exception:  # pragma: no cover
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    box = np.asarray(value, dtype=np.float64)
    if box.ndim == 3:
        box = box[0]
    if box.shape != (2, 3) or not np.isfinite(box).all():
        return None
    return box


def _footprint_vertices_and_bbox(
    footprint: dict[str, Any] | None,
    xy_margin: float,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    from robotarena360.render.gaussian_shadow_gbuffer import footprint_world_vertices

    if footprint is None:
        return np.zeros((0, 3), dtype=np.float64), None
    try:
        vertices = footprint_world_vertices(footprint)
    except (KeyError, TypeError, ValueError):
        vertices = np.zeros((0, 3), dtype=np.float64)
    if not len(vertices):
        return vertices, None
    return vertices, (vertices[:, :2].min(axis=0) - float(xy_margin), vertices[:, :2].max(axis=0) + float(xy_margin))


def collect_foreground_aabbs(
    env: Any,
    foreground_names: list[str],
    *,
    z_floor: float | None = None,
    bbox: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[np.ndarray]:
    """World (2,3) AABBs of every foreground link/entity (gaussian-gbuffer only).

    Links without collision geometry fall back to their visual AABB.  Boxes
    entirely below ``z_floor`` or outside ``bbox`` (xy) are dropped.
    """
    aabbs: list[np.ndarray] = []
    for name in foreground_names:
        entity = env.entities.get(name) if hasattr(env.entities, "get") else None
        if entity is None:
            continue
        candidates: list[np.ndarray | None] = []
        try:
            links = list(getattr(entity, "links", None) or [])
        except Exception:  # pragma: no cover - defensive against non-rigid entities
            links = []
        sources = links if links else [entity]
        failures = 0
        for source in sources:
            # Links without collision geometry (e.g. visual-only gripper parts)
            # raise from get_AABB; fall back to the visual AABB, then skip.
            box = None
            for getter in ("get_AABB", "get_vAABB"):
                method = getattr(source, getter, None)
                if method is None:
                    continue
                try:
                    box = _to_numpy_aabb(method())
                except Exception:
                    box = None
                if box is not None:
                    break
            if box is None:
                failures += 1
                continue
            candidates.append(box)
        if failures and not candidates:
            print(f"[render] WARNING: could not read any AABB of foreground entity '{name}' ({failures} parts skipped).")
            continue
        for aabb in candidates:
            if aabb is None:
                continue
            if z_floor is not None and float(aabb[1, 2]) < float(z_floor):
                continue
            if bbox is not None and (
                aabb[1, 0] < bbox[0][0]
                or aabb[0, 0] > bbox[1][0]
                or aabb[1, 1] < bbox[0][1]
                or aabb[0, 1] > bbox[1][1]
            ):
                continue
            aabbs.append(aabb)
    return aabbs


def collect_foreground_world_points(
    env: Any,
    foreground_names: list[str],
    *,
    footprint: dict[str, Any] | None = None,
    z_floor: float | None = None,
    xy_margin: float = 0.6,
    aabb_pad: float = 0.1,
) -> np.ndarray:
    """World points that a shadow light frustum must cover (gaussian-gbuffer only).

    The set is the lighting footprint polygon plus the padded corners of every
    foreground link/entity AABB that sits above ``z_floor`` and overlaps the
    footprint bounding box expanded by ``xy_margin``.  Robot columns far below
    the table are deliberately dropped so the frustum stays tight.
    """
    from robotarena360.render.gaussian_shadow_gbuffer import foreground_world_points_from_aabbs

    point_sets: list[np.ndarray] = []
    vertices, bbox = _footprint_vertices_and_bbox(footprint, xy_margin)
    if len(vertices):
        point_sets.append(vertices)
    aabbs = collect_foreground_aabbs(env, foreground_names, z_floor=z_floor, bbox=bbox)
    corners = foreground_world_points_from_aabbs(aabbs, pad=aabb_pad)
    if len(corners):
        point_sets.append(corners)
    if not point_sets:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(point_sets, axis=0)


def _apply_light_camera_frustum(camera: Any, *, position: Any, lookat: Any, up: Any, fov: float) -> None:
    """Re-aim a Genesis rasterizer camera and change its vertical FOV after build.

    Newer Genesis exposes ``set_params(fov=)``; the pinned Genesis 1.2 build only
    stores ``_fov`` and re-reads ``camera.fov`` inside ``Rasterizer.update_camera``,
    which ``set_pose`` triggers.  Both paths are handled, and the rasterizer is
    refreshed explicitly when it is reachable so the new FOV is never stale.
    """
    set_params = getattr(camera, "set_params", None)
    if callable(set_params):
        set_params(fov=float(fov))
    else:
        setattr(camera, "_fov", float(fov))
    camera.set_pose(
        pos=tuple(float(v) for v in position),
        lookat=tuple(float(v) for v in lookat),
        up=tuple(float(v) for v in up),
    )
    rasterizer = getattr(camera, "_rasterizer", None)
    update_camera = getattr(rasterizer, "update_camera", None)
    if callable(update_camera):
        try:
            update_camera(camera)
        except Exception as exc:  # pragma: no cover - defensive; set_pose already refreshed
            print(f"[render] WARNING: rasterizer camera refresh after frustum refit failed: {type(exc).__name__}: {exc}")
    if abs(float(getattr(camera, "fov", fov)) - float(fov)) > 1e-6:
        raise RuntimeError(
            f"Light camera FOV could not be changed (requested {fov:.2f}, camera reports {float(camera.fov):.2f})"
        )


def refit_nyx_shadow_light_frustum(
    env: Any,
    light_camera: dict[str, Any],
    *,
    foreground_names: list[str],
    lighting_footprint: dict[str, Any] | None = None,
    pad_deg: float = 4.0,
    min_fov_deg: float = 10.0,
    max_fov_deg: float = 120.0,
    mode: str = "episode",
    reason: str = "",
    xy_margin: float = 0.6,
    aabb_pad: float = 0.1,
) -> bool:
    """Point the shared light camera at the workspace and narrow its FOV.

    Only the ``gaussian-gbuffer`` mode calls this.  ``episode`` refits from
    scratch; ``adaptive`` keeps the current frustum while it still contains
    every point and otherwise only grows it.  Returns True when the camera
    changed, in which case registered compositors drop their temporal history.
    """
    from robotarena360.render.gaussian_shadow_gbuffer import fit_light_frustum, frustum_contains_points

    camera = light_camera.get("camera")
    if camera is None:
        raise RuntimeError("Shadow light frustum refit requires the shared light camera")
    if getattr(camera, "_raytracer", None) is not None:
        print("[render] WARNING: shadow light camera is ray traced; frustum refit skipped.")
        return False
    z_floor = None
    if lighting_footprint is not None and "plane_origin" in lighting_footprint:
        z_floor = float(np.asarray(lighting_footprint["plane_origin"], dtype=np.float64)[2]) - 0.05
    points = collect_foreground_world_points(
        env,
        foreground_names,
        footprint=lighting_footprint,
        z_floor=z_floor,
        xy_margin=xy_margin,
        aabb_pad=aabb_pad,
    )
    if len(points) == 0:
        print(f"[render] shadow light frustum {reason}: no workspace points; keeping fov={float(light_camera['fov']):.2f}")
        return False
    position = np.asarray(light_camera["position"], dtype=np.float64)
    current_fov = float(light_camera["fov"])
    current_lookat = np.asarray(light_camera["lookat"], dtype=np.float64)
    current_up = np.asarray(light_camera.get("up", (0.0, 1.0, 0.0)), dtype=np.float64)
    if mode == "adaptive" and int(light_camera.get("_fit_count", 0)) > 0:
        if frustum_contains_points(position, current_lookat, current_fov, points, margin_deg=0.5 * float(pad_deg)):
            return False
    lookat, fov, up = fit_light_frustum(
        position,
        points,
        pad_deg=pad_deg,
        min_fov_deg=min_fov_deg,
        max_fov_deg=max_fov_deg,
        up=current_up,
    )
    if mode == "adaptive" and int(light_camera.get("_fit_count", 0)) > 0:
        fov = max(fov, current_fov)
    changed = (
        abs(fov - current_fov) > 1e-3
        or float(np.linalg.norm(lookat - current_lookat)) > 1e-4
        or float(np.linalg.norm(up - current_up)) > 1e-4
    )
    _apply_light_camera_frustum(camera, position=position, lookat=lookat, up=up, fov=fov)
    light_camera["lookat"] = tuple(float(v) for v in lookat)
    light_camera["up"] = tuple(float(v) for v in up)
    light_camera["fov"] = float(fov)
    light_camera["_fit_count"] = int(light_camera.get("_fit_count", 0)) + 1
    light_camera.pop("_foreground_depth", None)
    consumers = light_camera.get("_depth_consumers")
    if consumers is not None:
        consumers.clear()
    print(
        f"[render] shadow light frustum {reason}: mode={mode} fov={fov:.2f}deg (was {current_fov:.2f}) "
        f"lookat=({lookat[0]:.3f}, {lookat[1]:.3f}, {lookat[2]:.3f}) points={len(points)} changed={changed}"
    )
    if changed:
        for compositor in light_camera.get("_compositors", []):
            compositor.reset_temporal_history()
    return changed


def _entity_segmentation_ids(env: Any, entity_names: list[str]) -> np.ndarray:
    # Genesis may allocate separate segmentation indices to links/geometries
    # belonging to one rigid entity. A one-to-one dictionary silently keeps
    # only the last id, causing most robot links and multi-part objects to be
    # omitted from the live foreground overlay.
    entity_indices: set[int] = set()
    for name in entity_names:
        entity = env.entities.get(name)
        if entity is not None:
            entity_indices.add(int(entity.idx))

    ids: list[int] = []
    for seg_idx, scene_elem in env.scene.segmentation_idx_dict.items():
        entity_idx = scene_elem[0] if isinstance(scene_elem, (list, tuple)) else scene_elem
        if int(entity_idx) in entity_indices:
            ids.append(int(seg_idx))
    return np.asarray(sorted(set(ids)), dtype=np.int64)


@dataclass
class NyxReceiverShadowCompositor:
    """Runtime wrapper that removes visible receiver pixels from final RGB."""

    env: Any
    camera_name: str
    receiver_names: list[str]
    background_path: str | None
    strength: float = 1.0
    segmentation_camera: Any | None = None
    clean_rerender: bool = False
    cache_clean_background: bool = False
    geometry_mode: str = "plane-catcher"
    geometry_renderer: Any | None = None
    geometry_camera_name: str | None = None
    geometry_subset_name: str | None = None
    lighting_footprint: dict[str, Any] | None = None
    light_camera: dict[str, Any] | None = None
    foreground_names: list[str] | None = None
    foreground_feather_radius: int = 0
    foreground_matte_mode: str = "hard"
    matte_scale: int = 1
    temporal_history_weight: float = 0.0
    temporal_mode: str = "screen"
    pcf_radius: int = 3
    # gaussian-gbuffer only; the defaults leave every other mode untouched.
    gbuffer_params: Any | None = None
    gbuffer_alpha_threshold: float = 0.35
    gbuffer_depth_edge_rel: float = 0.03
    gbuffer_dist_threshold: float = 0.0
    gbuffer_normal_smooth_radius: int = 4
    receiver_radius: float = 1.5
    outside_footprint_weight: float = 1.0
    foreground_exclusion_pad: float = 0.01
    strength_mode: str = "manual"
    strength_history_weight: float = 0.9
    frustum_fit_mode: str = "fixed"
    frustum_pad_deg: float = 4.0
    frustum_min_fov_deg: float = 10.0
    frustum_max_fov_deg: float = 120.0
    debug_dir: str | None = None
    debug_every: int = 25

    def __post_init__(self) -> None:
        self.camera = self.env.cameras[self.camera_name]
        resolution = tuple(int(v) for v in self.camera.cam_resolution)
        self.background_rgb = (
            _load_background(self.background_path, resolution=resolution)
            if self.background_path is not None
            else None
        )
        self.receiver_segmentation_ids = _entity_segmentation_ids(self.env, self.receiver_names)
        self.foreground_segmentation_ids = _entity_segmentation_ids(self.env, self.foreground_names or [])
        if self.receiver_segmentation_ids.size == 0:
            raise ValueError(
                "Nyx shadow composite could not resolve segmentation ids for receiver entities: "
                + ", ".join(self.receiver_names)
            )
        if self.segmentation_camera is None:
            self.segmentation_camera = self._make_segmentation_camera()
        self._original_render_rgb: Callable[[], Any] | None = None
        self._cached_clean_background: Any | None = None
        self._previous_shadow_factor: np.ndarray | None = None
        self._previous_shadow_valid: np.ndarray | None = None
        self._previous_shadow_camera: dict[str, Any] | None = None
        self._last_foreground_coverage: np.ndarray | None = None
        self._last_receiver_coverage: np.ndarray | None = None
        self._geometry_warning_emitted = False
        self._geometry_diagnostics_emitted = False
        self.render_count = 0
        self.total_render_seconds = 0.0
        self.flicker_stats: dict[str, float] = {
            "raw_sum": 0.0,
            "raw_count": 0,
            "post_sum": 0.0,
            "post_count": 0,
            "frames_static": 0,
            "frames": 0,
        }
        self._gbuffer_cache: dict[str, Any] | None = None
        self._prev_raw_factor: np.ndarray | None = None
        self._prev_raw_valid: np.ndarray | None = None
        self._prev_post_factor: np.ndarray | None = None
        self._prev_post_valid: np.ndarray | None = None
        self._prev_pose_key: Any = None
        self._debug_warning_emitted = False
        self._nyx_shadow_ratio: float | None = None
        self._effective_strength: float | None = None
        if self.geometry_mode == "gaussian-gbuffer" and self.light_camera is not None:
            self.light_camera.setdefault("_compositors", []).append(self)

    def reset_temporal_history(self) -> None:
        """Drop shadow history (after a light-frustum refit or episode reset)."""
        self._previous_shadow_factor = None
        self._previous_shadow_valid = None
        self._previous_shadow_camera = None
        self._prev_raw_factor = None
        self._prev_raw_valid = None
        self._prev_post_factor = None
        self._prev_post_valid = None
        self._prev_pose_key = None

    def flicker_report(self) -> dict[str, float]:
        """Mean |delta factor| per static frame before and after temporal filtering."""
        stats = self.flicker_stats
        return {
            "flicker_raw": stats["raw_sum"] / max(float(stats["raw_count"]), 1.0),
            "flicker_post": stats["post_sum"] / max(float(stats["post_count"]), 1.0),
            "frames_static": int(stats["frames_static"]),
            "frames": int(stats["frames"]),
            "nyx_shadow_ratio": self._nyx_shadow_ratio,
            "effective_strength": self._effective_strength if self._effective_strength is not None else self.strength,
        }

    def _update_effective_strength(self, bounce_rgb: Any, segmentation: np.ndarray, factor: np.ndarray, valid: np.ndarray) -> None:
        """gaussian-gbuffer: derive the composite strength from Nyx's own proxy shadow."""
        if self.strength_mode != "nyx-match":
            self._effective_strength = None
            return
        from robotarena360.render.gaussian_shadow_gbuffer import estimate_nyx_shadow_ratio

        proxy = np.isin(segmentation, self.receiver_segmentation_ids) & np.asarray(valid, dtype=bool)
        ratio = estimate_nyx_shadow_ratio(_as_numpy_rgb(bounce_rgb)[0], proxy, factor)
        if ratio is not None:
            if self._nyx_shadow_ratio is None:
                self._nyx_shadow_ratio = ratio
            else:
                w = float(np.clip(self.strength_history_weight, 0.0, 1.0))
                self._nyx_shadow_ratio = w * self._nyx_shadow_ratio + (1.0 - w) * ratio
        if self._nyx_shadow_ratio is not None:
            self._effective_strength = float(self.strength) * float(np.clip(1.0 - self._nyx_shadow_ratio, 0.02, 1.0))

    def _make_segmentation_camera(self) -> Any:
        try:
            return _add_matching_segmentation_camera(
                self.env,
                self.camera,
                matte_scale=self.matte_scale,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not create auxiliary Genesis segmentation camera for Nyx shadow composite. "
                "For Nyx, call prepare_nyx_receiver_shadow_segmentation_cameras(env, ...) before env.build()."
            ) from exc

    def segmentation_map(self) -> np.ndarray:
        if getattr(self.segmentation_camera, "_attached_link", None) is not None:
            self.segmentation_camera.move_to_attach()
        rendered = self.segmentation_camera.render(
            rgb=False,
            depth=False,
            segmentation=True,
            colorize_seg=False,
            normal=False,
        )
        segm = rendered[2] if isinstance(rendered, tuple) else rendered
        try:
            import torch
        except Exception:  # pragma: no cover
            torch = None
        if torch is not None and isinstance(segm, torch.Tensor):
            segm_np = segm.detach().cpu().numpy()
        else:
            segm_np = np.asarray(segm)
        if segm_np.ndim == 3 and segm_np.shape[0] == 1:
            segm_np = segm_np[0]
        if segm_np.ndim == 3 and segm_np.shape[-1] == 1:
            segm_np = segm_np[..., 0]
        scale = max(1, int(getattr(self.segmentation_camera, "_eden_matte_scale", self.matte_scale)))
        target_width, target_height = (int(v) for v in self.camera.cam_resolution)
        if scale > 1:
            expected_shape = (target_height * scale, target_width * scale)
            if segm_np.shape != expected_shape:
                raise ValueError(
                    f"Supersampled segmentation shape {segm_np.shape} does not match {expected_shape}"
                )
            blocks = segm_np.reshape(target_height, scale, target_width, scale)
            foreground_high = np.isin(blocks, self.foreground_segmentation_ids)
            receiver_high = np.isin(blocks, self.receiver_segmentation_ids)
            self._last_foreground_coverage = foreground_high.mean(axis=(1, 3), dtype=np.float32)
            self._last_receiver_coverage = receiver_high.mean(axis=(1, 3), dtype=np.float32)
            # Preserve an integer-id map for existing receiver/foreground logic.
            # The center sample is deterministic; coverage drives edge compositing.
            center = min(scale - 1, scale // 2)
            segm_np = blocks[:, center, :, center]
        else:
            self._last_foreground_coverage = np.isin(
                segm_np,
                self.foreground_segmentation_ids,
            ).astype(np.float32)
            self._last_receiver_coverage = np.isin(
                segm_np,
                self.receiver_segmentation_ids,
            ).astype(np.float32)
        return segm_np

    def receiver_mask(self, segmentation: np.ndarray | None = None) -> np.ndarray:
        segm_np = self.segmentation_map() if segmentation is None else np.asarray(segmentation)
        return np.isin(segm_np, self.receiver_segmentation_ids)

    @staticmethod
    def _numpy(value: Any) -> np.ndarray:
        try:
            import torch
        except Exception:  # pragma: no cover
            torch = None
        if torch is not None and isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def _camera_rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the live (including attached wrist) camera origin and rays."""
        camera = self.segmentation_camera
        if getattr(camera, "_attached_link", None) is not None:
            camera.move_to_attach()
        position = self._numpy(camera.get_pos()).reshape(-1, 3)[0]
        lookat = self._numpy(camera.get_lookat()).reshape(-1, 3)[0]
        up = self._numpy(camera.get_up()).reshape(-1, 3)[0]
        width, height = (int(v) for v in self.camera.cam_resolution)
        return pinhole_rays_world(
            width=width,
            height=height,
            fov_y_deg=float(self.camera.cam_fov),
            position=position,
            lookat=lookat,
            up=up,
        )

    def _camera_state(self) -> dict[str, Any]:
        camera = self.segmentation_camera
        if getattr(camera, "_attached_link", None) is not None:
            camera.move_to_attach()
        return {
            "position": self._numpy(camera.get_pos()).reshape(-1, 3)[0].astype(np.float64),
            "lookat": self._numpy(camera.get_lookat()).reshape(-1, 3)[0].astype(np.float64),
            "up": self._numpy(camera.get_up()).reshape(-1, 3)[0].astype(np.float64),
            "fov_y_deg": float(self.camera.cam_fov),
        }

    def _stabilize_shadow(
        self,
        shadow_factor: np.ndarray,
        valid: np.ndarray,
        receiver_points: np.ndarray,
    ) -> np.ndarray:
        if self.temporal_mode == "off" or self.temporal_history_weight <= 0.0:
            self._previous_shadow_factor = np.asarray(shadow_factor, dtype=np.float32).copy()
            self._previous_shadow_valid = np.asarray(valid, dtype=bool).copy()
            self._previous_shadow_camera = None
            return self._previous_shadow_factor.copy()
        camera_state = self._camera_state()
        if self.temporal_mode == "plane-reproject":
            stabilized = reproject_shadow_history(
                shadow_factor,
                self._previous_shadow_factor,
                receiver_points,
                valid,
                previous_valid_mask=self._previous_shadow_valid,
                previous_camera=self._previous_shadow_camera,
                current_camera=camera_state,
                history_weight=float(self.temporal_history_weight),
            )
        else:
            stabilized = temporal_stabilize_shadow(
                shadow_factor,
                self._previous_shadow_factor,
                valid,
                history_weight=float(self.temporal_history_weight),
            )
        self._previous_shadow_factor = np.asarray(stabilized, dtype=np.float32).copy()
        self._previous_shadow_valid = np.asarray(valid, dtype=bool).copy()
        self._previous_shadow_camera = camera_state
        return stabilized

    def _shared_foreground_light_depth(self) -> np.ndarray:
        """Render one foreground-only light-depth map and share it across cameras.

        The first camera requested in a simulation frame refreshes the map.  A
        second, different camera consumes the same map; another request from a
        camera that already consumed it starts the next pair.  This also does
        the right thing when an application renders only one of the cameras.
        """
        if self.light_camera is None or self.light_camera.get("camera") is None:
            raise RuntimeError("Shadow mode is missing its shared light-space camera")
        consumers = self.light_camera.setdefault("_depth_consumers", set())
        cached = self.light_camera.get("_foreground_depth")
        if cached is None or self.camera_name in consumers:
            if self.geometry_mode == "gaussian-gbuffer" and self.frustum_fit_mode == "adaptive":
                refit_nyx_shadow_light_frustum(
                    self.env,
                    self.light_camera,
                    foreground_names=list(self.foreground_names or []),
                    lighting_footprint=self.lighting_footprint,
                    pad_deg=self.frustum_pad_deg,
                    min_fov_deg=self.frustum_min_fov_deg,
                    max_fov_deg=self.frustum_max_fov_deg,
                    mode="adaptive",
                    reason=f"adaptive {self.camera_name} frame {self.render_count}",
                )
            light_render = self.light_camera["camera"].render(
                rgb=False,
                depth=True,
                segmentation=True,
                colorize_seg=False,
                normal=False,
            )
            if not isinstance(light_render, tuple) or len(light_render) < 3:
                raise RuntimeError("Light-space camera did not return depth and segmentation buffers")
            light_depth = self._numpy(light_render[1])
            light_segmentation = self._numpy(light_render[2])
            light_depth = np.squeeze(light_depth)
            light_segmentation = np.squeeze(light_segmentation)
            cached = np.where(
                np.isin(light_segmentation, self.foreground_segmentation_ids),
                light_depth,
                np.inf,
            )
            self.light_camera["_foreground_depth"] = cached
            consumers.clear()
        consumers.add(self.camera_name)
        return np.asarray(cached)

    def _shadow_factor(self, receiver_points: np.ndarray, valid: np.ndarray) -> np.ndarray:
        light_depth = self._shared_foreground_light_depth()
        shadow_factor = shadow_factor_from_light_depth(
            receiver_points,
            light_depth,
            light_position=np.asarray(self.light_camera["position"], dtype=np.float64),
            light_lookat=np.asarray(self.light_camera["lookat"], dtype=np.float64),
            light_up=np.asarray(self.light_camera["up"], dtype=np.float64),
            light_fov_y_deg=float(self.light_camera["fov"]),
            valid_receiver_mask=valid,
            bias=0.003,
            pcf_radius=self.pcf_radius,
        )
        return self._stabilize_shadow(shadow_factor, valid, receiver_points)

    def _composite_geometry_shadow(
        self,
        bounce_rgb: Any,
        clean_rgb: Any,
        segmentation: np.ndarray,
        receiver_points: np.ndarray,
        valid: np.ndarray,
        *,
        shadow_factor: np.ndarray | None = None,
    ) -> Any:
        if shadow_factor is None:
            shadow_factor = self._shadow_factor(receiver_points, valid)
        # gaussian-gbuffer may calibrate the strength against Nyx's proxy
        # shadow; every other mode leaves _effective_strength at None.
        strength = float(self._effective_strength) if self._effective_strength is not None else float(self.strength)
        foreground_coverage = self._last_foreground_coverage
        if foreground_coverage is None or foreground_coverage.shape != segmentation.shape:
            foreground_coverage = np.isin(
                segmentation,
                self.foreground_segmentation_ids,
            ).astype(np.float32)
        foreground = foreground_coverage >= 0.5
        clean_255 = _as_numpy_rgb(clean_rgb)[0]
        bounce_255, had_batch, kind, metadata, normalized_float = _as_numpy_rgb(bounce_rgb)
        if not self._geometry_diagnostics_emitted:
            receiver = np.asarray(valid, dtype=bool) & ~foreground
            receiver_count = int(np.count_nonzero(receiver))
            image_count = int(receiver.size)
            shadowed_count = int(np.count_nonzero(receiver & (shadow_factor < 0.98)))
            strong_count = int(np.count_nonzero(receiver & (shadow_factor < 0.50)))
            proxy_delta = (
                float(np.mean(np.abs(clean_255[receiver].astype(np.float32) - bounce_255[receiver].astype(np.float32))))
                if receiver_count
                else 0.0
            )
            receiver_fraction = receiver_count / max(image_count, 1)
            shadowed_fraction = shadowed_count / max(receiver_count, 1)
            strong_fraction = strong_count / max(receiver_count, 1)
            print(
                f"[render] {self.camera_name} {self.geometry_mode} diagnostics: "
                f"receiver={receiver_count}/{image_count} ({receiver_fraction:.1%}), "
                f"shadowed={shadowed_count}/{receiver_count} ({shadowed_fraction:.1%}), "
                f"strong={strong_count}/{receiver_count} ({strong_fraction:.1%}), "
                f"clean/proxy mean |RGB| delta={proxy_delta:.2f}/255."
            )
            self._geometry_diagnostics_emitted = True
        # Apply shadows to the Gaussian background first. Nyx foreground RGB is
        # anti-aliased against the internal proxy, so mixed inner-boundary
        # pixels need conservative spill rejection rather than mask dilation.
        out = composite_shadow_layers(
            clean_255,
            bounce_255,
            shadow_factor,
            valid,
            np.zeros_like(foreground),
            strength=strength,
        )
        # Segmentation classifies Nyx's anti-aliased boundary as foreground, so
        # the normal receiver composite has no background shadow underneath
        # pixels later rejected as mixed coverage. Extend only the scalar
        # visibility from the nearest valid receiver into this narrow inner
        # boundary. The Gaussian color still comes from the pixel itself.
        foreground_boundary = (foreground_coverage > 0.0) & (foreground_coverage < 1.0)
        if self.foreground_matte_mode == "spill-reject":
            foreground_boundary |= foreground & ~erode_binary_mask(
                foreground,
                radius=max(1, int(self.foreground_feather_radius)),
            )
        shadow_source = np.asarray(valid, dtype=bool) & ~foreground
        if foreground_boundary.any() and shadow_source.any():
            try:
                from scipy.ndimage import distance_transform_edt

                nearest_receiver = distance_transform_edt(
                    ~shadow_source,
                    return_distances=False,
                    return_indices=True,
                )
                boundary_factor = np.asarray(shadow_factor, dtype=np.float32)[tuple(nearest_receiver)]
                boundary_visibility = np.clip(
                    1.0 - strength * (1.0 - boundary_factor),
                    0.0,
                    1.0,
                )
                out[foreground_boundary] = (
                    clean_255[foreground_boundary]
                    * boundary_visibility[foreground_boundary][:, None]
                )
            except Exception:
                pass
        if self.foreground_matte_mode == "coverage":
            out = _composite_coverage_foreground(out, bounce_255, foreground_coverage)
        elif self.foreground_matte_mode == "spill-reject":
            out = _composite_decontaminated_foreground(
                out,
                bounce_255,
                foreground,
                radius=max(1, int(self.foreground_feather_radius)),
            )
        else:
            out = _composite_decontaminated_foreground(
                out,
                bounce_255,
                foreground,
                radius=0,
            )
        return _restore_rgb(
            out,
            had_batch=had_batch,
            kind=kind,
            metadata=metadata,
            normalized_float=normalized_float,
        )

    def _compose_native_catcher(
        self,
        bounce_rgb: Any,
        clean_rgb: Any,
        segmentation: np.ndarray,
    ) -> Any:
        """Transfer Nyx's native receiver shadow onto the Gaussian background.

        Unlike ``plane-catcher``, this path does not reconstruct a shadow from a
        low-resolution auxiliary depth map.  Nyx renders its normal ray-traced
        shadow onto the smooth, low-frequency lighting proxy, and we estimate
        only the local multiplicative visibility from those receiver pixels.
        The proxy color and geometry never enter the final image.
        """
        receiver = np.isin(segmentation, self.receiver_segmentation_ids)
        bounce_255 = _as_numpy_rgb(bounce_rgb)[0]
        surface_boundary = receiver
        receiver_points = np.zeros((*receiver.shape, 3), dtype=np.float64)
        if self.lighting_footprint is not None and self.segmentation_camera is not None:
            # Use the projected polygon for the fade boundary. Receiver
            # segmentation has holes at every robot/object pixel; fading at
            # those holes suppresses precisely the desired contact shadow.
            origin, rays = self._camera_rays()
            surface_points, surface_valid = intersect_rays_with_plane(
                origin,
                rays,
                plane_origin=np.asarray(self.lighting_footprint["plane_origin"], dtype=np.float64),
                plane_normal=np.asarray(self.lighting_footprint["plane_normal"], dtype=np.float64),
            )
            surface_boundary = surface_valid & footprint_mask_from_world_points(
                surface_points,
                self.lighting_footprint,
            )
            receiver_points = surface_points
        else:
            try:
                from scipy.ndimage import binary_fill_holes

                surface_boundary = binary_fill_holes(receiver)
            except Exception:
                pass
        shadow_factor = shadow_factor_from_receiver_luminance(
            bounce_255,
            receiver,
            strength=1.0,
            radius=31,
            surface_boundary_mask=surface_boundary,
        )
        shadow_factor = self._stabilize_shadow(shadow_factor, receiver, receiver_points)
        return self._composite_geometry_shadow(
            bounce_rgb,
            clean_rgb,
            segmentation,
            np.zeros((*receiver.shape, 3), dtype=np.float32),
            receiver,
            shadow_factor=shadow_factor,
        )

    def _compose_plane_catcher(self, bounce_rgb: Any, clean_rgb: Any, segmentation: np.ndarray) -> Any:
        if self.lighting_footprint is None or self.light_camera is None:
            raise RuntimeError("Plane-catcher shadow mode is missing footprint/light-camera inputs")
        origin, rays = self._camera_rays()
        receiver_points, valid = intersect_rays_with_plane(
            origin,
            rays,
            plane_origin=np.asarray(self.lighting_footprint["plane_origin"], dtype=np.float64),
            plane_normal=np.asarray(self.lighting_footprint["plane_normal"], dtype=np.float64),
        )
        valid &= footprint_mask_from_world_points(receiver_points, self.lighting_footprint)
        # The proxy segmentation is a conservative screen-space validity mask:
        # it rejects occluded pixels and any Gaussian/background area outside
        # the actual lighting polygon before the clean Gaussian is modified.
        valid &= np.isin(segmentation, self.receiver_segmentation_ids)
        return self._composite_geometry_shadow(
            bounce_rgb,
            clean_rgb,
            segmentation,
            receiver_points,
            valid,
        )

    def _compose_gaussian_depth(self, bounce_rgb: Any, clean_rgb: Any, segmentation: np.ndarray) -> Any:
        if (
            self.geometry_renderer is None
            or self.geometry_camera_name is None
            or self.lighting_footprint is None
            or self.light_camera is None
            or self.light_camera.get("camera") is None
        ):
            raise RuntimeError("Gaussian-depth shadow mode is missing geometry/light-camera inputs")

        camera = self.segmentation_camera
        if getattr(camera, "_attached_link", None) is not None:
            camera.move_to_attach()
        transform = camera.get_transform()
        buffers = self.geometry_renderer.render_buffers(
            self.geometry_camera_name,
            transform[:3, 3],
            transform[:3, :3],
            subset=self.geometry_subset_name,
        )
        depth = self._numpy(buffers["depth"])
        alpha = self._numpy(buffers["alpha"])
        if depth.ndim == 3:
            depth = depth[..., 0]
        if alpha.ndim == 3:
            alpha = alpha[..., 0]

        position = self._numpy(camera.get_pos()).reshape(-1, 3)[0]
        lookat = self._numpy(camera.get_lookat()).reshape(-1, 3)[0]
        up = self._numpy(camera.get_up()).reshape(-1, 3)[0]
        width, height = (int(v) for v in self.camera.cam_resolution)
        origin, rays = pinhole_rays_world(
            width=width,
            height=height,
            fov_y_deg=float(self.camera.cam_fov),
            position=position,
            lookat=lookat,
            up=up,
        )
        _, _, forward = camera_basis(position, lookat, up)
        receiver_points, valid_depth = unproject_camera_depth(depth, rays, origin=origin, forward=forward)
        valid = valid_depth & np.isfinite(alpha) & (alpha >= 0.35)
        valid &= footprint_mask_from_world_points(receiver_points, self.lighting_footprint)
        foreground = np.isin(segmentation, self.foreground_segmentation_ids)
        valid &= ~foreground
        valid = erode_binary_mask(valid, radius=1)

        return self._composite_geometry_shadow(
            bounce_rgb,
            clean_rgb,
            segmentation,
            receiver_points,
            valid,
        )

    def _compose_gaussian_gbuffer(self, bounce_rgb: Any, clean_rgb: Any, segmentation: np.ndarray) -> Any:
        """Deterministic full-scene G-buffer shadow (see gaussian_shadow_gbuffer)."""
        if (
            self.geometry_renderer is None
            or self.geometry_camera_name is None
            or self.light_camera is None
            or self.light_camera.get("camera") is None
        ):
            raise RuntimeError("Gaussian-gbuffer shadow mode is missing geometry/light-camera inputs")
        import torch

        from robotarena360.render.gaussian_shadow_gbuffer import (
            GBufferShadowParams,
            LightFrustum,
            flicker_update,
            gbuffer_receiver_geometry,
            points_inside_boxes,
            shadow_factor_gbuffer,
            smooth_edge_factor,
        )

        params = self.gbuffer_params or GBufferShadowParams()
        camera = self.segmentation_camera
        if getattr(camera, "_attached_link", None) is not None:
            camera.move_to_attach()
        transform = camera.get_transform()
        state = self._camera_state()
        pose_key = (
            np.round(state["position"], 5).tobytes(),
            np.round(state["lookat"], 5).tobytes(),
            np.round(state["up"], 5).tobytes(),
        )

        cache = self._gbuffer_cache
        if cache is None or cache["key"] != pose_key:
            buffers = self.geometry_renderer.render_buffers(
                self.geometry_camera_name,
                transform[:3, 3],
                transform[:3, :3],
                subset=None,
                depth_ratio=1.0,
            )
            # Prefer the rasterized per-Gaussian normal: the depth-gradient
            # normal carries wrinkle-scale noise on cloth and far surfaces.
            normal = buffers.get("render_normal")
            if normal is None:
                normal = buffers.get("normal")
            if normal is None or "depth" not in buffers or "alpha" not in buffers:
                raise RuntimeError("Gaussian renderer did not return depth/alpha/normal buffers")
            dist = buffers.get("distortion") if self.gbuffer_dist_threshold > 0.0 else None
            geometry = gbuffer_receiver_geometry(
                buffers["depth"],
                buffers["alpha"],
                normal,
                cam_position=state["position"],
                cam_lookat=state["lookat"],
                cam_up=state["up"],
                fov_y_deg=float(state["fov_y_deg"]),
                alpha_threshold=float(self.gbuffer_alpha_threshold),
                depth_edge_rel=float(self.gbuffer_depth_edge_rel),
                dist=dist,
                dist_threshold=float(self.gbuffer_dist_threshold),
                normal_smooth_radius=int(self.gbuffer_normal_smooth_radius),
            )
            points = geometry["points"]
            valid_geom = geometry["valid"]
            points_np = points.detach().cpu().numpy().astype(np.float64)
            footprint_weight = None
            if self.lighting_footprint is not None:
                centroid = np.asarray(self.lighting_footprint["plane_origin"], dtype=np.float64)
                if self.receiver_radius > 0.0:
                    within = np.linalg.norm(points_np - centroid[None, None, :], axis=-1) <= float(self.receiver_radius)
                    valid_geom = valid_geom & torch.as_tensor(within, device=valid_geom.device)
                if self.outside_footprint_weight < 1.0:
                    inside = footprint_mask_from_world_points(points_np, self.lighting_footprint)
                    footprint_weight = torch.as_tensor(
                        np.where(inside, 1.0, float(self.outside_footprint_weight)).astype(np.float32),
                        device=points.device,
                    )
            cache = {
                "key": pose_key,
                "points": points,
                "normals": geometry["normals"],
                "valid": valid_geom,
                "edge": geometry["edge"],
                "points_np": points_np,
                "footprint_weight": footprint_weight,
            }
            self._gbuffer_cache = cache

        foreground_coverage = self._last_foreground_coverage
        if foreground_coverage is not None and foreground_coverage.shape == segmentation.shape:
            foreground = foreground_coverage > 0.0
        else:
            foreground = np.isin(segmentation, self.foreground_segmentation_ids)
        device = cache["points"].device
        valid = cache["valid"] & ~torch.as_tensor(foreground, device=device)
        # The splat contains baked copies of the sim objects at the same poses.
        # Their surfaces coincide with the occluders and would read as (self-)
        # shadowed; exclude receivers inside any foreground body so boundary
        # pixels inherit the table's shadow instead of a dark outline.
        if self.foreground_exclusion_pad >= 0.0 and self.foreground_names:
            boxes = collect_foreground_aabbs(self.env, list(self.foreground_names))
            if boxes:
                valid &= ~points_inside_boxes(cache["points"], boxes, pad=float(self.foreground_exclusion_pad))

        light_depth_np = np.ascontiguousarray(self._shared_foreground_light_depth(), dtype=np.float32)
        light_depth = torch.as_tensor(light_depth_np, device=device)
        frustum = LightFrustum.from_holder(self.light_camera, tuple(light_depth.shape))
        result = shadow_factor_gbuffer(cache["points"], cache["normals"], valid, light_depth, frustum, params)
        factor = smooth_edge_factor(result["factor"], cache["edge"] & valid, valid)
        if cache["footprint_weight"] is not None:
            factor = 1.0 - cache["footprint_weight"] * (1.0 - factor)
        factor_np = factor.detach().cpu().numpy().astype(np.float32)
        valid_np = valid.detach().cpu().numpy()

        static = self._prev_pose_key == pose_key
        stats = self.flicker_stats
        if static:
            delta, count = flicker_update(self._prev_raw_factor, self._prev_raw_valid, factor_np, valid_np)
            stats["raw_sum"] += delta
            stats["raw_count"] += count
            stats["frames_static"] += 1
        self._prev_raw_factor = factor_np
        self._prev_raw_valid = valid_np
        self._update_effective_strength(bounce_rgb, segmentation, factor_np, valid_np)

        stabilized = self._stabilize_shadow(factor_np, valid_np, cache["points_np"])
        if static:
            delta, count = flicker_update(self._prev_post_factor, self._prev_post_valid, stabilized, valid_np)
            stats["post_sum"] += delta
            stats["post_count"] += count
        self._prev_post_factor = np.asarray(stabilized, dtype=np.float32).copy()
        self._prev_post_valid = valid_np
        self._prev_pose_key = pose_key
        stats["frames"] += 1

        if self.debug_dir:
            self._dump_gbuffer_debug(light_depth_np, factor_np, stabilized, valid_np, result)

        return self._composite_geometry_shadow(
            bounce_rgb,
            clean_rgb,
            segmentation,
            cache["points_np"],
            valid_np,
            shadow_factor=stabilized,
        )

    def _dump_gbuffer_debug(
        self,
        light_depth: np.ndarray,
        factor_raw: np.ndarray,
        factor_post: np.ndarray,
        valid: np.ndarray,
        result: dict[str, Any],
    ) -> None:
        if self.render_count % max(1, int(self.debug_every)) != 0:
            return
        try:
            import json

            from PIL import Image

            os.makedirs(self.debug_dir, exist_ok=True)
            tag = f"{self.camera_name}_{self.render_count:06d}"

            def save(name: str, values: np.ndarray) -> None:
                image = (np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
                Image.fromarray(image).save(os.path.join(self.debug_dir, f"{tag}_{name}.png"))

            finite = np.isfinite(light_depth) & (light_depth > 0.0)
            depth_vis = np.zeros(light_depth.shape, dtype=np.float32)
            if finite.any():
                lo, hi = np.percentile(light_depth[finite], (1.0, 99.0))
                depth_vis[finite] = 1.0 - np.clip((light_depth[finite] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            save("light_depth", depth_vis)
            save("factor_raw", factor_raw)
            save("factor_post", factor_post)
            save("valid", valid.astype(np.float32))
            save("n_dot_l", self._numpy(result["n_dot_l"]))
            report = self.flicker_report()
            report.update(
                {
                    "light_fov": float(self.light_camera["fov"]),
                    "light_lookat": [float(v) for v in self.light_camera["lookat"]],
                    "light_position": [float(v) for v in self.light_camera["position"]],
                    "receiver_pixels": int(np.count_nonzero(valid)),
                    "shadowed_pixels": int(np.count_nonzero(valid & (factor_raw < 0.98))),
                    "penumbra_world_mean": float(np.mean(self._numpy(result["penumbra_world"])[valid])) if valid.any() else 0.0,
                }
            )
            with open(os.path.join(self.debug_dir, f"{tag}_stats.json"), "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
        except Exception as exc:  # debug output must never abort an evaluation
            if not self._debug_warning_emitted:
                print(f"[render] WARNING: gbuffer debug dump failed: {type(exc).__name__}: {exc}")
                self._debug_warning_emitted = True

    def _render_clean_background(self) -> Any:
        if self._cached_clean_background is not None:
            return self._cached_clean_background
        if self.geometry_renderer is None or self.geometry_camera_name is None:
            raise RuntimeError(
                f"{self.geometry_mode} requires a Gaussian-only background renderer; "
                "refusing to expose the lighting proxy or mutate simulation entities"
            )

        # Never move simulation entities to manufacture a clean frame. Apart
        # from perturbing attached bodies, Nyx may retain the pre/post-move
        # images in its shared camera cache, producing stationary ghosts and
        # duplicate objects. Render the calibrated splats directly instead.
        camera = self.segmentation_camera
        if getattr(camera, "_attached_link", None) is not None:
            camera.move_to_attach()
        transform = camera.get_transform()
        clean = self.geometry_renderer.render(
            self.geometry_camera_name,
            transform[:3, 3],
            transform[:3, :3],
        )

        if self.cache_clean_background:
            try:
                import torch
            except Exception:  # pragma: no cover
                torch = None
            if torch is not None and isinstance(clean, torch.Tensor):
                clean = clean.clone()
            else:
                clean = np.asarray(clean).copy()
            self._cached_clean_background = clean
        return clean

    def compose(
        self,
        rgb: Any,
        *,
        receiver_mask: np.ndarray | None = None,
        allow_clean_rerender: bool = True,
    ) -> Any:
        mask = self.receiver_mask() if receiver_mask is None else np.asarray(receiver_mask, dtype=bool)
        background = self.background_rgb
        if self.clean_rerender and allow_clean_rerender:
            background = _as_numpy_rgb(self._render_clean_background())[0]
        return composite_receiver_shadow(
            rgb,
            mask,
            background,
            strength=self.strength,
        )

    def install(self) -> None:
        self._original_render_rgb = self.camera.render_rgb

        # Eden's streaming recorder captures inside ``Camera.render_rgb`` (``_record_frame``),
        # i.e. the raw Nyx frame with the receiver proxy visible, before this wrapper runs.
        # Suppress that capture and hand the recorder the composited frame instead, so the
        # video matches what the policy sees. The pre-streaming Eden API (a
        # ``_recording_frames`` list) is handled further down by overwriting the last entry.
        self._original_record_frame: Callable[..., Any] | None = None
        if hasattr(self.camera, "_recording") and hasattr(self.camera, "_record_frame"):
            self._original_record_frame = self.camera._record_frame
            self.camera._record_frame = lambda rgb, *, may_alias=False: None

        def render_rgb(camera_self: Any) -> Any:
            started = time.perf_counter()
            assert self._original_render_rgb is not None
            rgb = self._original_render_rgb()
            segmentation = self.segmentation_map()
            mask = self.receiver_mask(segmentation)
            if self.geometry_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"}:
                try:
                    clean = self._render_clean_background()
                    if self.geometry_mode == "native-catcher":
                        composited = self._compose_native_catcher(rgb, clean, segmentation)
                    elif self.geometry_mode == "gaussian-depth":
                        composited = self._compose_gaussian_depth(rgb, clean, segmentation)
                    elif self.geometry_mode == "gaussian-gbuffer":
                        composited = self._compose_gaussian_gbuffer(rgb, clean, segmentation)
                    else:
                        composited = self._compose_plane_catcher(rgb, clean, segmentation)
                except Exception as exc:
                    if self.geometry_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"}:
                        raise RuntimeError(
                            f"{self.geometry_mode} failed closed before producing a frame; "
                            "the lighting proxy will not be exposed"
                        ) from exc
                    if not self._geometry_warning_emitted:
                        print(
                            f"[render] WARNING: {self.geometry_mode} geometry shadow failed; "
                            "falling back to the legacy receiver-luminance catcher: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        self._geometry_warning_emitted = True
                    # Do not call the clean-rerender path again after it failed;
                    # the legacy fallback can reconstruct receiver pixels from
                    # the current live frame when no explicit background exists.
                    composited = self.compose(
                        rgb,
                        receiver_mask=mask,
                        allow_clean_rerender=False,
                    )
            else:
                composited = self.compose(rgb, receiver_mask=mask)
            if self._original_record_frame is not None:
                # Streaming recorder: record the composited frame (raw capture suppressed above).
                # may_alias=True makes the recorder copy it, since the compositor reuses buffers.
                self._original_record_frame(composited, may_alias=True)
            elif getattr(camera_self, "_uses_sensor_backend", False):
                frames = getattr(camera_self, "_recording_frames", None)
                if getattr(camera_self, "_is_recording", False) and frames:
                    frames[-1] = _as_numpy_rgb(composited)[0].clip(0, 255).astype(np.uint8)
            self.render_count += 1
            self.total_render_seconds += time.perf_counter() - started
            return composited

        self.camera.render_rgb = types.MethodType(render_rgb, self.camera)


def install_nyx_receiver_shadow_compositor(
    env: Any,
    *,
    camera_name: str,
    receiver_names: list[str],
    background_path: str | None,
    strength: float,
    segmentation_camera: Any | None = None,
    clean_rerender: bool = False,
    cache_clean_background: bool = False,
    geometry_mode: str = "plane-catcher",
    geometry_renderer: Any | None = None,
    geometry_camera_name: str | None = None,
    geometry_subset_name: str | None = None,
    lighting_footprint: dict[str, Any] | None = None,
    light_camera: dict[str, Any] | None = None,
    foreground_names: list[str] | None = None,
    foreground_feather_radius: int = 0,
    foreground_matte_mode: str = "hard",
    matte_scale: int = 1,
    temporal_history_weight: float = 0.0,
    temporal_mode: str = "screen",
    pcf_radius: int = 3,
    **gbuffer_kwargs: Any,
) -> NyxReceiverShadowCompositor | None:
    """Install a final-output receiver-removal wrapper for one camera.

    ``gbuffer_kwargs`` are the ``gaussian-gbuffer`` dataclass fields
    (``gbuffer_params``, ``frustum_fit_mode``, ``debug_dir`` ...); they are
    only passed by that mode.
    """
    if not receiver_names:
        return None
    compositor = NyxReceiverShadowCompositor(
        env=env,
        camera_name=camera_name,
        receiver_names=receiver_names,
        background_path=background_path,
        strength=strength,
        segmentation_camera=segmentation_camera,
        clean_rerender=clean_rerender,
        cache_clean_background=cache_clean_background,
        geometry_mode=geometry_mode,
        geometry_renderer=geometry_renderer,
        geometry_camera_name=geometry_camera_name,
        geometry_subset_name=geometry_subset_name,
        lighting_footprint=lighting_footprint,
        light_camera=light_camera,
        foreground_names=foreground_names,
        foreground_feather_radius=foreground_feather_radius,
        foreground_matte_mode=foreground_matte_mode,
        matte_scale=matte_scale,
        temporal_history_weight=temporal_history_weight,
        temporal_mode=temporal_mode,
        pcf_radius=pcf_radius,
        **gbuffer_kwargs,
    )
    compositor.install()
    installed = getattr(env, "_nyx_shadow_compositors", None)
    if installed is None:
        installed = []
        setattr(env, "_nyx_shadow_compositors", installed)
    installed.append(compositor)
    return compositor
