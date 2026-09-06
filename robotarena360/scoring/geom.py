"""Vectorized geometry over trajectories. Quaternions are ``wxyz`` (SPEC 1.2)."""

from __future__ import annotations

import numpy as np


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz -> (..., 3, 3) rotation matrices."""
    q = np.asarray(q, dtype=float)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=float)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def body_axis(q: np.ndarray, axis: int = 2) -> np.ndarray:
    """(..., 3) world direction of a body axis (0=x, 1=y, 2=z)."""
    return quat_to_matrix(q)[..., :, axis]


def tilt_angle_deg(q: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """(T,) angle in degrees between the body +z axis and ``reference`` (default world +z)."""
    ref = np.asarray([0.0, 0.0, 1.0]) if reference is None else np.asarray(reference, dtype=float)
    ref = ref / np.linalg.norm(ref)
    cos = np.clip(body_axis(q, 2) @ ref, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(T,) Euclidean distance between two (T, 3) series."""
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1)


def dist_xy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(T,) horizontal distance, ignoring z."""
    return np.linalg.norm(np.asarray(a)[..., :2] - np.asarray(b)[..., :2], axis=-1)


def xy_inside_bbox(point: np.ndarray, bbox: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """(T,) bool: is each (T,3) point inside the XY span of each (T,2,3) bbox?

    ``margin`` shrinks the box (positive) or grows it (negative).
    """
    lo = bbox[:, 0, :2] + margin
    hi = bbox[:, 1, :2] - margin
    p = np.asarray(point)[..., :2]
    return np.all((p >= lo) & (p <= hi), axis=-1)


def xy_overlap_fraction(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(T,) fraction of ``a``'s XY footprint that overlaps ``b``'s, for (T,2,3) bboxes.

    Used by ``on_top``: an object resting on a support should have most of its footprint
    over that support.
    """
    lo = np.maximum(a[:, 0, :2], b[:, 0, :2])
    hi = np.minimum(a[:, 1, :2], b[:, 1, :2])
    inter = np.prod(np.clip(hi - lo, 0.0, None), axis=-1)
    area_a = np.prod(np.clip(a[:, 1, :2] - a[:, 0, :2], 1e-9, None), axis=-1)
    return np.clip(inter / area_a, 0.0, 1.0)


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """(T,) cosine between two (T, 3) vector series; 0 where either is degenerate."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb
    out = np.zeros_like(na)
    ok = denom > eps
    out[ok] = np.sum(a[ok] * b[ok], axis=-1) / denom[ok]
    return out


def windowed_delta(series: np.ndarray, window: int) -> np.ndarray:
    """(T, 3) displacement over the preceding ``window`` steps, edge-padded at the start."""
    series = np.asarray(series, dtype=float)
    shifted = np.empty_like(series)
    shifted[:window] = series[0]
    shifted[window:] = series[:-window]
    return series - shifted
