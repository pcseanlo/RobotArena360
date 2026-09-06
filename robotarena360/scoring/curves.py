"""Shaping functions for turning raw quantities into ``(T,)`` curves in ``[0,1]``.

Every primitive in :mod:`evalkit.primitives` is built out of these, so the softness of
the whole scoring system is controlled here.
"""

from __future__ import annotations

import numpy as np


def csig(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clipped smoothstep from ``lo`` to ``hi``.

    Returns 0 at ``lo`` and 1 at ``hi``, with a smooth (C1) ramp between. ``lo > hi`` is
    allowed and inverts the direction, which is how distances get turned into scores:
    ``csig(distance, far, near)`` is 1 when close.
    """
    x = np.asarray(x, dtype=float)
    if lo == hi:
        return (x >= hi).astype(float)
    u = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def prox(distance: np.ndarray, near: float, far: float) -> np.ndarray:
    """1 when ``distance <= near``, 0 when ``distance >= far``, smooth between."""
    if far <= near:
        raise ValueError(f"prox needs far > near, got near={near} far={far}")
    return csig(distance, far, near)


def band(x: np.ndarray, center: float, half_width: float, soft: float | None = None) -> np.ndarray:
    """1 inside ``center +/- half_width``, decaying to 0 over an additional ``soft``."""
    soft = half_width if soft is None else soft
    return prox(np.abs(np.asarray(x, dtype=float) - center), half_width, half_width + max(soft, 1e-9))


def ratio_sat(x: np.ndarray, target: float) -> np.ndarray:
    """``x / target`` clipped to ``[0,1]`` — saturating progress toward a threshold."""
    if target <= 0:
        raise ValueError(f"ratio_sat needs target > 0, got {target}")
    return np.clip(np.asarray(x, dtype=float) / target, 0.0, 1.0)


def closure(
    residual: np.ndarray, initial: float | None = None, t0: int = 5, floor: float = 1e-3
) -> np.ndarray:
    """``1 - remaining/initial`` — normalized residual closure, the continuous channel.

    ``residual`` is a *metric* distance to a sub-goal in metres: positive while work
    remains, zero once the sub-goal is met. Dividing by its value at ``t0`` normalizes per
    episode, so the curve reads 0 at the start and 1 at the goal regardless of how the
    scene is laid out.

    This is the shaping function that a thresholded predicate cannot be. A predicate that
    is satisfied contributes exactly its stage weight, which is what quantizes the score
    onto the weight lattice; a closure keeps moving for as long as there is distance left
    to close.
    """
    residual = np.maximum(np.asarray(residual, dtype=float), 0.0)
    r0 = residual[min(t0, residual.size - 1)] if initial is None else initial
    return np.clip(1.0 - residual / max(float(r0), floor), 0.0, 1.0)


def running_min(x: np.ndarray) -> np.ndarray:
    """Latching minimum — best residual achieved so far, for monotone reach progress."""
    return np.minimum.accumulate(np.asarray(x, dtype=float))


def running_max(x: np.ndarray) -> np.ndarray:
    """Latching maximum over time — the basis of stage gating (SPEC 2.2)."""
    return np.maximum.accumulate(np.asarray(x, dtype=float))


def trailing_min(x: np.ndarray, n: int) -> np.ndarray:
    """(T,) minimum of ``x`` over the ``n`` steps ending at ``t``, edge-padded.

    The continuous relaxation of :func:`hold`: for any ``tau > 0``, ``hold(x >= tau, n)``
    holds at ``t`` exactly when ``trailing_min(x, n)[t] >= tau``. Taking
    ``max_t trailing_min(score, n)`` as the trajectory score therefore applies the *same*
    temporal operator that decides success, so a momentary pass through the goal no longer
    banks full credit (SPEC 2.3).

    The first ``n-1`` steps are padded with 0 rather than with ``x[0]``, matching ``hold``:
    a window that extends before the episode has not been sustained for ``n`` steps yet.
    """
    x = np.asarray(x, dtype=float)
    if n <= 1:
        return x.copy()
    padded = np.concatenate([np.zeros(n - 1), x])
    return np.lib.stride_tricks.sliding_window_view(padded, n).min(axis=-1)[: x.size]


def hold(mask: np.ndarray, n: int) -> np.ndarray:
    """(T,) bool: has ``mask`` been true for ``n`` consecutive steps ending at ``t``?

    Used for success (SPEC 2.4) so that passing through a goal region does not count.
    """
    mask = np.asarray(mask, dtype=bool)
    if n <= 1:
        return mask.copy()
    idx = np.arange(mask.size)
    # Index of the most recent False at or before t (-1 when none has occurred yet),
    # so the run length of Trues ending at t is simply t - last_false.
    last_false = np.maximum.accumulate(np.where(~mask, idx, -1))
    run = np.where(mask, idx - last_false, 0)
    return run >= n


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average, edge-padded. Tames simulator jitter in velocities."""
    x = np.asarray(x, dtype=float)
    if window <= 1:
        return x
    pad = window // 2
    kernel = np.ones(window) / window
    padded = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: x.size]


def speed(series: np.ndarray, dt: float, window: int = 5) -> np.ndarray:
    """(T,) smoothed speed of a ``(T, 3)`` position series."""
    series = np.asarray(series, dtype=float)
    vel = np.gradient(series, dt, axis=0)
    return smooth(np.linalg.norm(vel, axis=-1), window)


def first_crossing(curve: np.ndarray, threshold: float) -> int | None:
    """First index where ``curve >= threshold``, or None. Drives review frame picking."""
    hits = np.nonzero(np.asarray(curve) >= threshold)[0]
    return int(hits[0]) if hits.size else None
