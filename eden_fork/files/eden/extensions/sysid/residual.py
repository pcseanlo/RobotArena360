"""Signal-residual functions for system-identification objectives."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from eden.extensions.sysid.trajectory import Trajectory


def signal_residual(
    predicted: Mapping[str, np.ndarray],
    measured: Trajectory,
    signals: Sequence[str],
    weights: Mapping[str, float] | None = None,
    scales: Mapping[str, Sequence[float]] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Flatten per-signal residuals into a single 1-D vector.

    ``predicted[s]`` has shape ``(n_steps, dim)``. The measured value is read
    from ``measured.signal(s)`` with the same shape. Missing signals are
    skipped. When ``normalize=True``, each signal block is divided by its
    measured RMS so heterogeneous units contribute comparably. A fixed
    per-channel divisor in ``scales`` takes precedence over scalar RMS
    normalization and is useful when every joint should contribute on its
    own motion scale.
    """
    weights = weights or {}
    scales = scales or {}
    pieces: list[np.ndarray] = []
    for s in signals:
        meas = measured.signal(s)
        if meas is None:
            continue
        pred = predicted.get(s)
        if pred is None:
            continue
        n = min(pred.shape[0], meas.shape[0])
        diff = pred[:n] - meas[:n]
        w = float(weights.get(s, 1.0))
        if w != 1.0:
            diff = diff * w
        if normalize:
            if s in scales:
                scale = np.asarray(scales[s], dtype=np.float64).reshape(1, -1)
                if scale.shape[1] != diff.shape[1]:
                    raise ValueError(
                        f"Scale for {s!r} has {scale.shape[1]} channels, "
                        f"expected {diff.shape[1]}."
                    )
                if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
                    raise ValueError(f"Scale for {s!r} must be finite and positive.")
                diff = diff / scale
            else:
                rms = float(np.sqrt(np.mean(meas[:n] ** 2)))
                if rms > 1e-8:
                    diff = diff / rms
        pieces.append(diff.ravel())
    if not pieces:
        raise ValueError("No overlapping signals between predicted and measured.")
    return np.concatenate(pieces)


def multi_trajectory_residual(
    predicted_trajectories: Sequence[Mapping[str, np.ndarray]],
    measured_trajectories: Sequence[Trajectory],
    signals: Sequence[str],
    weights: Mapping[str, float] | None = None,
    scales: Mapping[str, Sequence[float]] | None = None,
    trajectory_weights: Sequence[float] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Concatenate residuals from multiple (predicted, measured) pairs.

    ``trajectory_weights`` are objective weights, not direct residual scales:
    each block is multiplied by ``sqrt(weight)`` so its squared-error
    contribution is multiplied by ``weight``.
    """
    if len(predicted_trajectories) != len(measured_trajectories):
        raise ValueError("predicted and measured trajectory lists have different lengths.")
    if trajectory_weights is None:
        trajectory_weights = [1.0] * len(measured_trajectories)
    if len(trajectory_weights) != len(measured_trajectories):
        raise ValueError("trajectory_weights and measured trajectory lists have different lengths.")
    blocks = []
    for p, m, trajectory_weight in zip(
        predicted_trajectories, measured_trajectories, trajectory_weights
    ):
        if trajectory_weight < 0:
            raise ValueError("trajectory weights must be non-negative.")
        block = signal_residual(
            p,
            m,
            signals=signals,
            weights=weights,
            scales=scales,
            normalize=normalize,
        )
        blocks.append(block * np.sqrt(float(trajectory_weight)))
    return np.concatenate(blocks)
