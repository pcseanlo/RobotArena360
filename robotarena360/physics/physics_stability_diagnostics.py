"""Pure NumPy summaries for policy-free physics stability recordings."""

from __future__ import annotations

import math

import numpy as np


def quaternion_step_degrees(quaternions: np.ndarray) -> np.ndarray:
    quaternions = np.asarray(quaternions, dtype=np.float32)
    if len(quaternions) < 2:
        return np.empty((0, quaternions.shape[1]), dtype=np.float32)
    dots = np.abs(np.sum(quaternions[1:] * quaternions[:-1], axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(dots, 0.0, 1.0))).astype(np.float32)


def summarize_physics_stability(
    *,
    object_names: list[str],
    object_mass: np.ndarray,
    object_pos: np.ndarray,
    object_quat_wxyz: np.ndarray,
    background_contact_force: np.ndarray,
    surface_contact_force: np.ndarray,
    surface_names: list[str],
    sim_dt: float,
    control_decimation: int,
    contact_threshold: float,
    warmup_seconds: float = 0.5,
) -> dict:
    pos = np.asarray(object_pos, dtype=np.float32)
    quat = np.asarray(object_quat_wxyz, dtype=np.float32)
    bg_force = np.asarray(background_contact_force, dtype=np.float32)
    surface_force = np.asarray(surface_contact_force, dtype=np.float32)
    start = min(len(pos), max(0, int(math.ceil(float(warmup_seconds) / float(sim_dt)))))
    position_step_mm = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * 1000.0
    angle_step_deg = quaternion_step_degrees(quat)
    metric_start = max(0, start - 1)
    position_eval = position_step_mm[metric_start:]
    angle_eval = angle_step_deg[metric_start:]
    stride = max(1, int(control_decimation))
    if len(pos) > stride:
        control_translation_mm = np.linalg.norm(pos[stride:] - pos[:-stride], axis=-1) * 1000.0
        control_dots = np.abs(np.sum(quat[stride:] * quat[:-stride], axis=-1))
        control_rotation_deg = np.degrees(
            2.0 * np.arccos(np.clip(control_dots, 0.0, 1.0))
        ).astype(np.float32)
        control_start = max(0, start - stride)
        control_translation_eval = control_translation_mm[control_start:]
        control_rotation_eval = control_rotation_deg[control_start:]
    else:
        control_translation_eval = np.empty((0, len(object_names)), dtype=np.float32)
        control_rotation_eval = np.empty((0, len(object_names)), dtype=np.float32)
    dual = (bg_force[start:] > contact_threshold) & (surface_force[start:] > contact_threshold)
    objects = []
    for index, name in enumerate(object_names):
        total_force = bg_force[:, index] + surface_force[:, index]
        window = max(1, len(total_force) // 5)
        previous_force_mean = (
            float(np.mean(total_force[-2 * window : -window]))
            if len(total_force) >= 2 * window
            else 0.0
        )
        final_force_mean = float(np.mean(total_force[-window:])) if len(total_force) else 0.0
        force_growth = final_force_mean - previous_force_mean
        displacement_from_start = np.linalg.norm(pos[:, index] - pos[0, index], axis=-1)
        explosive = bool(
            not np.isfinite(pos[:, index]).all()
            or (len(displacement_from_start) and float(np.max(displacement_from_start)) > 0.5)
        )
        objects.append(
            {
                "name": name,
                "mass_kg": float(object_mass[index]),
                "translation_step_p95_mm": (
                    float(np.percentile(position_eval[:, index], 95)) if len(position_eval) else 0.0
                ),
                "rotation_step_p95_deg": (
                    float(np.percentile(angle_eval[:, index], 95)) if len(angle_eval) else 0.0
                ),
                "translation_control_p95_mm": (
                    float(np.percentile(control_translation_eval[:, index], 95))
                    if len(control_translation_eval)
                    else 0.0
                ),
                "rotation_control_p95_deg": (
                    float(np.percentile(control_rotation_eval[:, index], 95))
                    if len(control_rotation_eval)
                    else 0.0
                ),
                "max_background_contact_force_n": (
                    float(np.max(bg_force[start:, index])) if start < len(bg_force) else 0.0
                ),
                "max_surface_contact_force_n": (
                    float(np.max(surface_force[start:, index])) if start < len(surface_force) else 0.0
                ),
                "dual_support_fraction": float(np.mean(dual[:, index])) if len(dual) else 0.0,
                "z_range_m": float(np.ptp(pos[:, index, 2])) if len(pos) else 0.0,
                "max_displacement_from_start_m": (
                    float(np.max(displacement_from_start)) if len(displacement_from_start) else 0.0
                ),
                "contact_force_growth_n": force_growth,
                "continuing_contact_force_growth": bool(
                    force_growth > max(0.05, 0.25 * max(previous_force_mean, 0.0))
                ),
                "explosive": explosive,
            }
        )
    return {
        "sim_dt": float(sim_dt),
        "control_decimation": stride,
        "control_dt": float(sim_dt) * stride,
        "warmup_seconds": float(warmup_seconds),
        "contact_threshold_n": float(contact_threshold),
        "finite": bool(np.isfinite(pos).all() and np.isfinite(quat).all()),
        "surface_names": list(surface_names),
        "objects": objects,
        "background_mask_recommended": bool(dual.any()),
    }
