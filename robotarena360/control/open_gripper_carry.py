"""Detect objects that keep riding the gripper after it has opened.

A correct release drops the object: contact ends and the object stops tracking
the end effector.  When the solver glues a light body to a single pad the
object stays in contact and keeps a near-constant offset from the end effector
for the rest of the episode even though the jaws are fully open.

The metric lives here rather than inside the evaluator so
``robotarena360/evaluator.py`` and the offline checker score existing and
new rollouts with exactly the same code.
"""

from __future__ import annotations

import numpy as np


# A closedness of 0 is a fully open jaw; 0.05 keeps the band tight enough that a
# barely-closed jaw is never counted as open.
DEFAULT_OPEN_CLOSEDNESS = 0.05
# How far the object may drift relative to the end effector while still counting
# as "carried".  Object-relative jitter during a real carry is well under 2 cm.
DEFAULT_CARRY_TOLERANCE_M = 0.02


def _longest_carry_run(
    open_contact: np.ndarray,
    relative_pos: np.ndarray,
    carry_tolerance_m: float,
) -> int:
    """Return the longest run of open-gripper contact that tracks the ee pose.

    Within each contiguous open-contact segment, a carry continues while the
    object-to-ee offset stays within ``carry_tolerance_m`` of the offset the
    carry started at.  Once it drifts further the carry is re-anchored at the
    current sample, so an object that is merely brushed on the way past never
    accumulates a long run.
    """
    if open_contact.size == 0:
        return 0

    padded = np.pad(open_contact.astype(np.int8), (1, 1), constant_values=0)
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)

    longest = 0
    for start, end in zip(starts, ends):
        segment = relative_pos[start:end]
        if segment.size == 0:
            continue
        finite = np.all(np.isfinite(segment), axis=1)
        anchor: np.ndarray | None = None
        run_length = 0
        for offset in range(segment.shape[0]):
            if not finite[offset]:
                anchor, run_length = None, 0
                continue
            sample = segment[offset]
            if anchor is None or np.abs(sample - anchor).max() > carry_tolerance_m:
                anchor, run_length = sample, 1
            else:
                run_length += 1
            longest = max(longest, run_length)
    return int(longest)


def summarize_open_gripper_carry(
    *,
    object_names: list[str],
    gripper_closedness: np.ndarray,
    contact_counts: np.ndarray,
    contact_forces: np.ndarray,
    object_pos: np.ndarray,
    ee_pos: np.ndarray,
    sample_dt_s: float,
    open_closedness: float = DEFAULT_OPEN_CLOSEDNESS,
    carry_tolerance_m: float = DEFAULT_CARRY_TOLERANCE_M,
) -> list[dict[str, object]]:
    """Return one open-gripper-carry record per object.

    ``contact_counts``/``contact_forces`` are ``(steps, objects)``;
    ``object_pos`` is ``(steps, objects, 3)`` and ``ee_pos`` is ``(steps, 3)``.
    """
    closedness = np.asarray(gripper_closedness, dtype=np.float64).reshape(-1)
    counts = np.asarray(contact_counts, dtype=np.int64)
    forces = np.asarray(contact_forces, dtype=np.float64)
    positions = np.asarray(object_pos, dtype=np.float64)
    ee = np.asarray(ee_pos, dtype=np.float64)

    open_mask = np.isfinite(closedness) & (closedness < float(open_closedness))

    records: list[dict[str, object]] = []
    for object_idx, object_name in enumerate(object_names):
        if counts.ndim != 2 or counts.shape[1] <= object_idx:
            object_counts = np.zeros(0, dtype=np.int64)
        else:
            object_counts = counts[:, object_idx]
        if forces.ndim != 2 or forces.shape[1] <= object_idx:
            object_forces = np.zeros(0, dtype=np.float64)
        else:
            object_forces = forces[:, object_idx]
        if positions.ndim != 3 or positions.shape[1] <= object_idx:
            relative = np.zeros((0, 3), dtype=np.float64)
        else:
            relative = positions[:, object_idx, :] - ee

        steps = min(open_mask.size, object_counts.size)
        object_open_contact = (
            open_mask[:steps] & (object_counts[:steps] > 0)
            if steps
            else np.zeros(0, dtype=bool)
        )
        open_contact_forces = (
            object_forces[:steps][object_open_contact]
            if steps and object_forces.size >= steps
            else np.zeros(0, dtype=np.float64)
        )
        longest_steps = _longest_carry_run(
            object_open_contact,
            relative[:steps] if relative.shape[0] >= steps else relative,
            float(carry_tolerance_m),
        )
        open_steps = int(np.count_nonzero(open_mask[:steps])) if steps else 0
        records.append(
            {
                "name": object_name,
                "open_gripper_steps": open_steps,
                "open_gripper_contact_steps": int(
                    np.count_nonzero(object_open_contact)
                ),
                "open_gripper_contact_fraction": (
                    float(np.count_nonzero(object_open_contact) / open_steps)
                    if open_steps
                    else 0.0
                ),
                "open_gripper_contact_force_mean_n": (
                    float(open_contact_forces.mean())
                    if open_contact_forces.size
                    else 0.0
                ),
                "longest_open_gripper_carry_steps": longest_steps,
                "longest_open_gripper_carry_s": longest_steps * float(sample_dt_s),
            }
        )
    return records
