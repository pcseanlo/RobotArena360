"""Settle every object at its commanded pose at each episode reset.

Port of the lab evaluator's ``object_settle_probe`` (reset path only; the preview dump and video
are not ported). The GPT6 layout-refiner poses in the release's ``masks/transformations.json`` were
chosen and validated with this settle run at every reset (``upright``, 20 hold steps, 150 steps;
``scene_gaussian_alignment/submit_generic_home_1200_gpt6_yaw45.sh``). Without it, objects fall
from their load height during the warmup and can tip over (droid2's stuffed tiger lands on its
side), so the rollout no longer starts from the refined layout.

Modes (``--object-settle-mode``):

``free``
    Plain physics for ``--object-settle-steps`` control steps.
``gentle``
    Zero every object's velocity after each hold step (quasi-static drop, no bounce), then free.
``upright``
    ``gentle`` plus re-applying the commanded XY and orientation after each hold step, so only the
    height settles; then release. An object that still tips after release cannot rest on its
    collision hull at that pose; it is not badly placed.

The release has no per-object resting height: ``transformations.json`` carries z on the
evaluator's support plane, and the init-collision guard can lift an object several centimetres
above that. With zeroed velocity an object descends only ~2 mm per 20 ms control step, so the
lab's 20 hold steps (about 4 cm) do not cover every drop. With ``hold_until_rest`` (the default)
the hold also continues while any object is still descending, capped at ``steps`` hold steps, and
the free phase always gets ``steps - hold_steps`` steps after it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SETTLE_MODES = ("free", "gentle", "upright")
DEFAULT_SETTLE_STEPS = 50
DEFAULT_HOLD_STEPS = 20
# An object with zero velocity falls 0.5 * g * (20 ms)^2 = 1.96 mm in one control step; one that
# rests on a support moves well under this.
DEFAULT_REST_DESCENT_M = 2.5e-4
RESIDUAL_WINDOW_STEPS = 10
SETTLED_RESIDUAL_M = 0.001
UNSTABLE_XY_DRIFT_M = 0.01
UNSTABLE_TILT_DEG = 5.0


def add_evaluator_arguments(parser) -> None:
    group = parser.add_argument_group("object settle")
    group.add_argument(
        "--object-settle-on-reset",
        dest="object_settle_on_reset",
        action="store_true",
        default=False,
        help="After every episode reset, settle the objects (--object-settle-mode, --object-settle-hold-steps, "
        "--object-settle-steps) before the warmup, so each rollout starts from the settled layout.",
    )
    group.add_argument(
        "--no-object-settle-on-reset",
        dest="object_settle_on_reset",
        action="store_false",
        help="Skip the reset settle; objects fall from their load pose during the warmup.",
    )
    group.add_argument(
        "--object-settle-mode",
        choices=list(SETTLE_MODES),
        default="free",
        help="free: plain physics. gentle: zero object velocities during the hold. upright: gentle and "
        "re-apply the commanded XY and orientation during the hold, then release.",
    )
    group.add_argument(
        "--object-settle-hold-steps",
        type=int,
        default=DEFAULT_HOLD_STEPS,
        help=f"Minimum control steps of the gentle/upright hold (default {DEFAULT_HOLD_STEPS}).",
    )
    group.add_argument(
        "--object-settle-steps",
        type=int,
        default=DEFAULT_SETTLE_STEPS,
        help=f"Control steps of the settle at the minimum hold (default {DEFAULT_SETTLE_STEPS}); "
        "the free phase after the hold is this minus --object-settle-hold-steps.",
    )
    group.add_argument(
        "--object-settle-hold-until-rest",
        dest="object_settle_hold_until_rest",
        action="store_true",
        default=True,
        help="Keep holding past --object-settle-hold-steps while an object is still descending "
        "(at most --object-settle-steps hold steps). Default on.",
    )
    group.add_argument(
        "--no-object-settle-hold-until-rest",
        dest="object_settle_hold_until_rest",
        action="store_false",
        help="Hold exactly --object-settle-hold-steps steps, as the lab evaluator does.",
    )


def validate_arguments(parser, args) -> None:
    if getattr(args, "object_settle_steps", 0) < 0:
        parser.error("--object-settle-steps must be >= 0")
    if getattr(args, "object_settle_hold_steps", 0) < 0:
        parser.error("--object-settle-hold-steps must be >= 0")


# ---------------------------------------------------------------------------
# Quaternion helpers (wxyz, numpy only)
# ---------------------------------------------------------------------------
def _quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = _quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _relative_rotation_matrix(q_from, q_to) -> np.ndarray:
    """World-frame rotation taking orientation ``q_from`` to ``q_to`` (R_to · R_fromᵀ)."""
    return quat_to_matrix(q_to) @ quat_to_matrix(q_from).T


def tilt_deg(q_from, q_to) -> float:
    """How far (deg) the object rotated about a horizontal axis between the two orientations."""
    rot = _relative_rotation_matrix(q_from, q_to)
    return math.degrees(math.acos(float(np.clip(rot[2, 2], -1.0, 1.0))))


def yaw_drift_deg(q_from, q_to) -> float:
    """Signed rotation (deg) about world +z between the two orientations."""
    rot = _relative_rotation_matrix(q_from, q_to)
    return math.degrees(math.atan2(rot[1, 0], rot[0, 0]))


# ---------------------------------------------------------------------------
# Entity access
# ---------------------------------------------------------------------------
def _to_numpy(value, n: int) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1, n)[0]


def read_entity_pose(entity) -> tuple[np.ndarray, np.ndarray]:
    """Root pose of the authored frame (``relative=True``), the frame ``default_root_pos/quat`` set."""
    return _to_numpy(entity.get_pos(relative=True), 3), _to_numpy(entity.get_quat(relative=True), 4)


def _zero_velocity(entity) -> None:
    entity.zero_all_dofs_velocity()


def _hold_pose(entity, pos_xy: np.ndarray, quat: np.ndarray, z: float) -> None:
    """Re-apply the commanded XY and orientation at the height physics reached, at rest."""
    entity.set_pos((float(pos_xy[0]), float(pos_xy[1]), float(z)), relative=True)
    entity.set_quat(tuple(float(v) for v in quat), relative=True)
    _zero_velocity(entity)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
@dataclass
class ObjectSettle:
    safe_key: str
    object_name: str
    commanded_pos: np.ndarray
    commanded_quat_wxyz: np.ndarray
    settled_pos: np.ndarray
    settled_quat_wxyz: np.ndarray
    released_quat_wxyz: np.ndarray | None = None
    residual_motion: float | None = None

    @property
    def xy_drift(self) -> float:
        return float(np.linalg.norm((self.settled_pos - self.commanded_pos)[:2]))

    @property
    def z_drop(self) -> float:
        return float(self.settled_pos[2] - self.commanded_pos[2])

    @property
    def tilt(self) -> float:
        return tilt_deg(self.commanded_quat_wxyz, self.settled_quat_wxyz)

    @property
    def yaw_drift(self) -> float:
        return yaw_drift_deg(self.commanded_quat_wxyz, self.settled_quat_wxyz)

    @property
    def tilt_after_release(self) -> float | None:
        """Tilt accumulated after the hold ended: the object's own doing, not the drop's."""
        if self.released_quat_wxyz is None:
            return None
        return tilt_deg(self.released_quat_wxyz, self.settled_quat_wxyz)

    @property
    def settled(self) -> bool:
        return self.residual_motion is not None and self.residual_motion <= SETTLED_RESIDUAL_M

    @property
    def unstable(self) -> bool:
        return self.xy_drift > UNSTABLE_XY_DRIFT_M or self.tilt > UNSTABLE_TILT_DEG or not self.settled

    def to_json_dict(self) -> dict:
        return {
            "safe_key": self.safe_key,
            "object_name": self.object_name,
            "commanded_pos": [float(v) for v in self.commanded_pos],
            "commanded_quat_wxyz": [float(v) for v in self.commanded_quat_wxyz],
            "settled_pos": [float(v) for v in self.settled_pos],
            "settled_quat_wxyz": [float(v) for v in self.settled_quat_wxyz],
            "xy_drift_m": self.xy_drift,
            "z_drop_m": self.z_drop,
            "tilt_deg": self.tilt,
            "yaw_drift_deg": self.yaw_drift,
            "tilt_after_release_deg": self.tilt_after_release,
            "residual_motion_m": self.residual_motion,
            "unstable": bool(self.unstable),
        }


@dataclass
class SettleReport:
    mode: str
    hold_steps: int
    free_steps: int
    objects: list[ObjectSettle] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def log_lines(self) -> list[str]:
        lines = [f"mode={self.mode} hold={self.hold_steps} free={self.free_steps} steps"]
        for o in self.objects:
            after = "" if o.tilt_after_release is None else f"  after-release tilt {o.tilt_after_release:5.1f} deg"
            residual = "n/a" if o.residual_motion is None else f"{1000 * o.residual_motion:.2f} mm"
            lines.append(
                f"{o.safe_key:24s} {o.object_name[:20]:20s} xy {100 * o.xy_drift:5.2f} cm  z {100 * o.z_drop:+6.2f} cm  "
                f"tilt {o.tilt:5.1f} deg  yaw {o.yaw_drift:+6.1f} deg  residual {residual}{after}"
                f"{'  UNSTABLE' if o.unstable else ''}"
            )
        if self.missing:
            lines.append(f"WARNING: entities not found in the scene: {self.missing}")
        return lines


# ---------------------------------------------------------------------------
# Settle
# ---------------------------------------------------------------------------
def settle_objects(
    env,
    safe_keys: list[str],
    *,
    steps: int = DEFAULT_SETTLE_STEPS,
    mode: str = "free",
    hold_steps: int = DEFAULT_HOLD_STEPS,
    hold_until_rest: bool = True,
    object_names: dict[str, str] | None = None,
    rest_descent_m: float = DEFAULT_REST_DESCENT_M,
) -> SettleReport:
    """Step the env with the reset action until the objects rest at their commanded poses.

    The commanded pose is each entity's pose before the first step (its load pose after
    ``env.reset()``, or the randomized pose). See the module docstring for the modes.
    """
    if mode not in SETTLE_MODES:
        raise ValueError(f"unknown settle mode {mode!r}; expected one of {SETTLE_MODES}")
    steps = max(0, int(steps))
    min_hold = max(0, int(hold_steps)) if mode != "free" else 0
    min_hold = min(min_hold, steps)
    free_steps = steps - min_hold
    max_hold = steps if hold_until_rest else min_hold

    entities: dict = {}
    missing: list[str] = []
    for key in safe_keys:
        entity = env.entities.get(key) if hasattr(env.entities, "get") else None
        if entity is None:
            missing.append(key)
        else:
            entities[key] = entity
    commanded = {key: read_entity_pose(entity) for key, entity in entities.items()}

    held = 0
    released: dict[str, np.ndarray] = {}
    if min_hold > 0:
        last_z = {key: float(pose[0][2]) for key, pose in commanded.items()}
        while True:
            env.step(None)
            held += 1
            descending = False
            for key, entity in entities.items():
                pos, _ = read_entity_pose(entity)
                if last_z[key] - float(pos[2]) > rest_descent_m:
                    descending = True
                last_z[key] = float(pos[2])
                if mode == "upright":
                    _hold_pose(entity, commanded[key][0][:2], commanded[key][1], pos[2])
                else:
                    _zero_velocity(entity)
            if held >= max_hold or (held >= min_hold and not descending):
                break
        released = {key: read_entity_pose(entity)[1] for key, entity in entities.items()}

    window_start: dict[str, np.ndarray] = {}
    for step in range(1, free_steps + 1):
        env.step(None)
        if step == max(1, free_steps - RESIDUAL_WINDOW_STEPS):
            window_start = {key: read_entity_pose(entity)[0] for key, entity in entities.items()}

    objects = []
    for key, entity in entities.items():
        pos, quat = read_entity_pose(entity)
        residual = None
        if key in window_start:
            residual = float(np.linalg.norm(pos - window_start[key]))
        objects.append(
            ObjectSettle(
                safe_key=key,
                object_name=(object_names or {}).get(key, ""),
                commanded_pos=commanded[key][0],
                commanded_quat_wxyz=commanded[key][1],
                settled_pos=pos,
                settled_quat_wxyz=quat,
                released_quat_wxyz=released.get(key),
                residual_motion=residual,
            )
        )
    return SettleReport(mode=mode, hold_steps=held, free_steps=free_steps, objects=objects, missing=missing)
