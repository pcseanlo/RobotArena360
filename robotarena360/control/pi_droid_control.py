"""Shared Pi-DROID control constants.

Extracted from ``robotarena360/evaluator.py`` so tools that only need the
control contract (arm DOF order, gain profiles, action-scale parsing) can import
it without pulling in the splat renderer, which requires CUDA at import time.

``robotarena360.evaluator`` re-exports everything here, so existing
references to these names keep working unchanged.
"""

from __future__ import annotations

from argparse import ArgumentTypeError
from dataclasses import dataclass

FRANKA_ARM_DOFS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]

N_DROID_ARM_JOINTS = 7

# Per-joint velocity-tracking gain of the *real* DROID controller, measured from
# raw DROID RLDS (droid_100, 6 episodes / 1051 steps) by least-squares fitting
#     d(observation joint_position)/dt  =  k * action_dict/joint_velocity
# at the dataset's native 15 Hz.  k < 1 because DROID's impedance controller lags
# the commanded velocity; joints 4 and 7 lag most.
#
# This is the reference a simulator's velocity tracking should be compared
# against when running the joint-velocity pi05_droid checkpoint.
DROID_MEASURED_TRACKING_GAIN: tuple[float, ...] = (
    0.873, 0.792, 0.919, 0.661, 0.854, 0.937, 0.675,
)


# First-order lag of the *real* DROID velocity controller, per joint.
#
# Fit on raw DROID RLDS (droid_100, 25 episodes / 6615 samples) at the dataset's
# native 15 Hz with the model
#     v_achieved[t] = a * v_achieved[t-1] + b * v_commanded[t]
# where v_achieved is d(observation joint_position)/dt. Stored as time constant
# and DC gain (tau = -dt/ln(a), dc = b/(1-a)) rather than raw (a, b) so the
# filter can be re-derived at whatever action period the policy clock runs at.
#
# The key number is tau ~ 210-321 ms. Genesis's velocity actuator responds in
# ~11-48 ms, i.e. roughly 10x faster than the robot pi05 was trained on, while
# the DC gains agree (~0.94 real vs ~0.99 sim). So the sim/real gap in velocity
# control is *bandwidth*, not gain -- this preset is the correction for it.
#
# This lag model fits the real data far better than a static gain
# (R^2 0.956-0.991 vs 0.751-0.879), which is why a scalar action_scale is the
# wrong fix.
#
# Caveat: achieved velocity is differenced from logged positions (DROID logs no
# measured velocity), so noise in the v_achieved[t-1] regressor biases `a` toward
# zero -- the true lag may be somewhat longer than these values.
DROID_MEASURED_VELOCITY_LAG: dict[str, tuple[float, ...]] = {
    "tau_s": (0.2798, 0.3090, 0.2450, 0.3207, 0.2101, 0.2698, 0.2632),
    "dc_gain": (0.967, 0.840, 1.003, 0.739, 1.028, 1.089, 0.933),
}


@dataclass(frozen=True)
class FrankaArmGainProfile:
    name: str
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    source: str
    action_delay_steps: int = 0

    def scaled(
        self, *, kp_scale: float = 1.0, kd_scale: float = 1.0
    ) -> tuple[dict[str, float], dict[str, float]]:
        return (
            {
                name: float(value) * float(kp_scale)
                for name, value in zip(FRANKA_ARM_DOFS, self.kp)
            },
            {
                name: float(value) * float(kd_scale)
                for name, value in zip(FRANKA_ARM_DOFS, self.kd)
            },
        )


# NOTE: ``kd`` doubles as the *velocity* gain. Genesis's ``control_dofs_velocity``
# (what ImplicitVelocityController calls) applies force = kv * (v_target - v),
# and Eden's ``set_dofs_kd`` maps to Genesis ``set_dofs_kv``. These profiles were
# fit for position control, so their velocity-tracking behavior varies widely and
# should be measured before running the joint-velocity checkpoint — see
# ``measure_velocity_tracking_gain.py``.
FRANKA_ARM_GAIN_PROFILES: dict[str, FrankaArmGainProfile] = {
    "stock": FrankaArmGainProfile(
        name="stock",
        kp=(4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0),
        kd=(450.0, 450.0, 350.0, 350.0, 200.0, 200.0, 200.0),
        source="Eden FrankaEmikaPandaNoHand defaults (same values as FrankaResearch3)",
        action_delay_steps=0,
    ),
    "shared-sysid-v3-balanced": FrankaArmGainProfile(
        name="shared-sysid-v3-balanced",
        kp=(
            4043.8899935039644,
            1545.848858031506,
            1535.5508152473947,
            1403.9179833362236,
            4139.761429859342,
            4307.702480942475,
            7475.622850996125,
        ),
        kd=(
            542.1199706554125,
            536.1273916890565,
            188.93397377319513,
            196.00079667074579,
            426.84661736676196,
            502.421301002379,
            796.0594440614035,
        ),
        source=(
            "Eden/results/droid_sysid_shared_v3_balanced/"
            "shared_sysid_v3_balanced.json"
        ),
        # Receiver latency is configured from physical time in the rollout.
        # Do not reuse the original 15.625 Hz artifact's one-step delay.
        action_delay_steps=0,
    ),
    "pi-sysid": FrankaArmGainProfile(
        name="pi-sysid",
        kp=(624.04, 2403.96, 1064.94, 2146.25, 366.29, 1568.66, 1015.37),
        kd=(240.57, 799.99, 356.44, 799.47, 117.23, 446.11, 363.74),
        source="Eden/results/droid_sysid_kpkd_2",
    ),
    "non-pi-sysid": FrankaArmGainProfile(
        name="non-pi-sysid",
        kp=(2717.31, 1860.41, 3609.0, 2515.26, 190.0, 2198.89, 433.61),
        kd=(789.41, 769.40, 799.80, 735.73, 54.42, 572.02, 139.07),
        source="Eden/results/droid_sysid_kpkd40",
    ),
}


def parse_pi_droid_action_scale(value: str) -> float | tuple[float, ...]:
    """Parse one float or seven comma/colon-separated floats.

    The colon form is useful through Slurm's comma-delimited ``--export``.
    """
    parts = [p.strip() for p in str(value).replace(":", ",").split(",") if p.strip()]
    try:
        scales = [float(p) for p in parts]
    except ValueError as exc:
        raise ArgumentTypeError(
            f"--pi-droid-action-scale expects float(s), got {value!r}"
        ) from exc
    if len(scales) == 1:
        return scales[0]
    if len(scales) != N_DROID_ARM_JOINTS:
        raise ArgumentTypeError(
            "--pi-droid-action-scale expects either 1 value or "
            f"{N_DROID_ARM_JOINTS} comma-separated values, got {len(scales)}"
        )
    return tuple(scales)


def format_pi_droid_action_scale(scale: float | tuple[float, ...]) -> str:
    """Render a scalar or per-joint action scale for logging."""
    if isinstance(scale, (int, float)):
        return f"{float(scale):.3f}"
    return "[" + ",".join(f"{float(s):.3f}" for s in scale) + "]"
