"""Action adapters for remote-inference policies.

An adapter converts a raw action array returned by a policy server into the
``{controller_name: torch.Tensor}`` dict that Eden's action manager expects.
It is the mirror image of the server-specific obs packer: the packer serializes
Eden's world state for the server; the adapter deserializes the server's action
chunk back into Eden's controller contract.

The adapters here are transport-agnostic on purpose — they are composed into
per-setup strategies in :mod:`eden.extensions.policies.pi.setups` but nothing
about them is WebSocket-specific, so they can be reused by any client policy
that receives a numpy action vector.

Four adapter shapes cover every pi0 checkpoint flavour we currently support:

* :class:`EEDeltaAdapter` — 7-D ``[ee_delta(6), gripper(1)]`` for WidowX/Bridge,
  Google-Robot (sticky gripper), and Libero (axis-angle rotation convention).
* :class:`JointVelocityAdapter` — ``(n_arm + 1)``-D joint velocity + binarized
  gripper for DROID. Emits true velocity commands by default, with an optional
  position-integration fallback for arms without a usable velocity controller.
* :class:`JointPositionAdapter` — ``(n_arm + 1)``-D absolute joint position
  targets + binarized gripper for DROID joint-position checkpoints.
* :class:`BimanualJointPositionAdapter` — 14-D joint positions split into two
  arm controllers for Aloha.
"""

from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from eden.envs.base import EnvBase


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_tensor(arr, env: "EnvBase") -> torch.Tensor:
    return torch.as_tensor(arr, dtype=torch.float32, device=env.device)


def _broadcast(t: torch.Tensor, num_envs: int) -> torch.Tensor:
    return t.unsqueeze(0).expand(num_envs, -1)


def _axis_angle_to_euler_xyz(aa: np.ndarray) -> np.ndarray:
    """Convert a 3-D axis-angle (rotation vector) to Euler-xyz.

    Near-zero rotations return ``[0, 0, 0]`` to avoid numerical noise from
    the underlying scipy conversion.
    """
    aa = np.asarray(aa, dtype=np.float64)
    if float(np.linalg.norm(aa)) < 1e-8:
        return np.zeros(3, dtype=np.float64)
    return Rotation.from_rotvec(aa).as_euler("xyz")


# ---------------------------------------------------------------------------
# EE-delta adapter (widowx_bridge, google_robot, libero)
# ---------------------------------------------------------------------------


class EEDeltaAdapter:
    """Adapter for 7-D end-effector delta actions.

    Input shape: ``(7,)`` — ``[dx, dy, dz, drx, dry, drz, gripper]``.

    Output dict:
      * ``ee_controller``  — ``(num_envs, 6)``  Euler-RPY deltas.
      * ``gripper_controller`` — ``(num_envs, 1)``  gripper command.

    Parameters
    ----------
    rotation : {"euler", "axis_angle"}
        Rotation convention of the input delta slice ``raw[3:6]``. If
        ``"axis_angle"`` the slice is converted to Euler-xyz so it can be
        consumed by :class:`DifferentialIKController` directly. Pi0 LIBERO
        checkpoints output axis-angle; widowx / google-robot output Euler.
    gripper_mode : {"binarize", "sticky", "passthrough"}
        ``binarize`` — threshold and emit ±1 (widowx, libero).
        ``sticky``   — fractal/google-robot sticky latch.
        ``passthrough`` — forward the raw value unchanged.
    gripper_threshold : float
        Binarize threshold. Values strictly above the threshold are treated
        as "open" on the server side.
    gripper_sign_flip : bool
        If True, negate the final gripper value so the output follows Eden's
        ``BinaryJointController`` convention (``action > 0 → close``). Server
        convention for pi0 widowx is ``>0.5 → open`` so this should be True
        for all currently supported setups.
    sticky_repeats : int
        Number of consecutive steps to hold the latched gripper command when
        ``gripper_mode="sticky"``.
    """

    def __init__(
        self,
        *,
        rotation: str = "euler",
        gripper_mode: str = "binarize",
        gripper_threshold: float = 0.5,
        gripper_sign_flip: bool = True,
        sticky_repeats: int = 10,
    ):
        if rotation not in ("euler", "axis_angle"):
            raise ValueError(f"rotation must be 'euler' or 'axis_angle', got {rotation!r}")
        if gripper_mode not in ("binarize", "sticky", "passthrough"):
            raise ValueError(
                f"gripper_mode must be 'binarize', 'sticky', or 'passthrough', got {gripper_mode!r}"
            )
        self.rotation = rotation
        self.gripper_mode = gripper_mode
        self.gripper_threshold = gripper_threshold
        self.gripper_sign_flip = gripper_sign_flip
        self.sticky_repeats = sticky_repeats
        self.reset()

    def reset(self) -> None:
        self._prev_gripper: float = 1.0
        self._sticky_on: bool = False
        self._sticky_repeat: int = 0
        self._sticky_action: float = 0.0

    def __call__(self, raw_action: np.ndarray, *, env: "EnvBase") -> dict[str, torch.Tensor]:
        raw_action = np.asarray(raw_action, dtype=np.float32)

        if self.rotation == "axis_angle":
            rpy = _axis_angle_to_euler_xyz(raw_action[3:6])
            ee_np = np.concatenate([raw_action[:3], rpy]).astype(np.float32)
        else:
            ee_np = raw_action[:6]

        g_val = self._compute_gripper(float(raw_action[6]))

        ee = _to_tensor(ee_np, env)
        gripper = _to_tensor([g_val], env)
        n = env.num_envs
        return {
            "ee_controller": _broadcast(ee, n),
            "gripper_controller": _broadcast(gripper, n),
        }

    def _compute_gripper(self, g_raw: float) -> float:
        if self.gripper_mode == "binarize":
            binarized = 2.0 * float(g_raw > self.gripper_threshold) - 1.0
            return -binarized if self.gripper_sign_flip else binarized
        if self.gripper_mode == "sticky":
            relative = self._prev_gripper - g_raw
            if abs(relative) > 0.5 and not self._sticky_on:
                self._sticky_on = True
                self._sticky_action = relative
                self._prev_gripper = g_raw
            if self._sticky_on:
                self._sticky_repeat += 1
                relative = self._sticky_action
            if self._sticky_repeat >= self.sticky_repeats:
                self._sticky_on = False
                self._sticky_repeat = 0
                self._sticky_action = 0.0
            return -relative if self.gripper_sign_flip else relative
        return -g_raw if self.gripper_sign_flip else g_raw


# ---------------------------------------------------------------------------
# Joint-velocity adapter (droid)
# ---------------------------------------------------------------------------


class JointVelocityAdapter:
    """Adapter for joint-velocity + binarized gripper actions (DROID).

    Pi0 DROID returns ``(T, 8)`` chunks where the first 7 dims are **raw joint
    velocities in rad/s** (server already applies output unnormalization; values
    are not normalized to a unit range) and the last dim is a gripper command
    binarized at 0.5 on the robot side. OpenPI's reference client clips each
    arm dim to ``[-1, 1]`` as a hard safety cap — training-data velocities
    almost always fall inside this range, but the cap is a guard, not a
    denormalization (see ``~/user_data/openpi/examples/droid/main.py`` lines
    140–149).

    In ``mode="velocity"`` (default), the arm output is the scaled rad/s
    velocity command consumed by :class:`ImplicitVelocityController`.

    In ``mode="position_integrate"`` or ``mode="velocity_integrate"``, this
    adapter integrates velocities to joint-position targets on the client side::

        target_pos = current_pos + dt * action_scale * clip(v, -1, 1)

    and the integrated target is consumed by a standard
    :class:`ImplicitPDController`.

    Limitation: client-side integration assumes the downstream position
    controller can track the reference cleanly. For stiff Franka-like
    gains it usually can, but for long horizons small integration errors
    will accumulate. A proper joint-velocity controller in Eden core
    would remove the need for this workaround.

    Parameters
    ----------
    n_arm : int
        Number of arm joints (length of the velocity slice in ``raw_action``).
    entity_name : str
        Eden entity name used to read current joint positions for integration.
    arm_dofs_name : list[str]
        Ordered DOF names under ``entity_name``. Must match the
        ``dofs_name`` list on the downstream arm controller.
    dt : float | None
        Integration timestep (seconds). If ``None``, uses ``env.dt``.
        Only used by integration modes.
    mode : {"velocity", "position_integrate", "velocity_integrate"}
        ``velocity`` emits rad/s commands directly. The two integration modes
        keep the legacy position-target fallback behavior.
    action_scale : float | list[float]
        Unit-conversion scale applied to the policy's arm output before it is
        sent to the downstream controller.  Stock OpenPI DROID checkpoints
        already return rad/s velocity actions, so the official-aligned setting
        is ``1.0``.  Use a different value only when deliberately calibrating
        a simulator-specific profile — do NOT use this to "denormalize" by
        multiplying by per-joint max velocity; the server output is already in
        rad/s, not normalized.
    clip : float
        Input velocity is clipped to ``[-clip, clip]`` before scaling. This
        is a safety cap on rad/s (default 1.0 rad/s per joint), matching the
        OpenPI reference client.
    velocity_lag : dict | None
        Optional ``{"tau_s": (n_arm,), "dc_gain": (n_arm,)}`` first-order lag
        applied to the commanded velocity in ``mode="velocity"``, modelling the
        real robot's controller bandwidth (Genesis's velocity actuator is ~10x
        faster than DROID's). ``None`` (default) is an exact no-op. See
        :meth:`_apply_velocity_lag`.
    velocity_lag_dt : float | None
        Policy action period in seconds, required when ``velocity_lag`` is set.
        This is the *policy* clock (e.g. 0.064 s), not ``env.dt`` (the control
        clock), so it cannot be inferred from the env.
    gripper_broadcast_dofs : int
        Number of gripper DOFs to broadcast the binarized value across
        (2 for parallel-jaw two-finger grippers).
    gripper_threshold : float
        Binarize threshold on the gripper scalar.
    gripper_close_value / gripper_open_value : float
        Emitted target values for the binarized "close" / "open" cases.
        Interpreted by the downstream gripper controller (e.g. passed to
        :class:`ImplicitPDController` as position target after its scale).
    arm_key / gripper_key : str
        Keys in the returned dict — must match the controller names
        registered in the env's action manager.
    """

    def __init__(
        self,
        *,
        n_arm: int = 7,
        entity_name: str = "robot",
        arm_dofs_name: list[str] | None = None,
        dt: float | None = None,
        mode: str = "velocity",
        action_scale: float | list[float] = 1.0,
        clip: float = 1.0,
        velocity_lag: dict[str, "Sequence[float]"] | None = None,
        velocity_compensation: dict[str, "Sequence[float]"] | None = None,
        velocity_lag_dt: float | None = None,
        gripper_broadcast_dofs: int = 2,
        gripper_threshold: float = 0.5,
        gripper_close_value: float = 1.0,
        gripper_open_value: float = 0.0,
        debug_gripper: bool = False,
        arm_key: str = "ee_controller",
        gripper_key: str = "gripper_controller",
    ):
        if not isinstance(n_arm, int) or isinstance(n_arm, bool) or n_arm <= 0:
            raise ValueError(f"n_arm must be a positive integer, got {n_arm!r}")
        self.n_arm = n_arm
        self.entity_name = entity_name
        self.arm_dofs_name = list(arm_dofs_name) if arm_dofs_name is not None else None
        if dt is not None and (not np.isfinite(dt) or dt <= 0.0):
            raise ValueError(f"dt must be a positive finite action period, got {dt!r}")
        self.dt = None if dt is None else float(dt)
        # "velocity_integrate" and "position_integrate" are the same path; the
        # latter is a deprecated alias (see _INTEGRATE_CONTROLLER_KINDS in
        # setups.py, which selects the matching controller).
        if mode not in ("velocity", "velocity_integrate", "position_integrate"):
            raise ValueError(
                "JointVelocityAdapter.mode must be one of "
                "'velocity', 'velocity_integrate', or 'position_integrate' "
                f"(the last is a deprecated alias of the second), got {mode!r}"
            )
        self.mode = mode
        action_scale_array = np.asarray(action_scale, dtype=np.float32)
        if action_scale_array.shape not in ((), (n_arm,)):
            raise ValueError(
                "action_scale must be a scalar or have one value per arm joint; "
                f"expected shape ({n_arm},), got {action_scale_array.shape}"
            )
        if not np.all(np.isfinite(action_scale_array)):
            raise ValueError("action_scale must contain only finite values")
        if not np.isfinite(clip) or clip <= 0.0:
            raise ValueError(f"clip must be positive and finite, got {clip!r}")
        self.action_scale = (
            float(action_scale_array)
            if action_scale_array.ndim == 0
            else action_scale_array.copy()
        )
        self.clip = float(clip)
        self.velocity_lag = self._validate_velocity_lag(velocity_lag, n_arm)
        self.velocity_compensation = self._validate_velocity_compensation(
            velocity_compensation, n_arm
        )
        if self.velocity_lag is not None and self.velocity_compensation is not None:
            raise ValueError("velocity_lag and velocity_compensation are mutually exclusive")
        if self.velocity_lag is not None or self.velocity_compensation is not None:
            if mode != "velocity":
                raise ValueError(
                    f"velocity filtering models the robot's velocity-controller bandwidth and only "
                    f"applies to mode='velocity'; got mode={mode!r}"
                )
            if (
                velocity_lag_dt is None
                or not np.isfinite(velocity_lag_dt)
                or velocity_lag_dt <= 0.0
            ):
                # Cannot fall back to env.dt: that is the *control* period
                # (e.g. 0.02 s), while the filter must run at the *policy action*
                # period (e.g. 0.064 s). Guessing would silently mis-tune the lag.
                raise ValueError(
                    "velocity filtering requires velocity_lag_dt = the policy action period in "
                    "seconds (e.g. 0.064 for a 15.625 Hz policy clock)"
                )
        self.velocity_lag_dt = (
            None if velocity_lag_dt is None else float(velocity_lag_dt)
        )
        self.gripper_broadcast_dofs = gripper_broadcast_dofs
        self.gripper_threshold = gripper_threshold
        self.gripper_close_value = gripper_close_value
        self.gripper_open_value = gripper_open_value
        self.debug_gripper = debug_gripper
        self.arm_key = arm_key
        self.gripper_key = gripper_key
        self._cached_dofs_idx: torch.Tensor | None = None
        self._debug_step = 0
        self._lag_state: np.ndarray | None = None
        self._compensation_previous_input: np.ndarray | None = None
        self._compensation_previous_output: np.ndarray | None = None
        self.last_diagnostics: dict[str, np.ndarray | float | str] | None = None

    @staticmethod
    def _validate_velocity_lag(velocity_lag, n_arm: int):
        """Fail fast on a malformed lag preset rather than mid-rollout."""
        if velocity_lag is None:
            return None
        missing = {"tau_s", "dc_gain"} - set(velocity_lag)
        if missing:
            raise ValueError(
                f"velocity_lag must provide 'tau_s' and 'dc_gain'; missing {sorted(missing)}"
            )
        out = {}
        for key in ("tau_s", "dc_gain"):
            arr = np.asarray(velocity_lag[key], dtype=np.float64)
            if arr.shape != (n_arm,):
                raise ValueError(
                    f"velocity_lag['{key}'] must have shape ({n_arm},), got {arr.shape}"
                )
            out[key] = arr
        if not all(np.all(np.isfinite(values)) for values in out.values()):
            raise ValueError("velocity_lag values must all be finite")
        if not np.all(out["tau_s"] > 0.0):
            raise ValueError("velocity_lag['tau_s'] must be strictly positive (seconds)")
        return out

    @staticmethod
    def _validate_velocity_compensation(velocity_compensation, n_arm: int):
        """Validate parameters for H_real/H_sim first-order compensation."""
        if velocity_compensation is None:
            return None
        required = {"real_tau_s", "real_dc_gain", "sim_tau_s", "sim_dc_gain"}
        missing = required - set(velocity_compensation)
        if missing:
            raise ValueError(
                f"velocity_compensation is missing {sorted(missing)}"
            )
        output = {}
        for key in sorted(required):
            values = np.asarray(velocity_compensation[key], dtype=np.float64)
            if values.shape != (n_arm,):
                raise ValueError(
                    f"velocity_compensation['{key}'] must have shape ({n_arm},), "
                    f"got {values.shape}"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError("velocity_compensation values must all be finite")
            output[key] = values
        if not np.all(output["real_tau_s"] > 0.0) or not np.all(output["sim_tau_s"] > 0.0):
            raise ValueError("velocity_compensation time constants must be positive")
        if not np.all(output["sim_dc_gain"] > 0.0) or not np.all(output["real_dc_gain"] > 0.0):
            raise ValueError("velocity_compensation DC gains must be positive")
        return output

    def _apply_velocity_lag(self, v: np.ndarray, dt: float) -> np.ndarray:
        r"""First-order lag on the *commanded* velocity.

        Reproduces the real DROID controller's finite bandwidth, which Genesis's
        velocity actuator does not have: measured time constant is ~210-320 ms on
        the real robot versus ~11-48 ms in sim, while the DC gains agree (~0.94
        vs ~0.99). The sim/real gap in velocity control is *bandwidth*, not gain,
        which is why a scalar ``action_scale`` is not the right correction.

        Because Genesis tracks commanded velocity essentially deadbeat over one
        policy period, ``v_achieved ~= v_sent``; shaping the command with the real
        transfer function therefore makes the *achieved* profile match:

        .. math::
            y[t] = a\, y[t-1] + b\, u[t], \quad
            a = e^{-dt/\tau}, \quad b = \mathrm{dc}\,(1 - a)

        ``a`` and ``b`` are derived from ``dt`` on every call so the filter stays
        rate-correct if the policy action period changes (the constants were fit
        at 15 Hz; the evaluator runs at 15.625 Hz).
        """
        a = np.exp(-dt / self.velocity_lag["tau_s"])
        b = self.velocity_lag["dc_gain"] * (1.0 - a)
        if self._lag_state is None:
            self._lag_state = np.zeros_like(a)
        self._lag_state = a * self._lag_state + b * np.asarray(v, dtype=np.float64)
        return self._lag_state.astype(np.float32)

    def _apply_velocity_compensation(self, velocity: np.ndarray, dt: float) -> np.ndarray:
        r"""Apply ``H_real / H_sim`` for fitted first-order plant models.

        For ``H=b/(1-a z^-1)``, the causal command filter is
        ``(b_real/b_sim) * (1-a_sim z^-1) / (1-a_real z^-1)``.
        """
        params = self.velocity_compensation
        real_a = np.exp(-dt / params["real_tau_s"])
        sim_a = np.exp(-dt / params["sim_tau_s"])
        real_b = params["real_dc_gain"] * (1.0 - real_a)
        sim_b = params["sim_dc_gain"] * (1.0 - sim_a)
        current_input = np.asarray(velocity, dtype=np.float64)
        if self._compensation_previous_input is None:
            self._compensation_previous_input = np.zeros_like(current_input)
            self._compensation_previous_output = np.zeros_like(current_input)
        output = (
            real_a * self._compensation_previous_output
            + (real_b / sim_b)
            * (current_input - sim_a * self._compensation_previous_input)
        )
        self._compensation_previous_input = current_input.copy()
        self._compensation_previous_output = output.copy()
        return output.astype(np.float32)

    def reset(self) -> None:
        self._cached_dofs_idx = None
        self._debug_step = 0
        # Stateful filter over the episode's command history - must not leak
        # across episode boundaries.
        self._lag_state = None
        self._compensation_previous_input = None
        self._compensation_previous_output = None
        self.last_diagnostics = None

    def _dofs_idx(self, env: "EnvBase") -> torch.Tensor:
        if self._cached_dofs_idx is None:
            entity = env.entities[self.entity_name]
            if self.arm_dofs_name is None:
                raise ValueError(
                    "JointVelocityAdapter.arm_dofs_name must be set before __call__."
                )
            _, idx = entity.find_named_dofs_idx_local(self.arm_dofs_name, preserve_order=True)
            self._cached_dofs_idx = torch.as_tensor(idx, device=env.device)
        return self._cached_dofs_idx

    def __call__(self, raw_action: np.ndarray, *, env: "EnvBase") -> dict[str, torch.Tensor]:
        raw_action = np.asarray(raw_action, dtype=np.float32)
        expected_shape = (self.n_arm + 1,)
        if raw_action.shape != expected_shape:
            raise ValueError(
                f"raw_action must have shape {expected_shape}, got {raw_action.shape}"
            )
        if not np.all(np.isfinite(raw_action)):
            raise ValueError("raw_action must contain only finite values")

        v = np.clip(raw_action[: self.n_arm], -self.clip, self.clip)
        action_scale = np.asarray(self.action_scale, dtype=np.float32)
        v_scaled = v * action_scale  # target controller units, rad/s in velocity mode
        v_prefilter = v_scaled.copy()
        n = env.num_envs
        if self.mode == "velocity":
            if self.velocity_lag is not None:
                v_scaled = self._apply_velocity_lag(v_scaled, self.velocity_lag_dt)
            elif self.velocity_compensation is not None:
                v_scaled = self._apply_velocity_compensation(v_scaled, self.velocity_lag_dt)
            arm_action = _broadcast(_to_tensor(v_scaled, env), n)
        else:
            entity = env.entities[self.entity_name]
            dofs_idx = self._dofs_idx(env)
            dt = float(self.dt if self.dt is not None else env.dt)
            cur_pos = entity.get_dofs_pos()[..., dofs_idx]  # (num_envs, n_arm)
            delta = torch.as_tensor(v_scaled * dt, dtype=torch.float32, device=env.device)
            arm_action = cur_pos + delta.unsqueeze(0)

        g_raw = float(raw_action[self.n_arm])
        g_val = (
            self.gripper_close_value
            if g_raw > self.gripper_threshold
            else self.gripper_open_value
        )
        self.last_diagnostics = {
            "mode": self.mode,
            "raw_arm_action": raw_action[: self.n_arm].copy(),
            "clipped_arm_action": v.copy(),
            "prefilter_target_velocity": v_prefilter,
            "target_velocity": v_scaled.copy(),
            "velocity_lag_enabled": self.velocity_lag is not None,
            "velocity_compensation_enabled": self.velocity_compensation is not None,
            "action_scale": np.asarray(action_scale).copy(),
            "clip": float(self.clip),
            "raw_gripper_action": float(g_raw),
            "gripper_threshold": float(self.gripper_threshold),
            "gripper_command": float(g_val),
            "gripper_intent": "close" if g_raw > self.gripper_threshold else "open",
        }
        if self.debug_gripper:
            intent = "close" if g_raw > self.gripper_threshold else "open"
            print(
                "[pi droid gripper] "
                f"step={self._debug_step:04d} "
                f"raw={g_raw:.4f} "
                f"threshold={self.gripper_threshold:.4f} "
                f"intent={intent} "
                f"adapter_cmd={g_val:.4f} "
                f"close_value={self.gripper_close_value:.4f} "
                f"open_value={self.gripper_open_value:.4f}"
            )
            self._debug_step += 1
        gripper = torch.full(
            (self.gripper_broadcast_dofs,),
            g_val,
            dtype=torch.float32,
            device=env.device,
        )
        return {
            self.arm_key: arm_action,
            self.gripper_key: _broadcast(gripper, n),
        }


# ---------------------------------------------------------------------------
# Joint-position adapter (droid_jointpos)
# ---------------------------------------------------------------------------


class JointPositionAdapter:
    """Adapter for absolute joint-position + binarized gripper actions.

    Pi0.5 DROID joint-position checkpoints are trained in delta joint-position
    space, but OpenPI's output transform reconstructs absolute joint targets by
    adding the current state back before the client receives the chunk. This
    adapter therefore passes the first ``n_arm`` dimensions directly to an
    ``ImplicitPDController`` configured with ``reference_source=ZERO``.
    """

    def __init__(
        self,
        *,
        n_arm: int = 7,
        entity_name: str = "robot",
        arm_dofs_name: list[str] | None = None,
        gripper_broadcast_dofs: int = 2,
        gripper_threshold: float = 0.5,
        gripper_close_value: float = 1.0,
        gripper_open_value: float = 0.0,
        debug_gripper: bool = False,
        arm_key: str = "ee_controller",
        gripper_key: str = "gripper_controller",
    ):
        self.n_arm = n_arm
        self.entity_name = entity_name
        self.arm_dofs_name = list(arm_dofs_name) if arm_dofs_name is not None else None
        self.gripper_broadcast_dofs = gripper_broadcast_dofs
        self.gripper_threshold = gripper_threshold
        self.gripper_close_value = gripper_close_value
        self.gripper_open_value = gripper_open_value
        self.debug_gripper = debug_gripper
        self.arm_key = arm_key
        self.gripper_key = gripper_key
        self._cached_dofs_idx: torch.Tensor | None = None
        self._debug_step = 0
        self.last_diagnostics: dict[str, np.ndarray | float | str] | None = None

    def reset(self) -> None:
        self._cached_dofs_idx = None
        self._debug_step = 0
        self.last_diagnostics = None

    def _dofs_idx(self, env: "EnvBase") -> torch.Tensor:
        if self._cached_dofs_idx is None:
            entity = env.entities[self.entity_name]
            if self.arm_dofs_name is None:
                raise ValueError(
                    "JointPositionAdapter.arm_dofs_name must be set before __call__."
                )
            _, idx = entity.find_named_dofs_idx_local(self.arm_dofs_name, preserve_order=True)
            self._cached_dofs_idx = torch.as_tensor(idx, device=env.device)
        return self._cached_dofs_idx

    def __call__(self, raw_action: np.ndarray, *, env: "EnvBase") -> dict[str, torch.Tensor]:
        raw_action = np.asarray(raw_action, dtype=np.float32)
        target_pos = raw_action[: self.n_arm]

        g_raw = float(raw_action[self.n_arm])
        g_val = (
            self.gripper_close_value
            if g_raw > self.gripper_threshold
            else self.gripper_open_value
        )
        self.last_diagnostics = {
            "mode": "joint_position",
            "raw_arm_action": target_pos.copy(),
            "target_position": target_pos.copy(),
            "raw_gripper_action": float(g_raw),
            "gripper_threshold": float(self.gripper_threshold),
            "gripper_command": float(g_val),
            "gripper_intent": "close" if g_raw > self.gripper_threshold else "open",
        }
        if self.debug_gripper:
            intent = "close" if g_raw > self.gripper_threshold else "open"
            print(
                "[pi droid jointpos gripper] "
                f"step={self._debug_step:04d} "
                f"raw={g_raw:.4f} "
                f"threshold={self.gripper_threshold:.4f} "
                f"intent={intent} "
                f"adapter_cmd={g_val:.4f} "
                f"close_value={self.gripper_close_value:.4f} "
                f"open_value={self.gripper_open_value:.4f}"
            )
            self._debug_step += 1

        arm_action = _broadcast(_to_tensor(target_pos, env), env.num_envs)
        gripper = torch.full(
            (self.gripper_broadcast_dofs,),
            g_val,
            dtype=torch.float32,
            device=env.device,
        )
        return {
            self.arm_key: arm_action,
            self.gripper_key: _broadcast(gripper, env.num_envs),
        }


# ---------------------------------------------------------------------------
# Bimanual joint-position adapter (aloha)
# ---------------------------------------------------------------------------


class BimanualJointPositionAdapter:
    """Adapter for 14-D bimanual joint-position actions (Aloha).

    Splits a 14-D action vector into two 7-D slices and emits them under
    separate controller keys.
    """

    def __init__(
        self,
        *,
        left_n: int = 7,
        right_n: int = 7,
        left_key: str = "left_arm_controller",
        right_key: str = "right_arm_controller",
    ):
        self.left_n = left_n
        self.right_n = right_n
        self.left_key = left_key
        self.right_key = right_key

    def reset(self) -> None:
        pass

    def __call__(self, raw_action: np.ndarray, *, env: "EnvBase") -> dict[str, torch.Tensor]:
        raw_action = np.asarray(raw_action, dtype=np.float32)
        left = _to_tensor(raw_action[: self.left_n], env)
        right = _to_tensor(raw_action[self.left_n : self.left_n + self.right_n], env)
        n = env.num_envs
        return {
            self.left_key: _broadcast(left, n),
            self.right_key: _broadcast(right, n),
        }
