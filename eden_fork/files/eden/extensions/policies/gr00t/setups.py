"""Per-setup strategy classes for Gr00tPolicy.

Each :class:`SetupBase` subclass owns the per-embodiment serialization contract
expected by the GR00T inference server:

* ``observation_options`` / ``action_options`` — classmethod factories used to
  wire the Eden environment.
* ``pack_observations`` — convert Eden obs tensors into the nested
  ``{"video": ..., "state": ..., "language": ...}`` payload that
  ``Gr00tPolicy.get_action`` expects (each leaf carries a leading ``(B, T, ...)``
  axis, ``B = num_envs``).
* ``unpack_actions`` — convert one row of the server's action chunk
  ``(D,)`` numpy array into the ``{controller: torch.Tensor}`` dict consumed by
  Eden's action manager.

The setups below mirror NVIDIA's prebuilt MODALITY_CONFIGS:

* :class:`WidowxSimplerSetup`  — ``simpler_env_widowx``
* :class:`LiberoSetup`         — ``libero_sim``
* :class:`OxeDroidSetup`       — ``oxe_droid_relative_eef_relative_joint``

A handful of helpers from the existing ``pi/`` extension are reused
(``_make_image_groups``, ``_make_ee_delta_actions``, ``EEDeltaAdapter``, …).
Although those names start with ``_``, the patterns are stable enough that
cross-extension reuse is preferred over copy-paste.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from eden.extensions.policies.pi.adapters import EEDeltaAdapter
from eden.extensions.policies.pi.setups import (
    _BRIDGE_DEFAULT_ROT,
    _DROID_ARM_DOFS,
    _gripper_dofs_from_name,
    _make_ee_delta_actions,
    _make_image_groups,
    _to_numpy,
)

if TYPE_CHECKING:
    from eden.extensions.policies.gr00t.policy import Gr00tPolicy
    from eden.options.managers.actions import ActionTermOptions
    from eden.options.managers.observations import ObservationGroupOptions


# ---------------------------------------------------------------------------
# Image preprocessing — Gr00tPolicy may not have openpi_client installed,
# so fall back to a numpy / cv2 path when needed.
# ---------------------------------------------------------------------------


def _resize_uint8(image_np: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Resize an HxWx3 uint8 image to ``image_size``.

    Uses ``cv2.resize`` with the default INTER_LINEAR interpolation, matching
    ``gr00t/eval/sim/SimplerEnv/simpler_env.py`` (reference SimplerEnv eval).
    """
    import cv2

    h, w = image_size
    if image_np.shape[:2] != (h, w):
        image_np = cv2.resize(image_np, (w, h))
    if image_np.dtype != np.uint8:
        image_np = image_np.astype(np.uint8)
    return image_np


def _prepare_image_uint8(image: torch.Tensor, image_size: tuple[int, int]) -> np.ndarray:
    """Eden tensor (HWC or NHWC) -> ``(H, W, 3) uint8`` numpy at ``image_size``."""
    img = image.detach().cpu().numpy()
    if img.ndim == 4:
        img = img[0]
    return _resize_uint8(img, image_size)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class SetupBase(ABC):
    """Strategy for a single GR00T embodiment configuration."""

    # Default chunk-execution policy. Subclasses override.
    pred_action_horizon: int = 8
    exec_horizon: int = 4

    # Default image_size used by ``Gr00tPolicy`` when the policy attribute is
    # left at None (so each setup can match the size its training pipeline
    # used). Subclasses override.
    default_image_size: tuple[int, int] = (224, 224)

    # The order in which per-key (B, T, 1) action streams are concatenated to
    # produce a single (B, T, D) action tensor. Subclasses override.
    action_keys: tuple[str, ...] = ()

    def __init__(self, policy: "Gr00tPolicy") -> None:
        self.policy = policy

    def reset(self) -> None:
        """Clear any per-episode state held by the setup."""

    # -- env wiring ----------------------------------------------------

    @classmethod
    @abstractmethod
    def observation_options(cls, **kwargs) -> dict[str, "ObservationGroupOptions"]:
        ...

    @classmethod
    @abstractmethod
    def action_options(cls, **kwargs) -> dict[str, "ActionTermOptions"]:
        ...

    # -- inference -----------------------------------------------------

    @abstractmethod
    def pack_observations(self, obs: dict) -> dict:
        """Return the nested observation payload for ``PolicyClient._get_action``."""

    @abstractmethod
    def unpack_actions(self, raw_action: np.ndarray) -> dict[str, torch.Tensor]:
        """Convert one ``(D,)`` action row to ``{controller: tensor}``."""

    # -- helpers shared by subclasses ----------------------------------

    def concat_action_chunk(self, action_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Concatenate per-key ``(B, T, 1)`` arrays in ``self.action_keys`` order.

        Returns a ``(T, D)`` float32 array (squeezing ``B == 1``).
        """
        cols = []
        for key in self.action_keys:
            arr = np.asarray(action_dict[key], dtype=np.float32)
            if arr.ndim == 2:  # (T, D) — server already squeezed B
                arr = arr[np.newaxis]
            if arr.shape[0] != 1:
                raise ValueError(
                    f"Gr00tPolicy currently supports num_envs=1; got batch={arr.shape[0]}"
                )
            if arr.ndim != 3:
                raise ValueError(
                    f"Action key {key!r} must be (B, T, D); got shape {arr.shape}"
                )
            cols.append(arr[0])  # (T, D_key)
        return np.concatenate(cols, axis=-1).astype(np.float32)  # (T, D)


# ---------------------------------------------------------------------------
# simpler_env_widowx
# ---------------------------------------------------------------------------


_WIDOWX_DOFS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
_WIDOWX_LANGUAGE_KEY = "annotation.human.action.task_description"
_WIDOWX_VIDEO_KEY = "image_0"


class WidowxSimplerSetup(SetupBase):
    """SimplerEnv WidowX (Bridge) embodiment for GR00T.

    Mirrors :class:`PiPolicy.widowx_bridge`:

    * Proprioception: Eden returns 8-D ``[pos(3), quat_wxyz(4), gripper_openness(1)]``;
      we re-express the rotation in the Bridge top-down frame and split into
      per-key scalars ``x, y, z, roll, pitch, yaw, pad, gripper``.
    * Server actions: 7-D per row, ``[dx, dy, dz, droll, dpitch, dyaw, gripper]``.
      Gripper binarized at 0.5 and sign-flipped for Eden's
      ``BinaryJointController`` (``>0=close``).
    """

    pred_action_horizon: int = 8  # MODALITY_CONFIGS["simpler_env_widowx"]["action"].delta_indices length
    exec_horizon: int = 4
    # Matches gr00t/eval/sim/SimplerEnv/simpler_env.py:WidowXBridgeEnv.
    default_image_size: tuple[int, int] = (256, 256)
    action_keys: tuple[str, ...] = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")

    def __init__(self, policy: "Gr00tPolicy") -> None:
        super().__init__(policy)
        self._adapter = EEDeltaAdapter(
            rotation="euler",
            gripper_mode="binarize",
            gripper_sign_flip=True,
        )

    @classmethod
    def observation_options(
        cls,
        camera_name: str = "camera",
        entity_name: str = "robot",
        ee_link_name: str = "gripper_link",
        gripper_dof_name: str = "left_finger",
        open_gripper_pos: float = 0.037,
        gripper_entity_name: str | None = None,
        gripper_close_pos: float = 0.8,
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        from eden.extensions.policies.pi.custom_terms.observations import (
            pi_ee_pose_in_base,
            pi_ee_pose_in_base_with_separate_gripper,
        )
        from eden.options.managers.observations import ObservationGroupOptions
        from eden.terms import ObsTerm

        groups = _make_image_groups(camera_name, use_wrist_image=False, wrist_camera_name="")

        if gripper_entity_name is not None:
            proprio_func = pi_ee_pose_in_base_with_separate_gripper
            params = {
                "entity_name": entity_name,
                "ee_link_name": ee_link_name,
                "gripper_entity_name": gripper_entity_name,
                "gripper_dof_name": gripper_dof_name,
                "gripper_close_pos": gripper_close_pos,
            }
        else:
            proprio_func = pi_ee_pose_in_base
            params = {
                "entity_name": entity_name,
                "ee_link_name": ee_link_name,
                "gripper_dof_name": gripper_dof_name,
                "open_gripper_pos": open_gripper_pos,
            }

        groups["proprio"] = ObservationGroupOptions(
            ee_pose=ObsTerm.configure(func=proprio_func, params=params),
        )
        return groups

    @classmethod
    def action_options(
        cls,
        entity_name: str = "robot",
        ee_link_name: str = "gripper_link",
        dofs_name: list[str] | None = None,
        scale: float = 0.5,
        **_,
    ) -> dict[str, "ActionTermOptions"]:
        return _make_ee_delta_actions(
            entity_name=entity_name,
            ee_link_name=ee_link_name,
            dofs_name=dofs_name if dofs_name is not None else list(_WIDOWX_DOFS),
            scale=scale,
        )

    # -- packing -------------------------------------------------------

    def pack_observations(self, obs: dict) -> dict:
        p = self.policy
        image_uint8 = _prepare_image_uint8(obs["image"], p.image_size)  # (H, W, 3)

        proprio = _to_numpy(obs["proprio"])  # 8-D
        pos, quat_wxyz, gripper_openness = proprio[:3], proprio[3:7], float(proprio[7])
        quat_xyzw = np.roll(quat_wxyz, -1)
        rot = Rotation.from_quat(quat_xyzw).as_matrix()
        rpy = Rotation.from_matrix(rot @ _BRIDGE_DEFAULT_ROT.T).as_euler("xyz")
        # state order: x, y, z, roll, pitch, yaw, pad, gripper
        state_scalars = {
            "x": float(pos[0]),
            "y": float(pos[1]),
            "z": float(pos[2]),
            "roll": float(rpy[0]),
            "pitch": float(rpy[1]),
            "yaw": float(rpy[2]),
            "pad": 0.0,
            "gripper": gripper_openness,
        }
        state = {
            k: np.asarray([[[v]]], dtype=np.float32)  # (1, T=1, 1)
            for k, v in state_scalars.items()
        }

        video = {
            _WIDOWX_VIDEO_KEY: image_uint8[np.newaxis, np.newaxis],  # (1, T=1, H, W, 3)
        }
        language = {_WIDOWX_LANGUAGE_KEY: [[p.task_description]]}

        return {"video": video, "state": state, "language": language}

    def unpack_actions(self, raw_action: np.ndarray) -> dict[str, torch.Tensor]:
        return self._adapter(raw_action, env=self.policy.env)


# ---------------------------------------------------------------------------
# libero_sim
# ---------------------------------------------------------------------------


_LIBERO_ARM_DOFS = [f"joint{i}" for i in range(1, 8)]
_LIBERO_LANGUAGE_KEY = "annotation.human.action.task_description"


class LiberoSetup(SetupBase):
    """LIBERO Panda end-effector delta embodiment for GR00T.

    State follows the upstream LIBERO wrapper: end-effector position, rotation
    as an axis-angle vector, and the two raw Panda finger positions. Server
    actions are 7-D ``[dx, dy, dz, drx, dry, drz, gripper]`` with axis-angle
    rotation deltas and ``gripper > 0.5`` meaning open.
    """

    pred_action_horizon: int = 16
    exec_horizon: int = 8
    default_image_size: tuple[int, int] = (256, 256)
    action_keys: tuple[str, ...] = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")

    def __init__(self, policy: "Gr00tPolicy") -> None:
        super().__init__(policy)
        self._adapter = EEDeltaAdapter(
            rotation="axis_angle",
            gripper_mode="binarize",
            gripper_sign_flip=True,
        )

    @classmethod
    def observation_options(
        cls,
        camera_name: str = "camera",
        wrist_camera_name: str = "wrist_camera",
        entity_name: str = "robot",
        ee_link_name: str = "hand",
        gripper_left_dof: str = "finger_joint1",
        gripper_right_dof: str = "finger_joint2",
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        from eden.extensions.policies.pi.custom_terms.observations import pi_libero_ee_state
        from eden.options.managers.observations import ObservationGroupOptions
        from eden.terms import ObsTerm

        groups = _make_image_groups(
            camera_name,
            use_wrist_image=True,
            wrist_camera_name=wrist_camera_name,
        )
        groups["proprio"] = ObservationGroupOptions(
            ee_state=ObsTerm.configure(
                func=pi_libero_ee_state,
                params={
                    "entity_name": entity_name,
                    "ee_link_name": ee_link_name,
                    "gripper_left_dof": gripper_left_dof,
                    "gripper_right_dof": gripper_right_dof,
                },
            ),
        )
        return groups

    @classmethod
    def action_options(
        cls,
        entity_name: str = "robot",
        ee_link_name: str = "hand",
        dofs_name: list[str] | None = None,
        gripper_dofs_name: list[str] | None = None,
        gripper_open_pos: float | dict[str, float] = 0.04,
        gripper_close_pos: float | dict[str, float] = 0.0,
        scale: float = 0.5,
        **_,
    ) -> dict[str, "ActionTermOptions"]:
        from eden.managers.terms.actions.binary_actions import BinaryJointController
        from eden.managers.terms.actions.task_space_actions import DifferentialIKController

        return {
            "ee_controller": DifferentialIKController.configure(
                entity_name=entity_name,
                ee_link_name=ee_link_name,
                dofs_name=dofs_name if dofs_name is not None else list(_LIBERO_ARM_DOFS),
                scale=scale,
            ),
            "gripper_controller": BinaryJointController.configure(
                entity_name=entity_name,
                dofs_name=(
                    gripper_dofs_name
                    if gripper_dofs_name is not None
                    else ["finger_joint1", "finger_joint2"]
                ),
                open_action=gripper_open_pos,
                close_action=gripper_close_pos,
            ),
        }

    def pack_observations(self, obs: dict) -> dict:
        p = self.policy
        image = _prepare_image_uint8(obs["image"], p.image_size)
        wrist_image = _prepare_image_uint8(obs["wrist_image"], p.image_size)

        proprio = _to_numpy(obs["proprio"]).astype(np.float32)
        if proprio.shape != (9,):
            raise ValueError(
                "LIBERO proprioception must be [pos(3), quat_wxyz(4), gripper_qpos(2)]; "
                f"got shape {proprio.shape}"
            )
        pos = proprio[:3]
        quat_xyzw = np.roll(proprio[3:7], -1)
        axis_angle = Rotation.from_quat(quat_xyzw).as_rotvec().astype(np.float32)
        gripper = proprio[7:9]

        state_values = {
            "x": pos[0:1],
            "y": pos[1:2],
            "z": pos[2:3],
            "roll": axis_angle[0:1],
            "pitch": axis_angle[1:2],
            "yaw": axis_angle[2:3],
            "gripper": gripper,
        }
        state = {key: value.reshape(1, 1, -1) for key, value in state_values.items()}
        video = {
            "image": image[np.newaxis, np.newaxis],
            "wrist_image": wrist_image[np.newaxis, np.newaxis],
        }
        language = {_LIBERO_LANGUAGE_KEY: [[p.task_description]]}
        return {"video": video, "state": state, "language": language}

    def unpack_actions(self, raw_action: np.ndarray) -> dict[str, torch.Tensor]:
        return self._adapter(raw_action, env=self.policy.env)


# ---------------------------------------------------------------------------
# oxe_droid_relative_eef_relative_joint
# ---------------------------------------------------------------------------


_OXE_DROID_LANGUAGE_KEY = "annotation.language.language_instruction"


class OxeDroidSetup(SetupBase):
    """OXE-DROID (relative EEF + relative joint) embodiment.

    State sent to the server:

    * ``eef_9d`` — current EE pose ``[xyz, rot6d]`` (9-D) in the
      DROID-corrected frame (see ``gr00t_eef_9d``).
    * ``gripper_position`` — scalar in ``[0, 1]`` (**1 = closed**) broadcast from
      the gripper DOF position, matching DROID's robot-state convention.
    * ``joint_position`` — 7 arm DOF positions (radians).

    Action streams returned by the server:

    * ``eef_9d`` (relative) — *unused on output* (state-only here; switch to
      this stream if the env's arm controller is task-space).
    * ``gripper_position`` (absolute) — scalar broadcast across the gripper
      DOFs after passing through ``ImplicitPDController``.
    * ``joint_position`` (relative) — 7-D delta added to the current arm DOF
      positions to produce ``ImplicitPDController`` targets.

    The action route is configurable via ``arm_action_source`` (only
    ``"joint_position"`` is implemented for now).
    """

    pred_action_horizon: int = 40  # delta_indices=list(range(40))
    exec_horizon: int = 8
    # Order matters: concat_action_chunk slices columns by this order.
    # eef_9d (9) + gripper_position (1) + joint_position (7) = 17 columns.
    action_keys: tuple[str, ...] = ("eef_9d", "gripper_position", "joint_position")

    # Isaac-GR00T's DROID client resizes to (180, 320) — but the server
    # resizes again internally, and Eden cameras commonly render at a
    # different aspect ratio. Send square 224x224 (SetupBase default), which
    # empirically gave the closest-to-success behaviour on this scene; the
    # exact pre-resize is only meaningful for fidelity, not correctness.
    # default_image_size: tuple[int, int] = (180, 320)

    # Number of video frames to send per modality key. Must match the running
    # server's modality config (``len(video.delta_indices)``). The stock OXE-DROID
    # pretrain uses ``delta_indices=[-15, 0]`` (T=2). Override
    # ``Gr00tPolicy.video_horizon`` to 1 if your fine-tune collapses to a single
    # frame.
    video_horizon: int = 2
    # Stride (in env steps) between successive video frames when
    # ``video_horizon > 1``. Mirrors negative ``delta_indices`` like
    # ``[-15, 0]`` (=> stride 15).
    video_stride: int = 15

    # Class attrs the policy.configure(...) flow can override per-instance.
    arm_dofs_name: tuple[str, ...] = tuple(_DROID_ARM_DOFS)
    gripper_close_pos: float = 0.8
    gripper_dof_name: str = "left_driver_joint"

    # Gripper hysteresis thresholds on the server's closedness output [0, 1].
    # Once *open*, only switch to closed when ``closedness > gripper_close_threshold``.
    # Once *closed*, only switch to open when ``closedness < gripper_open_threshold``.
    # Defaults to a simple threshold at 0.5 (matches upstream
    # ``examples/DROID/main_gr00t.py``). Set ``gripper_open_threshold=0.4`` and
    # ``gripper_close_threshold=0.6`` to suppress fast open/close chatter
    # around 0.5 (cheap sim-side replacement for hardware-gripper inertia).
    gripper_open_threshold: float = 0.4
    gripper_close_threshold: float = 0.6
    gripper_binarization_mode: str = "stabilized-chunk"
    gripper_hold_steps: int = 0

    def __init__(self, policy: "Gr00tPolicy") -> None:
        super().__init__(policy)
        # Allow the policy instance to override video_horizon / video_stride.
        policy_video_horizon = getattr(policy, "video_horizon", None)
        if policy_video_horizon is not None:
            self.video_horizon = int(policy_video_horizon)
        policy_video_stride = getattr(policy, "video_stride", None)
        if policy_video_stride is not None:
            self.video_stride = int(policy_video_stride)
        # Per-instance hysteresis thresholds (policy can override).
        self.gripper_open_threshold = float(
            getattr(policy, "gripper_open_threshold", self.gripper_open_threshold)
        )
        self.gripper_close_threshold = float(
            getattr(policy, "gripper_close_threshold", self.gripper_close_threshold)
        )
        if self.gripper_close_threshold < self.gripper_open_threshold:
            raise ValueError(
                "GR00T gripper hysteresis requires close_threshold >= open_threshold "
                f"(got {self.gripper_close_threshold} < {self.gripper_open_threshold})."
            )
        self.gripper_binarization_mode = str(
            getattr(policy, "gripper_binarization_mode", self.gripper_binarization_mode)
        )
        if self.gripper_binarization_mode not in {
            "official-per-action",
            "stabilized-chunk",
        }:
            raise ValueError(
                "GR00T gripper_binarization_mode must be official-per-action or "
                f"stabilized-chunk; got {self.gripper_binarization_mode!r}."
            )
        self.gripper_hold_steps = max(
            0, int(getattr(policy, "gripper_hold_steps", self.gripper_hold_steps))
        )
        self.debug_gripper = bool(getattr(policy, "debug_gripper", False))
        # Latched gripper command — 0.0 = open, 1.0 = closed. Starts open.
        self._last_gripper_closed_cmd: float = 0.0
        self._gripper_hold_remaining: int = 0
        self._debug_step: int = 0
        self.last_diagnostics: dict[str, float | str] | None = None
        self.last_input_diagnostics: dict[str, float] | None = None
        # Per-key rolling history of resized uint8 frames. Sized so we can
        # index ``-(video_horizon - 1) * video_stride`` without re-buffering.
        self._image_history: dict[str, list[np.ndarray]] = {
            "exterior_image_1_left": [],
            "wrist_image_left": [],
        }

    def reset(self) -> None:
        for k in self._image_history:
            self._image_history[k] = []
        self._last_gripper_closed_cmd = 0.0
        self._gripper_hold_remaining = 0
        self._debug_step = 0
        self.last_diagnostics = None
        self.last_input_diagnostics = None

    def _choose_gripper_closed_cmd(
        self,
        gripper_closedness: float,
        *,
        source: str,
    ) -> float:
        """Latch noisy DROID gripper closedness into Eden gripper closedness."""
        prev_cmd = self._last_gripper_closed_cmd
        hold_before = self._gripper_hold_remaining

        if self._gripper_hold_remaining > 0:
            self._gripper_hold_remaining -= 1
            closed_cmd = prev_cmd
            decision = "hold"
        elif prev_cmd >= 0.5:  # currently closed
            if gripper_closedness < self.gripper_open_threshold:
                closed_cmd = 0.0
                decision = "open"
            else:
                closed_cmd = 1.0
                decision = "stay_closed"
        else:  # currently open
            if gripper_closedness > self.gripper_close_threshold:
                closed_cmd = 1.0
                decision = "close"
            else:
                closed_cmd = 0.0
                decision = "stay_open"

        if closed_cmd != prev_cmd and self.gripper_hold_steps > 0:
            self._gripper_hold_remaining = self.gripper_hold_steps - 1

        self._last_gripper_closed_cmd = closed_cmd
        self.last_diagnostics = {
            "source": source,
            "raw_gripper_closedness": float(gripper_closedness),
            "latched_gripper_closedness": float(closed_cmd),
            "gripper_closed_command": float(closed_cmd),
            "gripper_open_threshold": float(self.gripper_open_threshold),
            "gripper_close_threshold": float(self.gripper_close_threshold),
            "gripper_hold_steps": float(self.gripper_hold_steps),
            "gripper_hold_remaining_before": float(hold_before),
            "gripper_hold_remaining_after": float(self._gripper_hold_remaining),
            "gripper_intent": "close" if closed_cmd >= 0.5 else "open",
            "gripper_decision": decision,
        }
        if self.debug_gripper:
            print(
                "[gr00t droid gripper] "
                f"step={self._debug_step:04d} "
                f"source={source} "
                f"raw_closed={gripper_closedness:.4f} "
                f"latched_closed={closed_cmd:.1f} "
                f"cmd_closed={closed_cmd:.1f} "
                f"decision={decision} "
                f"thresholds=(open<{self.gripper_open_threshold:.3f},"
                f"close>{self.gripper_close_threshold:.3f}) "
                f"hold={self._gripper_hold_remaining}"
            )
            self._debug_step += 1
        return closed_cmd

    @classmethod
    def observation_options(
        cls,
        camera_name: str = "camera",
        wrist_camera_name: str = "wrist_camera",
        entity_name: str = "robot",
        ee_link_name: str = "gripper_link",
        arm_dofs_name: list[str] | None = None,
        gripper_dof_name: str = "left_driver_joint",
        gripper_entity_name: str | None = None,
        gripper_close_pos: float = 0.8,
        eef_tool_frame_offset_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        from eden.extensions.policies.gr00t.custom_terms.observations import (
            gr00t_eef_9d,
            gr00t_joint_state_with_closedness,
        )
        from eden.options.managers.observations import ObservationGroupOptions
        from eden.terms import ObsTerm

        if arm_dofs_name is None:
            arm_dofs_name = list(_DROID_ARM_DOFS)

        groups = _make_image_groups(camera_name, use_wrist_image=True, wrist_camera_name=wrist_camera_name)

        # eef_9d
        groups["eef_9d"] = ObservationGroupOptions(
            pose=ObsTerm.configure(
                func=gr00t_eef_9d,
                params={
                    "entity_name": entity_name,
                    "ee_link_name": ee_link_name,
                    "tool_frame_offset_euler": tuple(eef_tool_frame_offset_euler),
                },
            ),
        )

        # joint_position + gripper_position (closedness, matching DROID
        # ``robot_state["gripper_position"]`` where 1 = closed).
        joint_func = gr00t_joint_state_with_closedness
        joint_params = {
            "arm_entity_name": entity_name,
            "arm_dofs_name": arm_dofs_name,
            "gripper_entity_name": gripper_entity_name if gripper_entity_name is not None else entity_name,
            "gripper_dof_name": gripper_dof_name,
            "gripper_close_pos": gripper_close_pos,
        }
        groups["joint_state"] = ObservationGroupOptions(
            joint=ObsTerm.configure(func=joint_func, params=joint_params),
        )
        return groups

    @classmethod
    def action_options(
        cls,
        entity_name: str = "robot",
        arm_dofs_name: list[str] | None = None,
        gripper_dof_name: str = "left_driver_joint",
        gripper_entity_name: str | None = None,
        gripper_close_pos: float = 0.8,
        **_,
    ) -> dict[str, "ActionTermOptions"]:
        from eden.constants import ReferenceSource
        from eden.managers.terms.actions.joint_actions import ImplicitPDController

        if arm_dofs_name is None:
            arm_dofs_name = list(_DROID_ARM_DOFS)

        arm_ctrl = ImplicitPDController.configure(
            entity_name=entity_name,
            dofs_name=arm_dofs_name,
            reference_source=ReferenceSource.ZERO,
        )
        gripper_entity = gripper_entity_name if gripper_entity_name is not None else entity_name
        gripper_dofs = _gripper_dofs_from_name(gripper_dof_name)
        gripper_ctrl = ImplicitPDController.configure(
            entity_name=gripper_entity,
            dofs_name=gripper_dofs,
            scale=gripper_close_pos,
            reference_source=ReferenceSource.ZERO,
        )
        return dict(ee_controller=arm_ctrl, gripper_controller=gripper_ctrl)

    # -- action-chunk post-processing ----------------------------------

    def concat_action_chunk(self, action_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Concatenate per-key chunks, then latch the gripper for the whole chunk.

        The model often emits gripper ``closedness`` that crosses 0.5 within a
        single chunk and even more often across chunks, causing fast
        open/close chatter when each per-step value is binarized
        independently. Make one open/close decision per chunk (driven by
        the chunk's *mean* closedness with hysteresis against the last latched
        state) and broadcast it across all rows of the chunk so
        ``unpack_actions`` sees a constant signal.
        """
        chunk = super().concat_action_chunk(action_dict)  # (T, 17)

        if self.gripper_binarization_mode == "official-per-action":
            # Match NVIDIA examples/DROID/main_gr00t.py: do not average or
            # latch the chunk. unpack_actions binarizes each executed row with
            # the official strict ``gripper_position > 0.5`` comparison.
            self.last_diagnostics = {
                "source": "official_per_action",
                "raw_gripper_closedness": float(chunk[0, 9]),
                "latched_gripper_closedness": float(chunk[0, 9] > 0.5),
                "gripper_closed_command": float(chunk[0, 9] > 0.5),
                "gripper_open_threshold": 0.5,
                "gripper_close_threshold": 0.5,
                "gripper_hold_steps": 0.0,
                "gripper_hold_remaining_before": 0.0,
                "gripper_hold_remaining_after": 0.0,
                "gripper_intent": "per_action",
                "gripper_decision": "official_per_action",
            }
            return chunk

        # Mean across the chunk is robust to a single outlier step.
        chunk_closedness = float(np.mean(chunk[:, 9]))

        closed_cmd = self._choose_gripper_closed_cmd(
            chunk_closedness,
            source="chunk_mean",
        )

        chunk[:, 9] = closed_cmd
        return chunk

    # -- packing -------------------------------------------------------

    def _push_history(self, key: str, frame: np.ndarray) -> np.ndarray:
        """Append ``frame`` and return the ``video_horizon`` frames the server expects.

        For ``video_horizon == 1`` this is just ``frame[None]``. For larger
        horizons the buffer holds enough history to index back
        ``(video_horizon - 1) * video_stride`` steps; missing history is
        padded by repeating the oldest available frame.
        """
        T = self.video_horizon
        if T <= 1:
            return frame[np.newaxis]  # (1, H, W, 3)

        hist = self._image_history[key]
        hist.append(frame)
        max_len = (T - 1) * self.video_stride + 1
        if len(hist) > max_len:
            del hist[: len(hist) - max_len]

        seq = []
        for i in range(T):
            offset = (T - 1 - i) * self.video_stride
            seq.append(hist[-(offset + 1)] if offset + 1 <= len(hist) else hist[0])
        return np.stack(seq, axis=0)  # (T, H, W, 3)

    def pack_observations(self, obs: dict) -> dict:
        p = self.policy

        ext_frame = _prepare_image_uint8(obs["image"], p.image_size)
        ext_seq = self._push_history("exterior_image_1_left", ext_frame)[np.newaxis]  # (1, T, H, W, 3)

        if "wrist_image" in obs:
            wrist_frame = _prepare_image_uint8(obs["wrist_image"], p.image_size)
        else:
            wrist_frame = ext_frame  # fall back when no wrist camera is configured
        wrist_seq = self._push_history("wrist_image_left", wrist_frame)[np.newaxis]

        eef_9d = _to_numpy(obs["eef_9d"]).astype(np.float32)  # (9,)
        joint_state = _to_numpy(obs["joint_state"]).astype(np.float32)  # (8,)
        joint_pos = joint_state[:7]
        gripper_closedness = float(joint_state[7])  # 1 = closed (DROID convention)
        self.last_input_diagnostics = {
            "state_gripper_closedness": gripper_closedness,
            "eef_x": float(eef_9d[0]),
            "eef_y": float(eef_9d[1]),
            "eef_z": float(eef_9d[2]),
            "joint_min": float(np.min(joint_pos)),
            "joint_max": float(np.max(joint_pos)),
        }
        if self.debug_gripper:
            print(
                "[gr00t droid input] "
                f"state_grip_closed={gripper_closedness:.4f} "
                f"eef_xyz=({eef_9d[0]:.3f},{eef_9d[1]:.3f},{eef_9d[2]:.3f}) "
                f"joint_range=({np.min(joint_pos):.3f},{np.max(joint_pos):.3f})"
            )

        state = {
            "eef_9d": eef_9d.reshape(1, 1, 9),
            "gripper_position": np.asarray([[[gripper_closedness]]], dtype=np.float32),
            "joint_position": joint_pos.reshape(1, 1, 7),
        }
        video = {
            "exterior_image_1_left": ext_seq,
            "wrist_image_left": wrist_seq,
        }
        language = {_OXE_DROID_LANGUAGE_KEY: [[p.task_description]]}

        return {"video": video, "state": state, "language": language}

    def unpack_actions(self, raw_action: np.ndarray) -> dict[str, torch.Tensor]:
        # raw_action layout: [eef_9d(9), gripper_position(1), joint_position(7)] = 17
        #
        # IMPORTANT: gr00t's server-side ``_decode_action`` already converts
        # RELATIVE actions to ABSOLUTE using the current state as reference
        # (state_action_processor.py: ``_convert_to_absolute_action``). So
        # ``joint_position`` arrives as absolute joint targets (radians) and
        # ``gripper_position`` as an absolute gripper value — we must NOT
        # add ``current_q`` again here.
        env = self.policy.env
        joint_target = raw_action[10:17]

        # In stabilized-chunk mode concat_action_chunk has already broadcast a
        # latched value. In official-per-action mode this strict comparison is
        # the same per-row binarization as NVIDIA's DROID client.
        gripper_closed_cmd = 1.0 if float(raw_action[9]) > 0.5 else 0.0

        target_t = torch.as_tensor(
            joint_target, dtype=torch.float32, device=env.device
        ).unsqueeze(0).expand(env.num_envs, -1)
        gripper_t = torch.as_tensor(
            [[gripper_closed_cmd]], dtype=torch.float32, device=env.device
        ).expand(env.num_envs, self.policy.gripper_n_dofs)

        return {"ee_controller": target_t, "gripper_controller": gripper_t}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


SETUP_REGISTRY: dict[str, type[SetupBase]] = {
    "simpler_env_widowx": WidowxSimplerSetup,
    "libero_sim": LiberoSetup,
    "oxe_droid_relative_eef_relative_joint": OxeDroidSetup,
}
