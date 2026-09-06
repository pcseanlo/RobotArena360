"""Per-setup strategy classes for PiPolicy.

Each ``SetupBase`` subclass encapsulates all setup-specific logic:

* ``observation_options`` / ``action_options`` — classmethod factory helpers
  called by ``PiPolicy`` to wire the Eden environment.
* ``pack_observations`` — converts Eden obs tensors to the server payload dict.
* An :mod:`~.adapters` instance performs action unpacking (rotation/gripper
  conventions, sticky latching, client-side velocity integration, etc.).
* ``reset`` — clears any internal state held by the adapter.

Adding a new setup means subclassing ``SetupBase`` (or ``_EEDeltaBase``),
implementing ``_pack_state`` / ``pack_observations``, choosing / constructing
an adapter, and registering the class in :data:`SETUP_REGISTRY`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from eden.extensions.policies.pi.adapters import (
    BimanualJointPositionAdapter,
    EEDeltaAdapter,
    JointPositionAdapter,
    JointVelocityAdapter,
)

if TYPE_CHECKING:
    from eden.extensions.policies.pi.policy import PiPolicy
    from eden.options.managers.actions import ActionTermOptions
    from eden.options.managers.observations import ObservationGroupOptions


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Bridge/WidowX top-down EE convention.  EE poses in Bridge data are expressed
# relative to a top-down pose, not the robot base.  See:
# https://github.com/rail-berkeley/bridge_data_robot/blob/b841131ec/widowx_envs/widowx_controller/src/widowx_controller/widowx_controller.py#L203
_BRIDGE_DEFAULT_ROT = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)

_WIDOWX_DOFS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
_DROID_ARM_DOFS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]

# Arm-controller kinds that integrate the policy's rad/s output into position
# targets client-side instead of driving Genesis's velocity actuator. Both names
# select the same controller and the same adapter branch; "velocity_integrate"
# is the current name and "position_integrate" is kept as a deprecated alias for
# existing configs.
_INTEGRATE_CONTROLLER_KINDS = ("velocity_integrate", "position_integrate")
_ALOHA_LEFT_DOFS = [
    "left_waist", "left_shoulder", "left_elbow",
    "left_forearm_roll", "left_wrist_angle", "left_wrist_rotate", "left_gripper",
]
_ALOHA_RIGHT_DOFS = [
    "right_waist", "right_shoulder", "right_elbow",
    "right_forearm_roll", "right_wrist_angle", "right_wrist_rotate", "right_gripper",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _to_numpy(t: torch.Tensor) -> np.ndarray:
    """Move a tensor to CPU and convert to numpy, dropping the batch dim."""
    arr = t.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr[0]
    return arr


def _prepare_image(image: torch.Tensor, image_tools, image_size: tuple[int, int]) -> np.ndarray:
    """Resize + uint8-convert an Eden image tensor (HWC or NHWC)."""
    img = image.detach().cpu().numpy()
    if img.ndim == 4:
        img = img[0]
    h, w = image_size
    img = image_tools.resize_with_pad(img, h, w)
    return image_tools.convert_to_uint8(img)


def _quat_wxyz_to_axis_angle(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a wxyz unit quaternion to a 3-D axis-angle vector.

    Matches ``_quat2axisangle`` from robosuite used in the LIBERO example
    (``~/user_data/openpi/examples/libero/main.py``), adapted for wxyz input.
    """
    w, x, y, z = quat_wxyz
    w = float(np.clip(w, -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3)
    angle = 2.0 * math.acos(w)
    return np.array([x, y, z]) * angle / den


def _make_image_groups(
    camera_name: str,
    use_wrist_image: bool,
    wrist_camera_name: str,
) -> dict[str, "ObservationGroupOptions"]:
    """Build ``image`` (and optionally ``wrist_image``) observation groups."""
    from eden.managers.terms.observations.camera import rgb_image
    from eden.options.managers.observations import ObservationGroupOptions
    from eden.terms import ObsTerm

    groups: dict[str, ObservationGroupOptions] = {
        "image": ObservationGroupOptions(
            rgb=ObsTerm.configure(func=rgb_image, params={"camera_name": camera_name}),
        ),
    }
    if use_wrist_image:
        groups["wrist_image"] = ObservationGroupOptions(
            rgb=ObsTerm.configure(func=rgb_image, params={"camera_name": wrist_camera_name}),
        )
    return groups


def _make_ee_delta_actions(
    entity_name: str,
    ee_link_name: str,
    dofs_name: list[str],
    scale: float,
) -> dict[str, "ActionTermOptions"]:
    """Return ``ee_controller`` + ``gripper_controller`` for EE-delta setups."""
    from eden.managers.terms.actions.task_space_actions import DifferentialIKController
    from eden.managers.terms.actions.binary_actions import BinaryJointController

    return dict(
        ee_controller=DifferentialIKController.configure(
            entity_name=entity_name,
            ee_link_name=ee_link_name,
            dofs_name=dofs_name,
            scale=scale,
        ),
        gripper_controller=BinaryJointController.configure(
            entity_name=entity_name,
            dofs_name=["left_finger", "right_finger"],
            open_action={"left_finger": 0.037, "right_finger": -0.037},
            close_action=0.0,
        ),
    )


def _gripper_dofs_from_name(gripper_dof_name: str) -> list[str]:
    """Expand common single-sided gripper names to their paired DOFs."""
    paired_dofs = {
        "left_driver_joint": ["left_driver_joint", "right_driver_joint"],
        "right_driver_joint": ["left_driver_joint", "right_driver_joint"],
    }
    return paired_dofs.get(gripper_dof_name, [gripper_dof_name])


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class SetupBase(ABC):
    """Abstract strategy for a single pi0 environment configuration.

    Concrete subclasses own:

    * ``pack_observations`` — setup-specific obs → server payload.
    * ``adapter`` — an object with ``__call__(raw_action, *, env)`` and
      ``reset()`` that converts a raw server action array into an Eden
      ``{controller_name: torch.Tensor}`` dict.

    Env wiring (``observation_options`` / ``action_options``) stays as
    classmethod factories so the caller can build the env without a live
    ``PiPolicy`` instance.
    """

    # Subclasses set this in __init__.
    adapter: object = None

    def __init__(self, policy: "PiPolicy") -> None:
        self.policy = policy

    def reset(self) -> None:
        """Clear any per-episode state (sticky gripper, cached indices, ...)."""
        if self.adapter is not None and hasattr(self.adapter, "reset"):
            self.adapter.reset()

    @classmethod
    @abstractmethod
    def observation_options(cls, **kwargs) -> dict[str, "ObservationGroupOptions"]:
        """Return the observation group options to register with the Eden env."""

    @classmethod
    @abstractmethod
    def action_options(cls, **kwargs) -> dict[str, "ActionTermOptions"]:
        """Return the action term options to register with the Eden env."""

    @abstractmethod
    def pack_observations(self, obs: dict) -> dict:
        """Convert Eden obs tensors to the WebSocket server payload dict."""

    def unpack_actions(self, raw_action: np.ndarray) -> dict[str, torch.Tensor]:
        """Delegate to the adapter by default."""
        if self.adapter is None:
            raise NotImplementedError(f"{type(self).__name__} has no adapter set")
        return self.adapter(raw_action, env=self.policy.env)


# ---------------------------------------------------------------------------
# EE-delta shared base (widowx_bridge, google_robot, libero)
# ---------------------------------------------------------------------------

class _EEDeltaBase(SetupBase):
    """Shared obs structure for EE-delta setups.

    Subclasses must set ``self.adapter = EEDeltaAdapter(...)`` in ``__init__``
    and implement :meth:`_pack_state` for setup-specific proprio encoding.
    """

    primary_image_key: str = "observation/image"
    wrist_image_key: str = "observation/wrist_image"
    state_key: str = "observation/state"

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

    def pack_observations(self, obs: dict) -> dict:
        p = self.policy
        primary_img = _prepare_image(obs["image"], p._image_tools, p.image_size)

        proprio = _to_numpy(obs["proprio"])
        state = self._pack_state(proprio)

        payload = {
            self.primary_image_key: primary_img,
            self.state_key: state.astype(np.float32),
            "prompt": p.task_description,
        }
        if p.use_wrist_image and "wrist_image" in obs:
            payload[self.wrist_image_key] = _prepare_image(
                obs["wrist_image"], p._image_tools, p.image_size
            )
        return payload

    @abstractmethod
    def _pack_state(self, proprio: np.ndarray) -> np.ndarray:
        """Convert the Eden proprio vector to the state vector sent to the server."""


# ---------------------------------------------------------------------------
# widowx_bridge
# ---------------------------------------------------------------------------

class WidowxBridgeSetup(_EEDeltaBase):
    """Bridge/WidowX EE-delta setup.

    Proprioception: 8-D ``[xyz, rpy, pad, gripper_openness]``.
    The EE rotation is re-expressed relative to the Bridge top-down frame.
    Server actions: 7-D ``[dx, dy, dz, drx_euler, dry_euler, drz_euler, gripper]``,
    gripper binarized at 0.5 (``>0.5 → open``); sign-flipped for Eden.
    """

    def __init__(self, policy: "PiPolicy") -> None:
        super().__init__(policy)
        self.adapter = EEDeltaAdapter(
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
        use_wrist_image: bool = False,
        wrist_camera_name: str = "wrist_camera",
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        from eden.extensions.policies.pi.custom_terms.observations import (
            pi_ee_pose_in_base,
            pi_ee_pose_in_base_with_separate_gripper,
        )
        from eden.options.managers.observations import ObservationGroupOptions
        from eden.terms import ObsTerm

        groups = _make_image_groups(camera_name, use_wrist_image, wrist_camera_name)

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

    def _pack_state(self, proprio: np.ndarray) -> np.ndarray:
        pos, quat_wxyz, gripper_openness = proprio[:3], proprio[3:7], float(proprio[7])
        quat_xyzw = np.roll(quat_wxyz, -1)
        rot = Rotation.from_quat(quat_xyzw).as_matrix()
        rpy = Rotation.from_matrix(rot @ _BRIDGE_DEFAULT_ROT.T).as_euler("xyz")
        return np.concatenate([pos, rpy, np.zeros(1), [gripper_openness]])


# ---------------------------------------------------------------------------
# google_robot
# ---------------------------------------------------------------------------

class GoogleRobotSetup(_EEDeltaBase):
    """Fractal/Google-Robot EE-delta setup.

    Proprioception: 8-D ``[xyz, quat_xyzw, gripper_closedness]``.
    Server actions: EE-delta (Euler) + gripper; gripper uses a sticky latch
    (10-step hold, fractal convention) to match the checkpoint's training
    recipe.
    """

    _STICKY_NUM_REPEAT = 10

    def __init__(self, policy: "PiPolicy") -> None:
        super().__init__(policy)
        self.adapter = EEDeltaAdapter(
            rotation="euler",
            gripper_mode="sticky",
            gripper_sign_flip=True,
            sticky_repeats=self._STICKY_NUM_REPEAT,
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
        use_wrist_image: bool = False,
        wrist_camera_name: str = "wrist_camera",
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        return WidowxBridgeSetup.observation_options(
            camera_name=camera_name,
            entity_name=entity_name,
            ee_link_name=ee_link_name,
            gripper_dof_name=gripper_dof_name,
            open_gripper_pos=open_gripper_pos,
            gripper_entity_name=gripper_entity_name,
            gripper_close_pos=gripper_close_pos,
            use_wrist_image=use_wrist_image,
            wrist_camera_name=wrist_camera_name,
        )

    def _pack_state(self, proprio: np.ndarray) -> np.ndarray:
        pos, quat_wxyz, gripper_openness = proprio[:3], proprio[3:7], float(proprio[7])
        quat_xyzw = np.roll(quat_wxyz, -1)
        gripper_closedness = 1.0 - gripper_openness
        return np.concatenate([pos, quat_xyzw, [gripper_closedness]])


# ---------------------------------------------------------------------------
# libero
# ---------------------------------------------------------------------------

class LiberoSetup(_EEDeltaBase):
    """Libero EE-delta setup.

    Proprioception: 8-D ``[pos(3), axis_angle(3), gripper_qpos(2)]``.
    Server actions: 7-D with **axis-angle** rotation deltas (robosuite
    OSC_POSE convention) — the adapter converts them to Euler so they can
    be consumed by Eden's ``DifferentialIKController``. Gripper is binarized.
    """

    def __init__(self, policy: "PiPolicy") -> None:
        super().__init__(policy)
        self.adapter = EEDeltaAdapter(
            rotation="axis_angle",
            gripper_mode="binarize",
            gripper_sign_flip=True,
        )

    @classmethod
    def observation_options(
        cls,
        camera_name: str = "camera",
        entity_name: str = "robot",
        ee_link_name: str = "gripper_link",
        gripper_left_dof: str = "left_finger",
        gripper_right_dof: str = "right_finger",
        use_wrist_image: bool = False,
        wrist_camera_name: str = "wrist_camera",
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        from eden.extensions.policies.pi.custom_terms.observations import pi_libero_ee_state
        from eden.options.managers.observations import ObservationGroupOptions
        from eden.terms import ObsTerm

        groups = _make_image_groups(camera_name, use_wrist_image, wrist_camera_name)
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

    def _pack_state(self, proprio: np.ndarray) -> np.ndarray:
        # proprio: [pos(3), quat_wxyz(4), g_left(1), g_right(1)] = 9-D
        pos = proprio[:3]
        quat_wxyz = proprio[3:7]
        gripper_qpos = proprio[7:9]
        axis_angle = _quat_wxyz_to_axis_angle(quat_wxyz)
        return np.concatenate([pos, axis_angle, gripper_qpos])  # 8-D


# ---------------------------------------------------------------------------
# droid
# ---------------------------------------------------------------------------

class DroidSetup(SetupBase):
    """DROID joint-velocity setup.

    Server actions: ``(T, 8)`` = 7 raw joint velocities in rad/s (clipped to
    ``[-1, 1]`` on the client as a safety cap, not a denormalization) + 1
    gripper scalar binarized at 0.5 (see
    ``~/user_data/openpi/examples/droid/main.py``).

    By default this setup sends scaled rad/s commands to
    :class:`ImplicitVelocityController`, matching the OpenPI DROID robot-side
    ``joint_velocity`` action space. Integration fallback modes convert
    velocities client-side into position targets for
    :class:`ImplicitPDController`::

        target_pos = current_pos + dt * action_scale * clip(v, -1, 1)

    Class attributes provide the integration configuration — override on a
    subclass if your robot uses different dof names or velocity scaling.
    """

    # Velocity config — override on a subclass if needed.
    entity_name: str = "robot"
    arm_dofs_name: list[str] = list(_DROID_ARM_DOFS)
    arm_controller_kind: str = "velocity"
    # OpenPI returns DROID arm actions after output unnormalization, so the
    # official-aligned client-side unit conversion is pass-through.
    action_scale: float | list[float] | tuple[float, ...] = 1.0
    velocity_clip: float = 1.0

    def __init__(self, policy: "PiPolicy") -> None:
        super().__init__(policy)
        arm_controller_kind = getattr(policy, "droid_arm_controller_kind", self.arm_controller_kind)
        policy_action_scale = getattr(policy, "droid_action_scale", None)
        if policy_action_scale is None:
            # Compatibility path for older callers that still use the original
            # "max velocity" name for this conversion factor.
            policy_action_scale = getattr(policy, "droid_max_velocity", None)
        if policy_action_scale is None:
            policy_action_scale = self.action_scale
        action_period_s = getattr(policy, "droid_action_period_s", None)
        lag_period_s = getattr(policy, "droid_velocity_lag_dt", None)
        if lag_period_s is None:
            lag_period_s = action_period_s
        self.adapter = JointVelocityAdapter(
            n_arm=7,
            entity_name=self.entity_name,
            arm_dofs_name=list(self.arm_dofs_name),
            mode=arm_controller_kind,
            # Integration happens once per newly scheduled policy action, not
            # once per 50 Hz plant tick. The target is then held by the caller.
            dt=action_period_s,
            action_scale=policy_action_scale,
            clip=getattr(policy, "droid_velocity_clip", self.velocity_clip),
            # Velocity-path only. DroidJointPositionSetup bypasses this __init__
            # (it calls SetupBase.__init__ and builds JointPositionAdapter), so
            # the lag can never reach the joint-position controller.
            velocity_lag=getattr(policy, "droid_velocity_lag", None),
            velocity_compensation=getattr(policy, "droid_velocity_compensation", None),
            velocity_lag_dt=lag_period_s,
            gripper_broadcast_dofs=policy.gripper_n_dofs,
            gripper_threshold=getattr(policy, "droid_gripper_threshold", 0.5),
            gripper_close_value=1.0,
            gripper_open_value=0.0,
            debug_gripper=getattr(policy, "droid_debug_gripper", False),
        )

    @classmethod
    def observation_options(
        cls,
        camera_name: str = "camera",
        arm_entity_name: str = "robot",
        arm_dofs_name: list[str] | None = None,
        gripper_entity_name: str | None = None,
        gripper_dof_name: str = "left_driver_joint",
        gripper_close_pos: float = 0.8,
        use_wrist_image: bool = False,
        wrist_camera_name: str = "wrist_camera",
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        from eden.extensions.policies.pi.custom_terms.observations import (
            pi_joint_state,
            pi_joint_state_with_gripper,
        )
        from eden.options.managers.observations import ObservationGroupOptions
        from eden.terms import ObsTerm

        if arm_dofs_name is None:
            arm_dofs_name = list(_DROID_ARM_DOFS)

        groups = _make_image_groups(camera_name, use_wrist_image, wrist_camera_name)

        if gripper_entity_name is not None:
            func = pi_joint_state_with_gripper
            params = {
                "arm_entity_name": arm_entity_name,
                "arm_dofs_name": arm_dofs_name,
                "gripper_entity_name": gripper_entity_name,
                "gripper_dof_name": gripper_dof_name,
                "gripper_close_pos": gripper_close_pos,
            }
        else:
            func = pi_joint_state
            params = {
                "entity_name": arm_entity_name,
                "dofs_name": arm_dofs_name + [gripper_dof_name],
            }

        groups["proprio"] = ObservationGroupOptions(
            joint_state=ObsTerm.configure(func=func, params=params),
        )
        return groups

    @classmethod
    def action_options(
        cls,
        arm_entity_name: str = "robot",
        arm_dofs_name: list[str] | None = None,
        gripper_entity_name: str | None = None,
        gripper_dof_name: str = "left_driver_joint",
        gripper_close_pos: float = 0.8,
        arm_controller_kind: str = "velocity",
        **_,
    ) -> dict[str, "ActionTermOptions"]:
        from eden.constants import ReferenceSource
        from eden.managers.terms.actions.joint_actions import (
            ImplicitPDController,
            ImplicitVelocityController,
        )

        if arm_dofs_name is None:
            arm_dofs_name = list(_DROID_ARM_DOFS)

        if arm_controller_kind == "velocity":
            arm_ctrl = ImplicitVelocityController.configure(
                entity_name=arm_entity_name,
                dofs_name=arm_dofs_name,
            )
        elif arm_controller_kind in _INTEGRATE_CONTROLLER_KINDS:
            arm_ctrl = ImplicitPDController.configure(
                entity_name=arm_entity_name,
                dofs_name=arm_dofs_name,
                reference_source=ReferenceSource.ZERO,
            )
        else:
            raise ValueError(
                "DroidSetup.arm_controller_kind must be one of "
                f"{sorted(('velocity', *_INTEGRATE_CONTROLLER_KINDS))}, "
                f"got {arm_controller_kind!r}"
            )

        if gripper_entity_name is not None:
            gripper_ctrl = ImplicitPDController.configure(
                entity_name=gripper_entity_name,
                dofs_name=_gripper_dofs_from_name(gripper_dof_name),
                scale=gripper_close_pos,
                reference_source=ReferenceSource.ZERO,
            )
        else:
            gripper_ctrl = ImplicitPDController.configure(
                entity_name=arm_entity_name,
                dofs_name=[gripper_dof_name],
                scale=gripper_close_pos,
                reference_source=ReferenceSource.ZERO,
            )
        return dict(ee_controller=arm_ctrl, gripper_controller=gripper_ctrl)

    def pack_observations(self, obs: dict) -> dict:
        p = self.policy
        primary_img = _prepare_image(obs["image"], p._image_tools, p.image_size)
        proprio = _to_numpy(obs["proprio"])
        joint_pos = proprio[:7].astype(np.float32)
        gripper_closedness = proprio[7:8].astype(np.float32)

        payload = {
            "observation/exterior_image_1_left": primary_img,
            "observation/joint_position": joint_pos,
            "observation/gripper_position": gripper_closedness,
            "prompt": p.task_description,
        }
        if p.use_wrist_image and "wrist_image" in obs:
            payload["observation/wrist_image_left"] = _prepare_image(
                obs["wrist_image"], p._image_tools, p.image_size
            )
        return payload


# ---------------------------------------------------------------------------
# droid_jointpos
# ---------------------------------------------------------------------------

class DroidJointPositionSetup(DroidSetup):
    """DROID joint-position setup.

    The server receives the same observation payload as :class:`DroidSetup`.
    Its action chunk is interpreted as absolute arm joint-position targets
    after OpenPI's output transforms convert model deltas back to positions.
    """

    def __init__(self, policy: "PiPolicy") -> None:
        SetupBase.__init__(self, policy)
        self.adapter = JointPositionAdapter(
            n_arm=7,
            entity_name=self.entity_name,
            arm_dofs_name=list(self.arm_dofs_name),
            gripper_broadcast_dofs=policy.gripper_n_dofs,
            gripper_threshold=getattr(policy, "droid_gripper_threshold", 0.5),
            gripper_close_value=1.0,
            gripper_open_value=0.0,
            debug_gripper=getattr(policy, "droid_debug_gripper", False),
        )

    @classmethod
    def action_options(
        cls,
        arm_entity_name: str = "robot",
        arm_dofs_name: list[str] | None = None,
        gripper_entity_name: str | None = None,
        gripper_dof_name: str = "left_driver_joint",
        gripper_close_pos: float = 0.8,
        **_,
    ) -> dict[str, "ActionTermOptions"]:
        from eden.constants import ReferenceSource
        from eden.managers.terms.actions.joint_actions import ImplicitPDController

        if arm_dofs_name is None:
            arm_dofs_name = list(_DROID_ARM_DOFS)

        arm_ctrl = ImplicitPDController.configure(
            entity_name=arm_entity_name,
            dofs_name=arm_dofs_name,
            reference_source=ReferenceSource.ZERO,
        )

        if gripper_entity_name is not None:
            gripper_ctrl = ImplicitPDController.configure(
                entity_name=gripper_entity_name,
                dofs_name=_gripper_dofs_from_name(gripper_dof_name),
                scale=gripper_close_pos,
                reference_source=ReferenceSource.ZERO,
            )
        else:
            gripper_ctrl = ImplicitPDController.configure(
                entity_name=arm_entity_name,
                dofs_name=[gripper_dof_name],
                scale=gripper_close_pos,
                reference_source=ReferenceSource.ZERO,
            )
        return dict(ee_controller=arm_ctrl, gripper_controller=gripper_ctrl)


# ---------------------------------------------------------------------------
# aloha
# ---------------------------------------------------------------------------

class AlohaSetup(SetupBase):
    """Aloha bimanual joint-position setup.

    Server actions: ``(T, 14)`` joint position targets (server-side
    ``_encode_actions`` handles joint sign flip and gripper linear↔angular
    conversion, so the client sends / receives values in the robot's native
    convention).

    Images are sent as a CHW dict (``cam_high`` + optional ``cam_left_wrist``).
    The reference checkpoint can also use ``cam_low`` and ``cam_right_wrist``
    — add them here if you have multiple wrist cameras in your env.
    """

    def __init__(self, policy: "PiPolicy") -> None:
        super().__init__(policy)
        self.adapter = BimanualJointPositionAdapter(left_n=7, right_n=7)

    @classmethod
    def observation_options(
        cls,
        camera_name: str = "camera",
        left_entity_name: str = "left_arm",
        left_dofs_name: list[str] | None = None,
        right_entity_name: str = "right_arm",
        right_dofs_name: list[str] | None = None,
        use_wrist_image: bool = False,
        wrist_camera_name: str = "wrist_camera",
        **_,
    ) -> dict[str, "ObservationGroupOptions"]:
        from eden.extensions.policies.pi.custom_terms.observations import pi_bimanual_joint_state
        from eden.managers.terms.observations.camera import rgb_image
        from eden.options.managers.observations import ObservationGroupOptions
        from eden.terms import ObsTerm

        if left_dofs_name is None:
            left_dofs_name = list(_ALOHA_LEFT_DOFS)
        if right_dofs_name is None:
            right_dofs_name = list(_ALOHA_RIGHT_DOFS)

        groups: dict = {
            "image": ObservationGroupOptions(
                rgb=ObsTerm.configure(func=rgb_image, params={"camera_name": camera_name}),
            ),
            "proprio": ObservationGroupOptions(
                joint_state=ObsTerm.configure(
                    func=pi_bimanual_joint_state,
                    params={
                        "left_entity_name": left_entity_name,
                        "left_dofs_name": left_dofs_name,
                        "right_entity_name": right_entity_name,
                        "right_dofs_name": right_dofs_name,
                    },
                ),
            ),
        }
        if use_wrist_image:
            groups["wrist_image"] = ObservationGroupOptions(
                rgb=ObsTerm.configure(func=rgb_image, params={"camera_name": wrist_camera_name}),
            )
        return groups

    @classmethod
    def action_options(
        cls,
        left_entity_name: str = "left_arm",
        left_dofs_name: list[str] | None = None,
        right_entity_name: str = "right_arm",
        right_dofs_name: list[str] | None = None,
        **_,
    ) -> dict[str, "ActionTermOptions"]:
        from eden.constants import ReferenceSource
        from eden.managers.terms.actions.joint_actions import ImplicitPDController

        if left_dofs_name is None:
            left_dofs_name = list(_ALOHA_LEFT_DOFS)
        if right_dofs_name is None:
            right_dofs_name = list(_ALOHA_RIGHT_DOFS)

        return dict(
            left_arm_controller=ImplicitPDController.configure(
                entity_name=left_entity_name,
                dofs_name=left_dofs_name,
                reference_source=ReferenceSource.ZERO,
            ),
            right_arm_controller=ImplicitPDController.configure(
                entity_name=right_entity_name,
                dofs_name=right_dofs_name,
                reference_source=ReferenceSource.ZERO,
            ),
        )

    def pack_observations(self, obs: dict) -> dict:
        p = self.policy
        base_img = _prepare_image(obs["image"], p._image_tools, p.image_size)
        images: dict[str, np.ndarray] = {"cam_high": base_img.transpose(2, 0, 1)}  # CHW

        if p.use_wrist_image and "wrist_image" in obs:
            wrist_img = _prepare_image(obs["wrist_image"], p._image_tools, p.image_size)
            images[p.aloha_left_camera_name] = wrist_img.transpose(2, 0, 1)

        proprio = _to_numpy(obs["proprio"])
        return {"images": images, "state": proprio.astype(np.float32), "prompt": p.task_description}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SETUP_REGISTRY: dict[str, type[SetupBase]] = {
    "widowx_bridge": WidowxBridgeSetup,
    "google_robot": GoogleRobotSetup,
    "libero": LiberoSetup,
    "droid": DroidSetup,
    "droid_jointpos": DroidJointPositionSetup,
    "aloha": AlohaSetup,
}
