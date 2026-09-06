"""PiPolicy — OpenPI (pi0 / pi0-FAST) remote inference client for Eden.

``PiPolicy`` is a thin WebSocket client that:

1. Creates a :class:`~openpi_client.websocket_client_policy.WebsocketClientPolicy`
   connection on startup.
2. Maintains an action-chunk queue so the server is only queried every
   ``exec_horizon`` steps (open-loop execution in between).
3. Delegates all setup-specific logic (obs packing, action unpacking, env
   wiring) to a :class:`~eden.extensions.policies.pi.setups.SetupBase`
   subclass selected by ``policy_setup``.

Supported ``policy_setup`` values
----------------------------------
widowx_bridge
    EE-delta (7-D).  8-D state ``[xyz, rpy, pad, gripper_openness]``.
    Image keys ``observation/image`` + optional ``observation/wrist_image``.

google_robot
    EE-delta (7-D).  8-D state ``[xyz, quat_xyzw, gripper_closedness]``.
    Sticky-gripper state machine in :class:`~.setups.GoogleRobotSetup`.

libero
    EE-delta (7-D).  8-D state ``[xyz, axis_angle, gripper_qpos]``.
    Matches the state format in ``~/user_data/openpi/examples/libero/main.py``.

droid
    Joint-velocity (8-D: 7 arm velocities + 1 gripper).  ImplicitVelocityController
    by default, with position-integration fallback modes.
    Image keys ``observation/exterior_image_1_left`` + optional wrist.

droid_jointpos
    Joint-position (8-D: 7 absolute arm targets + 1 gripper).  ImplicitPDController
    with zero reference.  Same observation payload as ``droid``.

aloha
    Bimanual joint-position (14-D).  Two ImplicitPDControllers.
    Images sent as a CHW dict (``cam_high``, ``cam_left_wrist``, …).

See :mod:`eden.extensions.policies.pi.setups` for the per-setup details.
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import collections

import numpy as np
import torch

from eden.extensions.policies.base import PolicyBase
from eden.extensions.policies.pi.setups import SETUP_REGISTRY

if TYPE_CHECKING:
    from eden.envs.base import EnvBase
    from eden.options.extensions.policies import PolicyOptions
    from eden.options.managers.actions import ActionTermOptions
    from eden.options.managers.observations import ObservationGroupOptions


class PiPolicy(PolicyBase):
    """OpenPI (pi0 / pi0-FAST) remote inference client.

    All class attributes are configurable via ``PiPolicy.configure(...)``.
    """

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------


    host: str = "localhost"
    port: int = 8000
    api_key: str | None = None
    # Set to None to disable WebSocket keepalive pings (recommended for
    # slow first-step JIT compilation that would otherwise time out).
    ws_ping_timeout: float | None = None

    # ------------------------------------------------------------------
    # Setup selection
    # ------------------------------------------------------------------

    policy_setup: str = "widowx_bridge"

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    task_description: str = "pick up the object"
    pred_action_horizon: int = 5
    exec_horizon: int = 4
    # Optional test-time smoothing for overlapping action chunks. Zero keeps
    # the stock OpenPI execution path bit-for-bit unchanged. When enabled, the
    # unused tail of the previous prediction is linearly ensembled into the
    # beginning of the next chunk.
    chunk_temporal_ensemble_steps: int = 0
    chunk_temporal_ensemble_dims: int | None = None

    # ------------------------------------------------------------------
    # Image preprocessing
    # ------------------------------------------------------------------

    image_size: tuple[int, int] = (224, 224)

    # ------------------------------------------------------------------
    # Camera names
    # ------------------------------------------------------------------

    primary_camera_name: str = "camera"
    use_wrist_image: bool = False
    wrist_camera_name: str = "wrist_camera"
    # Aloha-specific wrist camera key sent inside the images dict
    aloha_left_camera_name: str = "cam_left_wrist"

    # ------------------------------------------------------------------
    # DROID-specific
    # ------------------------------------------------------------------

    gripper_n_dofs: int = 2
    droid_arm_controller_kind: str = "velocity"
    # OpenPI returns DROID actions after output unnormalization.  For stock
    # checkpoints those values are already in the robot-side action units, so
    # the official-aligned conversion is pass-through (1.0).  Keep the older
    # ``droid_max_velocity`` knob as a compatibility alias for callers that
    # still override it explicitly.
    # A scalar scales every arm joint; a 7-sequence scales per joint, which is
    # how a simulator's velocity-tracking gain is corrected toward the real
    # DROID controller's measured (sub-unity) tracking.
    droid_action_scale: float | list[float] | tuple[float, ...] = 1.0
    droid_max_velocity: float | None = None
    droid_velocity_clip: float = 1.0
    # Physical period of each DROID action. Integration fallbacks need this
    # value instead of the faster environment control timestep.
    droid_action_period_s: float | None = None
    # Optional first-order lag on the commanded joint velocity, modelling the
    # real DROID controller's bandwidth (~210-320 ms) that Genesis's velocity
    # actuator (~11-48 ms) lacks. Velocity path only; None = no-op.
    # ``droid_velocity_lag_dt`` is the policy action period in seconds.
    droid_velocity_lag: dict | None = None
    droid_velocity_compensation: dict | None = None
    droid_velocity_lag_dt: float | None = None
    droid_gripper_threshold: float = 0.5
    droid_debug_gripper: bool = False

    # ------------------------------------------------------------------

    def __init__(self, env: EnvBase, options: PolicyOptions) -> None:
        super().__init__(env, options)

        if self.policy_setup not in SETUP_REGISTRY:
            raise ValueError(
                f"PiPolicy.policy_setup must be one of {set(SETUP_REGISTRY)}, "
                f"got {self.policy_setup!r}"
            )
        if self.exec_horizon > self.pred_action_horizon:
            raise ValueError(
                f"exec_horizon ({self.exec_horizon}) must be <= "
                f"pred_action_horizon ({self.pred_action_horizon})"
            )
        if self.chunk_temporal_ensemble_steps < 0:
            raise ValueError("chunk_temporal_ensemble_steps must be non-negative")
        available_overlap = self.pred_action_horizon - self.exec_horizon
        if self.chunk_temporal_ensemble_steps > available_overlap:
            raise ValueError(
                "chunk_temporal_ensemble_steps "
                f"({self.chunk_temporal_ensemble_steps}) exceeds the unused "
                f"prediction tail ({available_overlap})"
            )
        if (
            self.chunk_temporal_ensemble_dims is not None
            and self.chunk_temporal_ensemble_dims <= 0
        ):
            raise ValueError("chunk_temporal_ensemble_dims must be positive or None")

        # Lazy import so that loading the policies module does not fail in
        # environments where openpi_client is not installed.
        from openpi_client import websocket_client_policy, image_tools

        self._image_tools = image_tools
        self._client = websocket_client_policy.WebsocketClientPolicy(
            host=self.host,
            port=self.port,
            api_key=self.api_key,
            ping_timeout=self.ws_ping_timeout,
        )

        self._action_plan: collections.deque[np.ndarray] = collections.deque()
        self._previous_unused_tail: np.ndarray | None = None
        self.last_prediction_chunk_length = 0
        self.last_temporal_ensemble_steps = 0
        self._setup = SETUP_REGISTRY[self.policy_setup](self)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def set_task(self, task_description: str) -> None:
        """Update the language prompt and clear the action queue."""
        self.task_description = task_description
        self._action_plan.clear()
        self._previous_unused_tail = None
        self.last_prediction_chunk_length = 0
        self.last_temporal_ensemble_steps = 0
        self._setup.reset()

    def reset_server(self) -> None:
        """Clear the action queue and any setup-level per-episode state."""
        self._action_plan.clear()
        self._previous_unused_tail = None
        self.last_prediction_chunk_length = 0
        self.last_temporal_ensemble_steps = 0
        self._setup.reset()

    # ------------------------------------------------------------------
    # Env wiring — delegates to the selected setup
    # ------------------------------------------------------------------

    @classmethod
    def observation_options(cls, policy_setup: str = "widowx_bridge", **kwargs) -> dict[str, ObservationGroupOptions]:
        """Return observation group options for the given ``policy_setup``."""
        if policy_setup not in SETUP_REGISTRY:
            raise ValueError(f"Unknown policy_setup: {policy_setup!r}")
        return SETUP_REGISTRY[policy_setup].observation_options(**kwargs)

    @classmethod
    def action_options(cls, policy_setup: str = "widowx_bridge", **kwargs) -> dict[str, ActionTermOptions]:
        """Return action term options for the given ``policy_setup``."""
        if policy_setup not in SETUP_REGISTRY:
            raise ValueError(f"Unknown policy_setup: {policy_setup!r}")
        return SETUP_REGISTRY[policy_setup].action_options(**kwargs)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def step(
        self, obs: dict[str, torch.Tensor | dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        """Query the policy server if the action queue is empty, then execute."""
        if not self._action_plan:
            payload = self._setup.pack_observations(obs)
            response = self._client.infer(payload)
            action_chunk = np.asarray(response["actions"], dtype=np.float32)
            if action_chunk.ndim == 1:
                action_chunk = action_chunk[np.newaxis, :]
            self.last_prediction_chunk_length = int(action_chunk.shape[0])

            if action_chunk.shape[0] < self.pred_action_horizon:
                raise RuntimeError(
                    f"Policy server returned {action_chunk.shape[0]} actions "
                    f"but pred_action_horizon={self.pred_action_horizon}. "
                    "The prediction chunk is truncated — check the server's "
                    "action_horizon before open-loop execution."
                )
            take = min(self.exec_horizon, self.pred_action_horizon, action_chunk.shape[0])
            raw_action_chunk = action_chunk
            previous_tail = getattr(self, "_previous_unused_tail", None)
            ensemble_steps = int(self.chunk_temporal_ensemble_steps)
            self.last_temporal_ensemble_steps = 0
            if ensemble_steps > 0 and previous_tail is not None:
                overlap = min(ensemble_steps, previous_tail.shape[0], take)
                dims = (
                    action_chunk.shape[1]
                    if self.chunk_temporal_ensemble_dims is None
                    else min(self.chunk_temporal_ensemble_dims, action_chunk.shape[1])
                )
                if overlap > 0:
                    action_chunk = action_chunk.copy()
                    # For K steps, old-plan weights are K/(K+1), ..., 1/(K+1).
                    # The new observation-conditioned prediction therefore
                    # takes over smoothly and completely after K actions.
                    old_weights = (
                        np.arange(overlap, 0, -1, dtype=np.float32)
                        / float(ensemble_steps + 1)
                    )
                    action_chunk[:overlap, :dims] = (
                        old_weights[:, None] * previous_tail[:overlap, :dims]
                        + (1.0 - old_weights[:, None]) * action_chunk[:overlap, :dims]
                    )
                    self.last_temporal_ensemble_steps = overlap
            self._previous_unused_tail = raw_action_chunk[take:].copy()
            self._action_plan.extend(action_chunk[:take])

        return self._setup.unpack_actions(self._action_plan.popleft())
