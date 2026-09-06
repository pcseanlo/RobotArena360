"""Gr00tPolicy — NVIDIA Isaac-GR00T remote-inference client for Eden.

Talks to ``gr00t.policy.server_client.PolicyServer`` (see
``~/user_data/Isaac-GR00T/gr00t/eval/run_gr00t_server.py``) over the
ZMQ + msgpack-numpy transport that ships with Isaac-GR00T. To avoid
forcing users to install the full ``gr00t`` package, the wire protocol
is reimplemented locally as :class:`_Gr00tZmqClient`. Only ``zmq`` and
``msgpack_numpy`` are required.

Endpoints used:

  * ``get_action({"observation": ..., "options": None})`` ->
    ``[action_dict, info]`` where ``action_dict`` carries one
    ``(B, T, 1)`` array per scalar action key (e.g. ``x``, ``y``, ...).
  * ``reset({"options": None})``
  * ``ping`` / ``kill``

Per-embodiment serialization (state layout, image keys, action concatenation
order, controller wiring) is delegated to a :class:`SetupBase` subclass
selected by ``policy_setup``. See :mod:`eden.extensions.policies.gr00t.setups`.

Currently supported setups
--------------------------
``simpler_env_widowx``
    SimplerEnv WidowX/Bridge — 7-D EE-delta + binarized gripper, mirroring
    :class:`PiPolicy.widowx_bridge`.
``oxe_droid_relative_eef_relative_joint``
    OXE-DROID — 7 arm joint deltas (integrated client-side) + absolute
    gripper position; eef_9d action stream is ignored on output (state-only).
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import collections

import numpy as np
import torch

from eden.extensions.policies.base import PolicyBase
from eden.extensions.policies.gr00t.setups import SETUP_REGISTRY

if TYPE_CHECKING:
    from eden.envs.base import EnvBase
    from eden.options.extensions.policies import PolicyOptions
    from eden.options.managers.actions import ActionTermOptions
    from eden.options.managers.observations import ObservationGroupOptions


class _Gr00tZmqClient:
    """Minimal ZMQ + msgpack-numpy client for ``gr00t.policy.server_client.PolicyServer``.

    Mirrors only the request/response shape we need (``get_action``, ``reset``,
    ``ping``). Avoids importing the ``gr00t`` package so users do not have to
    install Isaac-GR00T just to run inference against the server.
    """

    def __init__(
        self,
        host: str,
        port: int,
        timeout_ms: int = 60000,
        api_token: str | None = None,
    ) -> None:
        import zmq

        self._zmq = zmq
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.api_token = api_token
        self._context = zmq.Context.instance()
        self._init_socket()

    def _init_socket(self) -> None:
        self._socket = self._context.socket(self._zmq.REQ)
        self._socket.setsockopt(self._zmq.RCVTIMEO, self.timeout_ms)
        self._socket.setsockopt(self._zmq.SNDTIMEO, self.timeout_ms)
        self._socket.connect(f"tcp://{self.host}:{self.port}")

    @staticmethod
    def _packb(data: dict) -> bytes:
        import msgpack_numpy as mnp

        return mnp.packb(data)

    @staticmethod
    def _unpackb(data: bytes):
        import msgpack_numpy as mnp

        return mnp.unpackb(data, raw=False)

    def call_endpoint(self, endpoint: str, data: dict | None, requires_input: bool = True):
        request: dict = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        if self.api_token:
            request["api_token"] = self.api_token
        try:
            self._socket.send(self._packb(request))
            message = self._socket.recv()
        except self._zmq.error.Again:
            # REQ socket is wedged after timeout — recreate it before re-raising.
            self._socket.close(linger=0)
            self._init_socket()
            raise
        response = self._unpackb(message)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GR00T server error: {response['error']}")
        return response

    def get_action(self, observation: dict, options: dict | None = None):
        response = self.call_endpoint(
            "get_action", {"observation": observation, "options": options}
        )
        # Server returns [action_dict, info_dict]; msgpack decodes to a list.
        return tuple(response)

    def reset(self, options: dict | None = None) -> dict:
        return self.call_endpoint("reset", {"options": options})

    def ping(self) -> bool:
        try:
            self.call_endpoint("ping", None, requires_input=False)
            return True
        except self._zmq.error.ZMQError:
            return False


class Gr00tPolicy(PolicyBase):
    """NVIDIA Isaac-GR00T remote-inference client.

    All class attributes are configurable via :meth:`Gr00tPolicy.configure`.
    """

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    host: str = "localhost"
    port: int = 5555
    timeout_ms: int = 60000
    api_token: str | None = None

    # ------------------------------------------------------------------
    # Setup selection
    # ------------------------------------------------------------------

    policy_setup: str = "simpler_env_widowx"
    # Used by setups (e.g. OxeDroidSetup) that need to read entity DOFs at
    # action-decode time.
    entity_name: str = "robot"
    gripper_n_dofs: int = 2

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    task_description: str = "pick up the object"
    # Optional overrides; leave as None to use the setup's defaults.
    pred_action_horizon: int | None = None
    exec_horizon: int | None = None

    # ------------------------------------------------------------------
    # Image preprocessing
    # ------------------------------------------------------------------

    # Set to None to let the selected setup pick its training-time default
    # (e.g. WidowxSimplerSetup uses (256, 256) to match the reference
    # SimplerEnv eval). Set explicitly to override per-instance.
    image_size: tuple[int, int] | None = None

    # ------------------------------------------------------------------
    # Camera names
    # ------------------------------------------------------------------

    primary_camera_name: str = "camera"
    use_wrist_image: bool = False
    wrist_camera_name: str = "wrist_camera"

    # ------------------------------------------------------------------
    # Video horizon overrides (consumed by setups whose default differs
    # from the running server's modality config — e.g. OxeDroidSetup).
    # ------------------------------------------------------------------

    # None means "use the selected setup's modality default". Override only
    # when the running GR00T server was launched with a custom modality config.
    video_horizon: int | None = None
    video_stride: int = 15

    # OxeDroidSetup gripper-hysteresis thresholds on the server's closedness
    # output [0, 1]. 0.5/0.5 = simple binarize (upstream behaviour). Use e.g.
    # open=0.4 / close=0.6 to suppress fast open/close chatter when closedness
    # oscillates around 0.5.
    gripper_open_threshold: float = 0.4
    gripper_close_threshold: float = 0.6
    # ``official-per-action`` matches NVIDIA's DROID client: preserve each
    # predicted gripper value until action decode, then binarize at 0.5.
    # ``stabilized-chunk`` applies Eden's chunk-mean hysteresis and optional
    # post-transition hold.
    gripper_binarization_mode: str = "stabilized-chunk"
    # Minimum number of newly decoded action chunks to hold a gripper state
    # after an open/close transition. 0 disables this extra sticky behavior.
    gripper_hold_steps: int = 0
    debug_gripper: bool = False

    # ------------------------------------------------------------------

    def __init__(self, env: EnvBase, options: "PolicyOptions") -> None:
        super().__init__(env, options)

        if self.policy_setup not in SETUP_REGISTRY:
            raise ValueError(
                f"Gr00tPolicy.policy_setup must be one of {set(SETUP_REGISTRY)}, "
                f"got {self.policy_setup!r}"
            )
        if env.num_envs != 1:
            raise ValueError(
                f"Gr00tPolicy currently supports num_envs=1 only (got {env.num_envs})."
            )

        self._setup = SETUP_REGISTRY[self.policy_setup](self)
        # Resolve image_size: instance override > setup default.
        if self.image_size is None:
            self.image_size = self._setup.default_image_size
        # Resolve horizons: instance overrides > setup default.
        self._pred_action_horizon = (
            self.pred_action_horizon
            if self.pred_action_horizon is not None
            else self._setup.pred_action_horizon
        )
        self._exec_horizon = (
            self.exec_horizon if self.exec_horizon is not None else self._setup.exec_horizon
        )
        if self._exec_horizon > self._pred_action_horizon:
            raise ValueError(
                f"exec_horizon ({self._exec_horizon}) must be <= "
                f"pred_action_horizon ({self._pred_action_horizon})"
            )

        # Inline ZMQ client — only `zmq` and `msgpack_numpy` are required at
        # runtime, not the full Isaac-GR00T package.
        self._client = _Gr00tZmqClient(
            host=self.host,
            port=self.port,
            timeout_ms=self.timeout_ms,
            api_token=self.api_token,
        )

        self._action_plan: collections.deque[np.ndarray] = collections.deque()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def set_task(self, task_description: str) -> None:
        """Update the language prompt and clear the action queue."""
        self.task_description = task_description
        self._action_plan.clear()
        self._setup.reset()

    def reset_server(self) -> None:
        """Reset the policy server and clear local plan + setup state."""
        self._action_plan.clear()
        self._setup.reset()
        # PolicyClient.reset returns a dict; we discard it.
        self._client.reset(options=None)

    # ------------------------------------------------------------------
    # Env wiring — delegates to the selected setup
    # ------------------------------------------------------------------

    @classmethod
    def observation_options(
        cls, policy_setup: str = "simpler_env_widowx", **kwargs
    ) -> dict[str, "ObservationGroupOptions"]:
        if policy_setup not in SETUP_REGISTRY:
            raise ValueError(f"Unknown policy_setup: {policy_setup!r}")
        return SETUP_REGISTRY[policy_setup].observation_options(**kwargs)

    @classmethod
    def action_options(
        cls, policy_setup: str = "simpler_env_widowx", **kwargs
    ) -> dict[str, "ActionTermOptions"]:
        if policy_setup not in SETUP_REGISTRY:
            raise ValueError(f"Unknown policy_setup: {policy_setup!r}")
        return SETUP_REGISTRY[policy_setup].action_options(**kwargs)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def step(
        self, obs: dict[str, torch.Tensor | dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        """Query the GR00T server when the action queue is empty, then execute."""
        if not self._action_plan:
            payload = self._setup.pack_observations(obs)
            action_dict, _info = self._client.get_action(payload, options=None)
            chunk = self._setup.concat_action_chunk(action_dict)  # (T, D)
            take = min(self._exec_horizon, self._pred_action_horizon, chunk.shape[0])
            for row in chunk[:take]:
                self._action_plan.append(row)

        return self._setup.unpack_actions(self._action_plan.popleft())
