"""
Evaluate a VLA policy on a WorldLabs scene using the pose result produced by
world_lab_pose_optimization.py.

Scene assembly mirrors world_lab_test_vla.py (Gaussian-splat background +
collision mesh + RobotArena objects + WidowX250 robot + external/wrist
cameras), but the argument layout follows world_lab_pose_optimization.py:
camera/assets paths are derived from --scene_name + --scene_type +
--scene_assets_dir when not explicitly provided.

Usage:
  python robotarena360/evaluator.py \\
      --scene_name      scene10 \\
      --scene_type      bridge \\
      --scene_assets_dir /home/pangchil/user_data/RobotArena/data/data \\
      --robotarena_root /home/pangchil/user_data/RobotArena/data/data \\
      --model           open_pi_zero \\
      --max_steps       60 \\
      --rec
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import deque
from contextlib import contextmanager
from argparse import ArgumentParser, ArgumentTypeError
from dataclasses import dataclass, replace

import numpy as np
import genesis as gs
import torch
from scipy.spatial.transform import Rotation as ScipyRotation

from robotarena360.control.pi_droid_control import (  # noqa: F401  (re-exported for existing callers)
    DROID_MEASURED_TRACKING_GAIN,
    DROID_MEASURED_VELOCITY_LAG,
    FRANKA_ARM_DOFS,
    FRANKA_ARM_GAIN_PROFILES,
    FrankaArmGainProfile,
    N_DROID_ARM_JOINTS,
)

import eden as en
from eden.envs.splat import SplatRLEnvBase
from eden.utils.configs import EdenNyxSplatConfig, EdenSplatRLConfig
from eden.options.camera import CameraOptions, CamerasOptions
from eden.options.entities import EntityOptions, PlaneOptions
from eden.options.splat import PCDOptions
from eden.options.materials import RigidMaterialOptions
from eden.options.surfaces import (
    BSDFSurfaceOptions,
    EmissionSurfaceOptions,
    GlassSurfaceOptions,
)
from eden.options.managers.actions import ActionManagerOptions
from eden.options.managers.observations import ObservationManagerOptions
from eden.extensions.policies.base import PolicyBase
from eden.extensions.policies.pi.policy import PiPolicy
from eden.extensions.policies.pi.setups import (
    DROID_CONTROL_PERIOD_S,
    DroidJointPositionSetup,
    DroidSetup,
)
from eden.extensions.policies.molmoact2.policy import MolmoAct2Policy
from eden.extensions.policies.gr00t.policy import Gr00tPolicy
from eden.extensions.policies.cosmos3.policy import Cosmos3Policy
from eden.extensions.policies.galaxeavla.policy import GalaxeaVlaPolicy
from eden.managers.terms.actions.welding_actions import ParallelJawWelding

from robotarena360.options import CustomSceneOptions, CustomSplatOptions


def _import_optional_adapter(module: str, name: str):
    """``name`` from an Eden policy adapter that public Eden does not ship, or ``None`` without it.

    The open_pi_zero, molmoact and rldx_1 adapters live only on the lab's Eden branches; every other
    policy runs without them, and ``require_policy_adapter`` names the missing one when its model is
    selected. A missing dependency *inside* an adapter that is present still raises.
    """
    import importlib

    try:
        return getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as exc:
        if exc.name is None or not module.startswith(exc.name):
            raise
        return None


OpenPiZeroPolicy = _import_optional_adapter("eden.extensions.policies.open_pi_zero.policy", "OpenPiZeroPolicy")
MolmoActPolicy = _import_optional_adapter("eden.extensions.policies.molmoact.policy", "MolmoActPolicy")
RldxPolicy = _import_optional_adapter("eden.extensions.policies.rldx_1.policy", "RldxPolicy")
RLDX_SETUP_REGISTRY = _import_optional_adapter("eden.extensions.policies.rldx_1.setups", "SETUP_REGISTRY") or {}

from robotarena360.physics.init_collision_guard import (
    BackgroundSupportQuery,
    DEFAULT_GLB_FRONT,
    DEFAULT_GLB_UP,
    align_up_and_front,
    corrected_init_position,
    mesh_world_vertices_and_contact_points,
    resolve_eden_asset_path,
)
from robotarena360.physics.asset_init_randomization import (
    ObjectPlacementSpec,
    RandomizationConfig,
    SAMPLING_MODES,
    apply_poses,
    format_pose_lines,
    load_placement_region,
    load_row_to_count,
    resolve_goal_constraints,
    sample_episode_poses,
    write_episode_record,
)
from robotarena360.physics.collision_mesh_crop import build_reachable_collision_mesh, build_surface_masked_collision_mesh
from robotarena360.physics.object_settle import (
    add_evaluator_arguments as add_object_settle_arguments,
    settle_objects,
    validate_arguments as validate_object_settle_args,
)
from robotarena360.render.nyx_shadow_composite import (
    install_nyx_receiver_shadow_compositor,
    prepare_nyx_receiver_shadow_segmentation_cameras,
    prepare_nyx_shadow_light_camera,
    resolve_nyx_shadow_composite_bg,
)
from robotarena360.control.open_gripper_carry import summarize_open_gripper_carry
from robotarena360.surface.operation_surface_runtime import load_operation_surface_boxes
from robotarena360.options import EvaluationEnvOptions
from robotarena360.physics.physics_stability_diagnostics import summarize_physics_stability
from robotarena360.physics.object_collision_profiles import (
    MeshCollisionQuality,
    ObjectCollisionSelection,
    select_object_collision_profile,
    write_collision_profile_manifest,
)
from robotarena360.render.nyx_visual_calibration import (
    add_evaluator_arguments as add_nyx_visual_calibration_arguments,
    calibration_enabled as nyx_visual_calibration_enabled,
    capture_fixed_pose as capture_nyx_visual_calibration_pose,
)


# ---------------------------------------------------------------------------
# Pi DROID control profiles / diagnostics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PiDroidProfile:
    """Evaluator-side Pi DROID control contract.

    Eden's DROID setups fix the rest of the contract as the real robot runs it: one action row
    per ``DROID_CONTROL_PERIOD_S`` (1/15 s), arm rows clipped to [-1, 1] and a unit joint
    velocity worth 0.2 rad per row (3 rad/s), so no profile can rescale or re-clip them.
    """

    name: str
    # "velocity" or "velocity_integrate" for policy_setup "droid"; "joint_position"
    # for "droid_jointpos" (an implicit PD fed the server's absolute targets).
    controller: str
    pred_action_horizon: int
    exec_horizon: int
    policy_setup: str = "droid"
    gripper_threshold: float = 0.5
    # Optional first-order lag on the commanded joint velocity, modelling the
    # real DROID controller's bandwidth. Velocity setups only; None = no-op, so
    # every jointpos profile is unaffected. See DROID_MEASURED_VELOCITY_LAG.
    velocity_lag: dict[str, tuple[float, ...]] | None = None
    # Optional fitted H_real/H_sim command filter. Kept off until both transfer
    # functions have been measured with aligned telemetry.
    velocity_compensation: dict[str, tuple[float, ...]] | None = None


PI_DROID_PROFILES: dict[str, PiDroidProfile] = {
    # Matches the stock OpenPI DROID client contract:
    # - policy outputs are already unnormalized,
    # - arm actions are clipped to [-1, 1],
    # - DROID runs at 15 Hz and commonly executes 8 actions open-loop.
    "official_droid": PiDroidProfile(
        name="official_droid",
        controller="velocity",
        pred_action_horizon=15,
        exec_horizon=8,
    ),
    # pi05_droid_jointpos predicts absolute arm joint targets rather than
    # DROID's velocity action convention.
    "official_droid_jointpos": PiDroidProfile(
        name="official_droid_jointpos",
        controller="joint_position",
        pred_action_horizon=15,
        exec_horizon=8,
        policy_setup="droid_jointpos",
    ),
    # pi0_fast_droid_jointpos is trained/configured with a 10-action output
    # chunk. The official DROID client still executes the first 8 actions.
    "pi0_fast_droid_jointpos": PiDroidProfile(
        name="pi0_fast_droid_jointpos",
        controller="joint_position",
        pred_action_horizon=10,
        exec_horizon=8,
        policy_setup="droid_jointpos",
    ),
    # Calibrated variant of official_droid. The one deliberate difference is the
    # velocity lag: Genesis's velocity actuator responds ~10x faster (tau
    # ~11-48 ms) than the real DROID controller (~210-320 ms) that pi05 was
    # trained against, so sim executes each action chunk far more aggressively
    # than the training data. DC gains already agree (~0.99 sim vs ~0.94 real),
    # so the lag alone is added.
    #
    # exec_horizon matches official_droid (8) so the lag is the only variable
    # under test; the previous exec_horizon=4 is a separate experiment.
    "sim_tuned_droid": PiDroidProfile(
        name="sim_tuned_droid",
        controller="velocity",
        pred_action_horizon=15,
        exec_horizon=8,
        velocity_lag=DROID_MEASURED_VELOCITY_LAG,
    ),
}


@dataclass
class PolicyActionClock:
    """Schedule policy actions independently from the environment control clock."""

    action_period_s: float
    control_dt_s: float
    control_step: int = 0
    action_index: int = 0
    next_action_time_s: float = 0.0
    # Settle-gated (plant-paced) mode: the ideal ``action_index * period`` grid
    # is shifted by the cumulative time the settle gate held actions past the
    # tick at which they first became due, so a delayed consume neither leaves
    # a backlog of past-due actions (which would fire on consecutive ticks) nor
    # changes the cadence when the gate never fires. Off by default; the
    # default branch below is unchanged.
    settle_mode: bool = False
    settle_slip_s: float = 0.0

    def __post_init__(self) -> None:
        if self.action_period_s <= 0.0:
            raise ValueError("action_period_s must be positive")
        if self.control_dt_s <= 0.0:
            raise ValueError("control_dt_s must be positive")

    @property
    def control_time_s(self) -> float:
        return self.control_step * self.control_dt_s

    @property
    def action_due(self) -> bool:
        return self.control_time_s + 1e-12 >= self.next_action_time_s

    def consume_action(self) -> dict[str, float | int]:
        if not self.action_due:
            raise RuntimeError("policy action consumed before its scheduled time")
        metadata: dict[str, float | int] = {
            "action_index": self.action_index,
            "scheduled_time_s": self.next_action_time_s,
            "actual_time_s": self.control_time_s,
        }
        if self.settle_mode:
            # Wait attributable to the gate: time since the first control tick
            # at which this action was already due (grid remainder excluded).
            first_due_tick = math.ceil(self.next_action_time_s / self.control_dt_s - 1e-9)
            gate_wait_s = self.control_time_s - first_due_tick * self.control_dt_s
            self.settle_slip_s += max(0.0, gate_wait_s)
            metadata["settle_slip_s"] = self.settle_slip_s
        self.action_index += 1
        if self.settle_mode:
            self.next_action_time_s = (
                self.action_index * self.action_period_s + self.settle_slip_s
            )
        else:
            self.next_action_time_s = self.action_index * self.action_period_s
        return metadata

    def advance(self) -> None:
        self.control_step += 1


def score_recorded_episode(
    recorder: "SimulationStatsRecorder",
    *,
    scene_name: str,
    policy_tag: str,
    run_stamp: str,
    episode_index: int,
    assets_root: str | None,
    rubric_tag: str,
) -> tuple[dict | None, str | None]:
    """Score the episode the recorder holds, without touching the disk.

    Returns ``(record, error)``: ``record`` is the JSON-ready summary from
    :func:`robotarena360.scoring.result_record` (``None`` when the scene has no task spec or
    its metadata cannot be bound), ``error`` a one-line explanation in that case.
    """
    from robotarena360 import scoring

    ident = scoring.EpisodeId(
        scene=scene_name, policy=policy_tag, run=run_stamp, episode=f"ep{episode_index:02d}"
    )
    try:
        episode = scoring.Episode.from_arrays(recorder.arrays(), ident)
        task = scoring.load_task(scene_name)
        result = scoring.score_episode(episode, assets_root=assets_root)
    except scoring.TaskNotFound as exc:
        return None, f"no task spec: {exc}"
    except scoring.SceneMetaError as exc:
        return None, f"scene metadata: {exc}"
    instruction = getattr(task, "instruction", None) or task.variants[0].instruction
    return scoring.result_record(result, instruction=instruction, rubric_tag=rubric_tag), None


def save_settle_stats(output_path: str, settle_log: dict[str, list], settle_gate, args) -> None:
    """Sidecar NPZ for --settle-gate runs; the standard sim_stats NPZ is untouched."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(
        output_path,
        step=np.asarray(settle_log["step"], dtype=np.int32),
        action_index=np.asarray(settle_log["action_index"], dtype=np.int32),
        gate_active=np.asarray(settle_log["gate_active"], dtype=bool),
        wait_steps=np.asarray(settle_log["wait_steps"], dtype=np.int32),
        tracking_error_rad=np.asarray(settle_log["tracking_error_rad"], dtype=np.float32),
        consumed=np.asarray(settle_log["consumed"], dtype=bool),
        consumed_wait_steps=np.asarray(settle_log["consumed_wait_steps"], dtype=np.int32),
        threshold_rad=np.float32(args.settle_gate_threshold_rad),
        max_wait_steps=np.int32(args.settle_gate_max_wait_steps),
        total_wait_steps=np.int32(settle_gate.total_wait_steps),
        timeouts=np.int32(settle_gate.timeouts),
    )


class ActionDeadlineRenderGate:
    """Cache a camera's final RGB output between policy-action deadlines.

    ``env.step()`` still computes all non-image observations at the 50 Hz
    controller cadence.  Image observation terms pass through this gate and
    receive the most recent action-deadline frame without invoking Nyx again.
    Requesting a fresh frame makes exactly the next ``render_rgb`` call render;
    subsequent calls in the same observation computation reuse that result.
    """

    def __init__(self, camera) -> None:
        self.camera = camera
        self._render_rgb = camera.render_rgb
        self._cached_rgb = None
        self._fresh_requested = True
        self.fresh_render_count = 0
        self.cache_hit_count = 0

    @property
    def fresh_requested(self) -> bool:
        return self._fresh_requested

    def install(self) -> None:
        self.camera.render_rgb = self.render_rgb

    def invalidate(self) -> None:
        self._cached_rgb = None
        self._fresh_requested = True

    def request_fresh(self) -> None:
        self._fresh_requested = True

    def render_rgb(self):
        if self._cached_rgb is None or self._fresh_requested:
            self._cached_rgb = self._render_rgb()
            self._fresh_requested = False
            self.fresh_render_count += 1
        else:
            self.cache_hit_count += 1
        return self._cached_rgb


def refresh_action_deadline_observation(env, render_gates: dict[str, ActionDeadlineRenderGate]):
    """Return a current observation with one fresh frame from every camera."""
    for gate in render_gates.values():
        gate.request_fresh()
    obs = env.observation_manager.compute(update_history=False)
    # A camera may be recording even when the selected policy does not consume
    # it (for example, a diagnostic wrist view). Render it at the same deadline
    # so the two videos remain frame-aligned.
    for gate in render_gates.values():
        if gate.fresh_requested:
            gate.render_rgb()
    return obs


def _rgb_to_uint8_numpy(rgb) -> np.ndarray:
    if not isinstance(rgb, np.ndarray):
        rgb = rgb.cpu().numpy() if hasattr(rgb, "cpu") else np.asarray(rgb)
    if rgb.ndim == 4:
        rgb = rgb[0]
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(rgb.max()) <= 1.0 else 1.0
        rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
    return rgb[..., :3]


def compose_cosmos3_concat_view(wrist: np.ndarray, exterior_1: np.ndarray, exterior_2: np.ndarray) -> np.ndarray:
    """Replicate the RoboLab server's concat view: wrist (top) + two half-size exteriors."""
    # Eden's bit-exact ports of openpi_client.image_tools (pinned by Eden's tests/utils/test_image.py).
    from eden.utils.image import convert_to_uint8, resize_with_pad

    h, w = 360, 640
    wrist = convert_to_uint8(resize_with_pad(wrist, h, w))
    exterior_1 = convert_to_uint8(resize_with_pad(exterior_1, h, w))
    exterior_2 = convert_to_uint8(resize_with_pad(exterior_2, h, w))
    half_h, half_w = h // 2, w // 2
    left = resize_with_pad(exterior_1, half_h, half_w)
    right = resize_with_pad(exterior_2, half_h, half_w)
    return np.concatenate([wrist, np.concatenate([left, right], axis=1)], axis=0)


def write_camera_previews(
    env,
    *,
    out_dir: str,
    camera_names: list[str],
    cosmos3_concat: bool,
    cosmos3_secondary_camera: str | None,
) -> None:
    """Reset once, dump one PNG per camera (and the cosmos3 concat) into ``out_dir``."""
    import imageio.v3 as iio

    os.makedirs(out_dir, exist_ok=True)
    env.reset()
    frames: dict[str, np.ndarray] = {}
    for camera_name in camera_names:
        rgb = _rgb_to_uint8_numpy(env.cameras[camera_name].render_rgb())
        frames[camera_name] = rgb
        path = os.path.join(out_dir, f"{camera_name}.png")
        iio.imwrite(path, rgb)
        print(f"[preview] {camera_name}: {rgb.shape[1]}x{rgb.shape[0]} -> {path}")
    if cosmos3_concat:
        concat = compose_cosmos3_concat_view(
            frames["wrist_camera"],
            frames["camera"],
            frames[cosmos3_secondary_camera] if cosmos3_secondary_camera else frames["camera"],
        )
        path = os.path.join(out_dir, "cosmos3_concat_540x640.png")
        iio.imwrite(path, concat)
        print(f"[preview] cosmos3 concat: {concat.shape[1]}x{concat.shape[0]} -> {path}")


def temporal_history_weight_for_cadence(
    weight: float,
    *,
    source_period_s: float,
    target_period_s: float,
) -> float:
    """Preserve a temporal filter's physical-time decay across render rates."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("temporal history weight must be in [0, 1]")
    if source_period_s <= 0.0 or target_period_s <= 0.0:
        raise ValueError("render periods must be positive")
    return float(weight ** (target_period_s / source_period_s))


def clone_action_dict(action: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone tensors so held commands and receiver FIFO entries cannot alias."""
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in action.items()
    }


def resolve_pi_droid_profile(args) -> PiDroidProfile:
    """Return the selected DROID profile with optional explicit experiment overrides."""
    profile = PI_DROID_PROFILES[args.pi_droid_profile]
    overrides = {}
    if args.pi_droid_controller is not None:
        overrides["controller"] = args.pi_droid_controller
    if args.pi_droid_velocity_lag is not None:
        overrides["velocity_lag"] = (
            DROID_MEASURED_VELOCITY_LAG if args.pi_droid_velocity_lag == "measured" else None
        )
    if args.pi_droid_velocity_compensation is not None:
        overrides["velocity_compensation"] = args.pi_droid_velocity_compensation
    if args.pi_droid_pred_action_horizon is not None:
        overrides["pred_action_horizon"] = args.pi_droid_pred_action_horizon
    if args.pi_droid_exec_horizon is not None:
        overrides["exec_horizon"] = args.pi_droid_exec_horizon
    return replace(profile, **overrides)


class PiDroidDiagnostics:
    """Per-step arm + gripper diagnostics for Pi DROID execution."""

    def __init__(
        self,
        *,
        env: SplatRLEnvBase,
        policy: PolicyBase,
        profile: PiDroidProfile,
        output_path: str | None,
        policy_action_period_s: float | None = None,
    ) -> None:
        self.env = env
        self.policy = policy
        self.profile = profile
        self.policy_action_period_s = float(
            DROID_CONTROL_PERIOD_S
            if policy_action_period_s is None
            else policy_action_period_s
        )
        self.output_path = output_path
        self._fh = open(output_path, "w") if output_path is not None else None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def record(self, step: int) -> None:
        setup = getattr(self.policy, "_setup", None)
        adapter = getattr(setup, "adapter", None)
        snapshot = getattr(adapter, "last_diagnostics", None)
        if adapter is None or snapshot is None:
            return

        # The arm action term the adapter feeds knows its entity and DOFs; Eden's joint adapters no
        # longer carry them (eden#1244 resolves DOFs in bind(env) and dropped the private _dofs_idx).
        arm_term = self.env.action_manager.terms[getattr(adapter, "arm_key", "ee_controller")]
        entity = self.env.entities[arm_term.entity_name]
        dofs_idx = arm_term.dofs_idx_local
        mode = str(snapshot["mode"])
        if mode == "joint_position":
            achieved = (
                entity.get_dofs_pos()[..., dofs_idx][0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            target = np.asarray(
                snapshot.get("target_position", snapshot["raw_arm_action"]),
                dtype=np.float32,
            )
            position_error = target - achieved
            ratio = None
        else:
            achieved = (
                entity.get_dofs_vel()[..., dofs_idx][0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            target = np.asarray(snapshot["target_velocity"], dtype=np.float32)
            ratio = np.divide(
                achieved,
                target,
                out=np.full_like(target, np.nan, dtype=np.float32),
                where=np.abs(target) > 1e-6,
            )
            position_error = None
        record = {
            "step": int(step),
            "profile": self.profile.name,
            "controller": self.profile.controller,
            "env_dt": float(self.env.dt),
            "controller_hz": float(1.0 / self.env.dt),
            "policy_action_period_s": self.policy_action_period_s,
            "policy_action_hz": float(1.0 / self.policy_action_period_s),
            "exec_horizon": int(self.profile.exec_horizon),
            "pred_action_horizon": int(self.profile.pred_action_horizon),
            "open_loop_s": float(
                self.profile.exec_horizon * self.policy_action_period_s
            ),
            "mode": mode,
            "raw_arm_action": np.asarray(snapshot["raw_arm_action"]).tolist(),
        }
        if "clipped_arm_action" in snapshot:
            record["clipped_arm_action"] = np.asarray(snapshot["clipped_arm_action"]).tolist()
        if "action_scale" in snapshot:
            record["action_scale"] = np.asarray(snapshot["action_scale"]).tolist()
        if "prefilter_target_velocity" in snapshot:
            record["prefilter_target_velocity"] = np.asarray(
                snapshot["prefilter_target_velocity"]
            ).tolist()
        record["velocity_lag_enabled"] = bool(
            snapshot.get("velocity_lag_enabled", False)
        )
        record["velocity_compensation_enabled"] = bool(
            snapshot.get("velocity_compensation_enabled", False)
        )
        if mode == "joint_position":
            record.update(
                {
                    "target_position": target.tolist(),
                    "achieved_position": achieved.tolist(),
                    "position_error": position_error.tolist(),
                }
            )
        else:
            record.update(
                {
                    "target_velocity": target.tolist(),
                    "achieved_velocity": achieved.tolist(),
                    "tracking_ratio": [
                        None if not np.isfinite(value) else float(value)
                        for value in ratio
                    ],
                }
            )

        gripper_term = self.env.action_manager.terms.get("gripper_controller")
        if gripper_term is not None:
            gripper_pos = (
                gripper_term.entity.get_dofs_pos(dofs_idx_local=gripper_term.dofs_idx_local)[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            gripper_vel = (
                gripper_term.entity.get_dofs_vel(dofs_idx_local=gripper_term.dofs_idx_local)[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            gripper_target = (
                gripper_term._processed_action[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            gripper_err = gripper_target - gripper_pos
            record.update(
                {
                    "raw_gripper_action": float(snapshot["raw_gripper_action"]),
                    "gripper_threshold": float(snapshot["gripper_threshold"]),
                    "gripper_intent": str(snapshot["gripper_intent"]),
                    "gripper_adapter_command": float(snapshot["gripper_command"]),
                    "gripper_target_position": gripper_target.tolist(),
                    "gripper_actual_position": gripper_pos.tolist(),
                    "gripper_actual_velocity": gripper_vel.tolist(),
                    "gripper_position_error": gripper_err.tolist(),
                }
            )
        weld_term = self.env.action_manager.terms.get("welding_controller")
        if weld_term is not None:
            # ``_WeldingBase.compute`` uses ``squeeze()``, so a single-env
            # rollout stores the command as a 0-D tensor while batched runs
            # keep a 1-D tensor.  Flattening handles both cases uniformly.
            weld_command = bool(weld_term._processed_action.reshape(-1)[0].item())
            weld_active = bool(weld_term._welded.reshape(-1)[0].item())
            record.update(
                {
                    "weld_command": weld_command,
                    "weld_active": weld_active,
                    **read_parallel_jaw_weld_snapshot(weld_term),
                }
            )
        if mode == "joint_position":
            print(
                "[pi droid arm] "
                f"step={step:04d} "
                f"target_pos={np.array2string(target, precision=3, suppress_small=True)} "
                f"achieved_pos={np.array2string(achieved, precision=3, suppress_small=True)} "
                f"err={np.array2string(position_error, precision=3, suppress_small=True)}"
            )
        else:
            print(
                "[pi droid arm] "
                f"step={step:04d} "
                f"target={np.array2string(target, precision=3, suppress_small=True)} "
                f"achieved={np.array2string(achieved, precision=3, suppress_small=True)} "
                f"ratio={np.array2string(ratio, precision=3, suppress_small=True)}"
            )
        if gripper_term is not None:
            print(
                "[pi droid grip] "
                f"step={step:04d} "
                f"raw={record['raw_gripper_action']:.3f} "
                f"intent={record['gripper_intent']} "
                f"target={np.array2string(gripper_target, precision=3, suppress_small=True)} "
                f"actual={np.array2string(gripper_pos, precision=3, suppress_small=True)} "
                f"err={np.array2string(gripper_err, precision=3, suppress_small=True)}"
            )
        if weld_term is not None:
            print(
                "[pi droid weld] "
                f"step={step:04d} "
                f"cmd={record['weld_command']} "
                f"active={record['weld_active']} "
                f"grasping={record['weld_is_grasping']} "
                f"contacts=({record['weld_left_pad_contact_count']},"
                f"{record['weld_right_pad_contact_count']}) "
                f"inward=({record['weld_left_inward_force']:.3f},"
                f"{record['weld_right_inward_force']:.3f}) "
                f"thr={record['weld_grasp_force_threshold']:.3f} "
                f"eligible={record['weld_eligible_link_ids']} "
                f"gripper_links={record['weld_gripper_contact_link_names']}"
            )
        if self._fh is not None:
            self._fh.write(json.dumps(record) + "\n")
            self._fh.flush()


# ---------------------------------------------------------------------------
# Per-step simulator state recording
# ---------------------------------------------------------------------------
def _as_numpy(value, dtype=np.float32) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _first_env_array(value, dtype=np.float32) -> np.ndarray:
    arr = _as_numpy(value, dtype=dtype)
    if arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _link_names(entity) -> list[str]:
    return [link.name for link in getattr(entity, "links", [])]


def _expand_gripper_dofs(entity, gripper_dof: str) -> list[str]:
    candidates = {
        "left_driver_joint": ["left_driver_joint", "right_driver_joint"],
        "left_finger": ["left_finger", "right_finger"],
    }.get(gripper_dof, [gripper_dof])
    existing = {joint.name for joint in getattr(getattr(entity, "_entity", entity), "joints", [])}
    return [name for name in candidates if name in existing] or [gripper_dof]


def _entity_link_name_by_global_index(entity) -> dict[int, str]:
    if entity is None:
        return {}
    result: dict[int, str] = {}
    for link in getattr(entity, "links", []):
        try:
            result[int(link.idx)] = str(link.name)
        except (AttributeError, TypeError, ValueError):
            continue
    return result


def _pair_contact_summary(entity, other_entity) -> dict[str, object]:
    """Summarize resolved contacts and penetration for one ordered entity pair."""
    empty = {
        "count": 0,
        "force_sum_n": 0.0,
        "max_penetration_m": 0.0,
        "source_link_names": (),
        "penetration_by_source_link_m": {},
    }
    if entity is None or other_entity is None:
        return empty
    try:
        contacts = entity.get_contacts(with_entity=other_entity)
    except Exception:
        return empty
    if not contacts:
        return empty

    penetration = contacts.get("penetration")
    if penetration is None:
        return empty
    penetration_np = _as_numpy(penetration, dtype=np.float64)
    if penetration_np.ndim == 2 and penetration_np.shape[0] == 1:
        penetration_np = penetration_np[0]
    penetration_np = penetration_np.reshape(-1)

    valid = contacts.get("valid_mask")
    if valid is None:
        valid_np = np.ones(len(penetration_np), dtype=bool)
    else:
        valid_np = _as_numpy(valid, dtype=bool)
        if valid_np.ndim == 2 and valid_np.shape[0] == 1:
            valid_np = valid_np[0]
        valid_np = valid_np.reshape(-1)

    force = contacts.get("force_a")
    if force is None:
        force = contacts.get("force_b")
    if force is None:
        force_np = np.zeros((len(penetration_np), 3), dtype=np.float64)
    else:
        force_np = _as_numpy(force, dtype=np.float64)
        if force_np.ndim == 3 and force_np.shape[0] == 1:
            force_np = force_np[0]
        force_np = force_np.reshape(-1, 3)

    link_a = contacts.get("link_a")
    link_b = contacts.get("link_b")
    link_a_np = (
        _as_numpy(link_a, dtype=np.int64).reshape(-1)
        if link_a is not None
        else np.full(len(penetration_np), -1, dtype=np.int64)
    )
    link_b_np = (
        _as_numpy(link_b, dtype=np.int64).reshape(-1)
        if link_b is not None
        else np.full(len(penetration_np), -1, dtype=np.int64)
    )

    count = min(
        len(penetration_np),
        len(valid_np),
        len(force_np),
        len(link_a_np),
        len(link_b_np),
    )
    if count == 0:
        return empty
    valid_np = valid_np[:count]
    if not bool(valid_np.any()):
        return empty

    source_links = _entity_link_name_by_global_index(entity)
    names: set[str] = set()
    penetration_by_link: dict[str, float] = {}
    for is_valid, a_idx, b_idx, contact_penetration in zip(
        valid_np,
        link_a_np[:count],
        link_b_np[:count],
        penetration_np[:count],
    ):
        if not is_valid:
            continue
        name = source_links.get(int(a_idx)) or source_links.get(int(b_idx))
        if name is not None:
            names.add(name)
            penetration_by_link[name] = max(
                penetration_by_link.get(name, 0.0),
                max(float(contact_penetration), 0.0),
            )

    magnitudes = np.linalg.norm(force_np[:count], axis=-1)
    return {
        "count": int(valid_np.sum()),
        "force_sum_n": float(magnitudes[valid_np].sum()),
        "max_penetration_m": float(
            np.maximum(penetration_np[:count][valid_np], 0.0).max(initial=0.0)
        ),
        "source_link_names": tuple(sorted(names)),
        "penetration_by_source_link_m": penetration_by_link,
    }


class SimulationStatsRecorder:
    """Collect post-action simulator state and save one compressed NPZ per episode."""

    def __init__(
        self,
        *,
        env: SplatRLEnvBase,
        robot_cfg: dict,
        object_names: list[str],
        collision_metadata: dict[str, object] | None = None,
        controller_mode: str = "unknown",
    ) -> None:
        self.env = env
        self.robot_cfg = robot_cfg
        self.robot_entity = env.entities["robot"]
        self.gripper_entity = env.entities.get(robot_cfg["gripper_entity"])
        self.object_names = [name for name in object_names if name in env.entities]
        self.collision_metadata = dict(collision_metadata or {})
        self.configured_controller_mode = str(controller_mode)

        self.arm_dof_names, self.arm_dof_idx = self.robot_entity.find_named_dofs_idx_local(
            robot_cfg["arm_dofs"],
            preserve_order=True,
        )
        arm_force_lower, arm_force_upper = self.robot_entity.get_dofs_force_range(
            dofs_idx_local=self.arm_dof_idx
        )
        self.arm_force_lower = _first_env_array(arm_force_lower).astype(np.float32)
        self.arm_force_upper = _first_env_array(arm_force_upper).astype(np.float32)
        arm_joint_lower, arm_joint_upper = self.robot_entity.get_dofs_limit(
            dofs_idx_local=self.arm_dof_idx
        )
        self.arm_joint_lower = _first_env_array(arm_joint_lower).astype(np.float32)
        self.arm_joint_upper = _first_env_array(arm_joint_upper).astype(np.float32)

        self.gripper_dof_names: list[str] = []
        self.gripper_dof_idx: list[int] = []
        if self.gripper_entity is not None:
            self.gripper_dof_names, self.gripper_dof_idx = self.gripper_entity.find_named_dofs_idx_local(
                _expand_gripper_dofs(self.gripper_entity, robot_cfg["gripper_dof"]),
                preserve_order=True,
            )

        self.ee_entity = self.robot_entity
        self.ee_link_name = robot_cfg["ee_link"]
        _, ee_link_idx = self.ee_entity.find_named_links_idx_local([self.ee_link_name], preserve_order=True)
        self.ee_link_idx = ee_link_idx

        self.robot_link_names = _link_names(self.robot_entity)
        self.gripper_link_names = _link_names(self.gripper_entity) if self.gripper_entity is not None else []
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self.step: list[int] = []
        self.time_s: list[float] = []
        self.env_dt: list[float] = []
        self.arm_joint_qpos: list[np.ndarray] = []
        self.arm_joint_qvel: list[np.ndarray] = []
        self.arm_policy_target: list[np.ndarray] = []
        self.arm_applied_target: list[np.ndarray] = []
        self.controller_mode: list[str] = []
        self.arm_policy_raw_velocity: list[np.ndarray] = []
        self.arm_policy_prefilter_velocity: list[np.ndarray] = []
        self.arm_policy_postfilter_velocity: list[np.ndarray] = []
        self.arm_applied_raw_velocity: list[np.ndarray] = []
        self.arm_applied_prefilter_velocity: list[np.ndarray] = []
        self.arm_applied_postfilter_velocity: list[np.ndarray] = []
        self.policy_raw_server_action: list[np.ndarray] = []
        self.policy_scaled_cartesian_delta: list[np.ndarray] = []
        self.policy_workspace_clipped: list[bool] = []
        self.policy_action_index: list[int] = []
        self.policy_chunk_index: list[int] = []
        self.policy_chunk_action_index: list[int] = []
        self.predicted_chunk_length: list[int] = []
        self.executed_chunk_length: list[int] = []
        self.policy_action_new: list[bool] = []
        self.policy_action_scheduled_time_s: list[float] = []
        self.policy_action_actual_time_s: list[float] = []
        self.applied_action_index: list[int] = []
        self.applied_action_scheduled_time_s: list[float] = []
        self.applied_action_actual_time_s: list[float] = []
        self.arm_control_force: list[np.ndarray] = []
        self.gripper_qpos: list[np.ndarray] = []
        self.gripper_qvel: list[np.ndarray] = []
        self.robot_link_pos: list[np.ndarray] = []
        self.robot_link_quat_wxyz: list[np.ndarray] = []
        self.gripper_link_pos: list[np.ndarray] = []
        self.gripper_link_quat_wxyz: list[np.ndarray] = []
        self.ee_pos: list[np.ndarray] = []
        self.ee_quat_wxyz: list[np.ndarray] = []
        self.gripper_closedness: list[float] = []
        self.object_pos: list[np.ndarray] = []
        self.object_quat_wxyz: list[np.ndarray] = []
        self.object_bbox_world: list[np.ndarray] = []
        self.robot_object_contact_count: list[np.ndarray] = []
        self.robot_object_contact_force_sum_n: list[np.ndarray] = []
        self.robot_object_max_penetration_m: list[np.ndarray] = []
        self.robot_object_pad_max_penetration_m: list[np.ndarray] = []
        self.robot_object_nonpad_max_penetration_m: list[np.ndarray] = []
        self.robot_object_contact_link_names: list[np.ndarray] = []

    def start_episode(self) -> None:
        self._reset_buffers()

    def _read_dofs(self, entity, idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
        if not idx:
            return np.full((0,), np.nan, dtype=np.float32), np.full((0,), np.nan, dtype=np.float32)
        qpos = _first_env_array(entity.get_dofs_pos(dofs_idx_local=idx))
        qvel = _first_env_array(entity.get_dofs_vel(dofs_idx_local=idx))
        return qpos.astype(np.float32), qvel.astype(np.float32)

    def _read_links(self, entity) -> tuple[np.ndarray, np.ndarray]:
        if entity is None:
            return (
                np.full((0, 3), np.nan, dtype=np.float32),
                np.full((0, 4), np.nan, dtype=np.float32),
            )
        pos = _first_env_array(entity.get_links_pos())
        quat = _first_env_array(entity.get_links_quat())
        return pos.astype(np.float32), quat.astype(np.float32)

    def _read_gripper_closedness(self, gripper_qpos: np.ndarray) -> float:
        if gripper_qpos.size == 0 or not np.isfinite(gripper_qpos[0]):
            return float("nan")
        q = float(gripper_qpos[0])
        close_pos = float(self.robot_cfg.get("gripper_close_pos", 0.0))
        open_pos = float(self.robot_cfg.get("gripper_open_pos", 0.0))
        if close_pos > 0.0:
            return q / close_pos
        if open_pos > 0.0:
            return 1.0 - q / open_pos
        return float("nan")

    def record(
        self,
        step: int,
        *,
        policy_action: dict[str, torch.Tensor] | None = None,
        applied_action: dict[str, torch.Tensor] | None = None,
        policy_metadata: dict[str, object] | None = None,
        applied_metadata: dict[str, object] | None = None,
        control_time_s: float | None = None,
    ) -> None:
        arm_qpos, arm_qvel = self._read_dofs(self.robot_entity, self.arm_dof_idx)
        gripper_qpos, gripper_qvel = (
            self._read_dofs(self.gripper_entity, self.gripper_dof_idx)
            if self.gripper_entity is not None
            else (
                np.full((0,), np.nan, dtype=np.float32),
                np.full((0,), np.nan, dtype=np.float32),
            )
        )
        robot_pos, robot_quat = self._read_links(self.robot_entity)
        gripper_pos, gripper_quat = self._read_links(self.gripper_entity)
        ee_pos = _first_env_array(self.ee_entity.get_links_pos(ls_idx_local=self.ee_link_idx))
        ee_quat = _first_env_array(self.ee_entity.get_links_quat(ls_idx_local=self.ee_link_idx))

        def arm_target(values: dict[str, torch.Tensor] | None) -> np.ndarray:
            if values is not None:
                for key in ("ee_controller", "arm_controller"):
                    if key in values:
                        return _first_env_array(values[key]).astype(np.float32)
            return np.full(len(self.arm_dof_names), np.nan, dtype=np.float32)

        def diagnostic_vector(metadata: dict[str, object], key: str) -> np.ndarray:
            snapshot = metadata.get("adapter_diagnostics")
            if isinstance(snapshot, dict) and key in snapshot:
                value = np.asarray(snapshot[key], dtype=np.float32)
                if value.shape == (len(self.arm_dof_names),):
                    return value.copy()
            return np.full(len(self.arm_dof_names), np.nan, dtype=np.float32)

        def diagnostic_fixed(
            metadata: dict[str, object], key: str, width: int
        ) -> np.ndarray:
            snapshot = metadata.get("adapter_diagnostics")
            if isinstance(snapshot, dict) and key in snapshot:
                value = np.asarray(snapshot[key], dtype=np.float32)
                if value.shape == (width,):
                    return value.copy()
            return np.full(width, np.nan, dtype=np.float32)

        arm_control_force = _first_env_array(
            self.robot_entity.get_dofs_control_force(dofs_idx_local=self.arm_dof_idx)
        ).astype(np.float32)

        obj_pos = []
        obj_quat = []
        obj_bbox = []
        object_contact_count = []
        object_contact_force = []
        object_max_penetration = []
        object_pad_max_penetration = []
        object_nonpad_max_penetration = []
        object_contact_link_names = []
        for name in self.object_names:
            entity = self.env.entities[name]
            pos = _first_env_array(entity.get_links_pos(ls_idx_local=[0]))
            quat = _first_env_array(entity.get_links_quat(ls_idx_local=[0]))
            bbox = _first_env_array(entity.get_AABB())
            obj_pos.append(pos.reshape(-1, 3)[0].astype(np.float32))
            obj_quat.append(quat.reshape(-1, 4)[0].astype(np.float32))
            obj_bbox.append(bbox.reshape(2, 3).astype(np.float32))

            contact_sources = [self.robot_entity]
            if (
                self.gripper_entity is not None
                and self.gripper_entity is not self.robot_entity
            ):
                contact_sources.append(self.gripper_entity)
            summaries = [
                _pair_contact_summary(source, entity)
                for source in contact_sources
            ]
            object_contact_count.append(
                sum(int(summary["count"]) for summary in summaries)
            )
            object_contact_force.append(
                sum(float(summary["force_sum_n"]) for summary in summaries)
            )
            object_max_penetration.append(
                max(
                    (float(summary["max_penetration_m"]) for summary in summaries),
                    default=0.0,
                )
            )
            penetration_by_link: dict[str, float] = {}
            for summary in summaries:
                for link_name, link_penetration in summary[
                    "penetration_by_source_link_m"
                ].items():
                    penetration_by_link[str(link_name)] = max(
                        penetration_by_link.get(str(link_name), 0.0),
                        float(link_penetration),
                    )
            object_pad_max_penetration.append(
                max(
                    (
                        link_penetration
                        for link_name, link_penetration in penetration_by_link.items()
                        if link_name.endswith("pad")
                    ),
                    default=0.0,
                )
            )
            object_nonpad_max_penetration.append(
                max(
                    (
                        link_penetration
                        for link_name, link_penetration in penetration_by_link.items()
                        if not link_name.endswith("pad")
                    ),
                    default=0.0,
                )
            )
            link_names = sorted(
                {
                    str(link_name)
                    for summary in summaries
                    for link_name in summary["source_link_names"]
                }
            )
            object_contact_link_names.append(",".join(link_names))

        self.step.append(int(step))
        self.time_s.append(
            float(control_time_s)
            if control_time_s is not None
            else float((step - 5) * self.env.dt)
        )
        self.env_dt.append(float(self.env.dt))
        self.arm_joint_qpos.append(arm_qpos)
        self.arm_joint_qvel.append(arm_qvel)
        self.arm_policy_target.append(arm_target(policy_action))
        self.arm_applied_target.append(arm_target(applied_action))
        policy_metadata = policy_metadata or {}
        applied_metadata = applied_metadata or {}
        applied_snapshot = applied_metadata.get("adapter_diagnostics")
        policy_snapshot = policy_metadata.get("adapter_diagnostics")
        mode_snapshot = applied_snapshot if isinstance(applied_snapshot, dict) else policy_snapshot
        self.controller_mode.append(
            str(mode_snapshot.get("mode", "unknown"))
            if isinstance(mode_snapshot, dict)
            else self.configured_controller_mode
        )
        self.arm_policy_raw_velocity.append(
            diagnostic_vector(policy_metadata, "raw_arm_action")
        )
        self.arm_policy_prefilter_velocity.append(
            diagnostic_vector(policy_metadata, "prefilter_target_velocity")
        )
        self.arm_policy_postfilter_velocity.append(
            diagnostic_vector(policy_metadata, "target_velocity")
        )
        self.arm_applied_raw_velocity.append(
            diagnostic_vector(applied_metadata, "raw_arm_action")
        )
        self.arm_applied_prefilter_velocity.append(
            diagnostic_vector(applied_metadata, "prefilter_target_velocity")
        )
        self.arm_applied_postfilter_velocity.append(
            diagnostic_vector(applied_metadata, "target_velocity")
        )
        self.policy_raw_server_action.append(
            diagnostic_fixed(policy_metadata, "raw_server_action", 7)
        )
        self.policy_scaled_cartesian_delta.append(
            diagnostic_fixed(policy_metadata, "scaled_cartesian_delta", 6)
        )
        policy_snapshot = policy_metadata.get("adapter_diagnostics")
        self.policy_workspace_clipped.append(
            bool(policy_snapshot.get("workspace_clipped", False))
            if isinstance(policy_snapshot, dict)
            else False
        )
        self.policy_action_index.append(int(policy_metadata.get("action_index", -1)))
        self.policy_chunk_index.append(int(policy_metadata.get("chunk_index", -1)))
        self.policy_chunk_action_index.append(
            int(policy_metadata.get("chunk_action_index", -1))
        )
        self.predicted_chunk_length.append(
            int(policy_metadata.get("predicted_chunk_length", -1))
        )
        self.executed_chunk_length.append(
            int(policy_metadata.get("executed_chunk_length", -1))
        )
        self.policy_action_new.append(bool(policy_metadata.get("is_new", False)))
        self.policy_action_scheduled_time_s.append(
            float(policy_metadata.get("scheduled_time_s", float("nan")))
        )
        self.policy_action_actual_time_s.append(
            float(policy_metadata.get("actual_time_s", float("nan")))
        )
        self.applied_action_index.append(int(applied_metadata.get("action_index", -1)))
        self.applied_action_scheduled_time_s.append(
            float(applied_metadata.get("scheduled_time_s", float("nan")))
        )
        self.applied_action_actual_time_s.append(
            float(applied_metadata.get("actual_time_s", float("nan")))
        )
        self.arm_control_force.append(arm_control_force)
        self.gripper_qpos.append(gripper_qpos)
        self.gripper_qvel.append(gripper_qvel)
        self.robot_link_pos.append(robot_pos)
        self.robot_link_quat_wxyz.append(robot_quat)
        self.gripper_link_pos.append(gripper_pos)
        self.gripper_link_quat_wxyz.append(gripper_quat)
        self.ee_pos.append(ee_pos.reshape(-1, 3)[0].astype(np.float32))
        self.ee_quat_wxyz.append(ee_quat.reshape(-1, 4)[0].astype(np.float32))
        self.gripper_closedness.append(self._read_gripper_closedness(gripper_qpos))
        self.object_pos.append(np.asarray(obj_pos, dtype=np.float32).reshape(len(self.object_names), 3))
        self.object_quat_wxyz.append(np.asarray(obj_quat, dtype=np.float32).reshape(len(self.object_names), 4))
        self.object_bbox_world.append(np.asarray(obj_bbox, dtype=np.float32).reshape(len(self.object_names), 2, 3))
        self.robot_object_contact_count.append(
            np.asarray(object_contact_count, dtype=np.int32)
        )
        self.robot_object_contact_force_sum_n.append(
            np.asarray(object_contact_force, dtype=np.float32)
        )
        self.robot_object_max_penetration_m.append(
            np.asarray(object_max_penetration, dtype=np.float32)
        )
        self.robot_object_pad_max_penetration_m.append(
            np.asarray(object_pad_max_penetration, dtype=np.float32)
        )
        self.robot_object_nonpad_max_penetration_m.append(
            np.asarray(object_nonpad_max_penetration, dtype=np.float32)
        )
        self.robot_object_contact_link_names.append(
            np.asarray(object_contact_link_names, dtype=str)
        )

    def arrays(self) -> dict[str, np.ndarray]:
        """The exact array set :meth:`save` writes, for in-process scoring."""
        return dict(
            step=np.asarray(self.step, dtype=np.int32),
            time_s=np.asarray(self.time_s, dtype=np.float32),
            env_dt=np.asarray(self.env_dt, dtype=np.float32),
            arm_dof_names=np.asarray(self.arm_dof_names, dtype=str),
            arm_joint_qpos=np.asarray(self.arm_joint_qpos, dtype=np.float32),
            arm_joint_qvel=np.asarray(self.arm_joint_qvel, dtype=np.float32),
            arm_policy_target=np.asarray(self.arm_policy_target, dtype=np.float32),
            arm_applied_target=np.asarray(self.arm_applied_target, dtype=np.float32),
            controller_mode=np.asarray(self.controller_mode, dtype=str),
            arm_policy_raw_velocity=np.asarray(
                self.arm_policy_raw_velocity, dtype=np.float32
            ),
            arm_policy_prefilter_velocity=np.asarray(
                self.arm_policy_prefilter_velocity, dtype=np.float32
            ),
            arm_policy_postfilter_velocity=np.asarray(
                self.arm_policy_postfilter_velocity, dtype=np.float32
            ),
            arm_applied_raw_velocity=np.asarray(
                self.arm_applied_raw_velocity, dtype=np.float32
            ),
            arm_applied_prefilter_velocity=np.asarray(
                self.arm_applied_prefilter_velocity, dtype=np.float32
            ),
            arm_applied_postfilter_velocity=np.asarray(
                self.arm_applied_postfilter_velocity, dtype=np.float32
            ),
            policy_raw_server_action=np.asarray(
                self.policy_raw_server_action, dtype=np.float32
            ),
            policy_scaled_cartesian_delta=np.asarray(
                self.policy_scaled_cartesian_delta, dtype=np.float32
            ),
            policy_workspace_clipped=np.asarray(
                self.policy_workspace_clipped, dtype=bool
            ),
            policy_action_index=np.asarray(self.policy_action_index, dtype=np.int32),
            policy_chunk_index=np.asarray(self.policy_chunk_index, dtype=np.int32),
            policy_chunk_action_index=np.asarray(
                self.policy_chunk_action_index, dtype=np.int32
            ),
            predicted_chunk_length=np.asarray(
                self.predicted_chunk_length, dtype=np.int32
            ),
            executed_chunk_length=np.asarray(
                self.executed_chunk_length, dtype=np.int32
            ),
            policy_action_new=np.asarray(self.policy_action_new, dtype=bool),
            policy_action_scheduled_time_s=np.asarray(
                self.policy_action_scheduled_time_s, dtype=np.float32
            ),
            policy_action_actual_time_s=np.asarray(
                self.policy_action_actual_time_s, dtype=np.float32
            ),
            applied_action_index=np.asarray(self.applied_action_index, dtype=np.int32),
            applied_action_scheduled_time_s=np.asarray(
                self.applied_action_scheduled_time_s, dtype=np.float32
            ),
            applied_action_actual_time_s=np.asarray(
                self.applied_action_actual_time_s, dtype=np.float32
            ),
            arm_control_force=np.asarray(self.arm_control_force, dtype=np.float32),
            arm_force_lower=self.arm_force_lower,
            arm_force_upper=self.arm_force_upper,
            arm_joint_lower=self.arm_joint_lower,
            arm_joint_upper=self.arm_joint_upper,
            gripper_dof_names=np.asarray(self.gripper_dof_names, dtype=str),
            gripper_qpos=np.asarray(self.gripper_qpos, dtype=np.float32),
            gripper_qvel=np.asarray(self.gripper_qvel, dtype=np.float32),
            robot_link_names=np.asarray(self.robot_link_names, dtype=str),
            robot_link_pos=np.asarray(self.robot_link_pos, dtype=np.float32),
            robot_link_quat_wxyz=np.asarray(self.robot_link_quat_wxyz, dtype=np.float32),
            gripper_link_names=np.asarray(self.gripper_link_names, dtype=str),
            gripper_link_pos=np.asarray(self.gripper_link_pos, dtype=np.float32),
            gripper_link_quat_wxyz=np.asarray(self.gripper_link_quat_wxyz, dtype=np.float32),
            ee_link_name=np.asarray(self.ee_link_name, dtype=str),
            ee_pos=np.asarray(self.ee_pos, dtype=np.float32),
            ee_quat_wxyz=np.asarray(self.ee_quat_wxyz, dtype=np.float32),
            gripper_closedness=np.asarray(self.gripper_closedness, dtype=np.float32),
            object_names=np.asarray(self.object_names, dtype=str),
            object_pos=np.asarray(self.object_pos, dtype=np.float32),
            object_quat_wxyz=np.asarray(self.object_quat_wxyz, dtype=np.float32),
            object_bbox_world=np.asarray(self.object_bbox_world, dtype=np.float32),
            robot_object_contact_count=np.asarray(
                self.robot_object_contact_count, dtype=np.int32
            ),
            robot_object_contact_force_sum_n=np.asarray(
                self.robot_object_contact_force_sum_n, dtype=np.float32
            ),
            robot_object_max_penetration_m=np.asarray(
                self.robot_object_max_penetration_m, dtype=np.float32
            ),
            robot_object_pad_max_penetration_m=np.asarray(
                self.robot_object_pad_max_penetration_m, dtype=np.float32
            ),
            robot_object_nonpad_max_penetration_m=np.asarray(
                self.robot_object_nonpad_max_penetration_m, dtype=np.float32
            ),
            robot_object_contact_link_names=np.asarray(
                self.robot_object_contact_link_names, dtype=str
            ),
            collision_profile_json=np.asarray(
                json.dumps(self.collision_metadata, sort_keys=True), dtype=str
            ),
        )

    def save(self, output_path: str) -> None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        np.savez_compressed(output_path, **self.arrays())
        contact_summary = self.contact_summary()
        contact_summary_path = os.path.splitext(output_path)[0] + "_contact_summary.json"
        with open(contact_summary_path, "w", encoding="utf-8") as handle:
            json.dump(contact_summary, handle, indent=2)
        print(
            "  [contact diagnostic] "
            f"max_penetration={1000.0 * float(contact_summary['global_max_penetration_m']):.3f}mm "
            f"summary={contact_summary_path}"
        )

    def contact_summary(self) -> dict[str, object]:
        penetration = np.asarray(
            self.robot_object_max_penetration_m, dtype=np.float64
        )
        pad_penetration = np.asarray(
            getattr(
                self,
                "robot_object_pad_max_penetration_m",
                np.zeros_like(penetration),
            ),
            dtype=np.float64,
        )
        nonpad_penetration = np.asarray(
            getattr(
                self,
                "robot_object_nonpad_max_penetration_m",
                np.zeros_like(penetration),
            ),
            dtype=np.float64,
        )
        counts = np.asarray(self.robot_object_contact_count, dtype=np.int64)
        forces = np.asarray(
            self.robot_object_contact_force_sum_n, dtype=np.float64
        )
        links = np.asarray(self.robot_object_contact_link_names, dtype=str)
        metadata_dt = float(self.collision_metadata.get("sim_dt", 0.0)) * float(
            self.collision_metadata.get("control_decimation", 0.0)
        )
        sample_dt_s = float(
            getattr(getattr(self, "env", None), "dt", metadata_dt)
        )
        carry_by_name = {
            record["name"]: record
            for record in summarize_open_gripper_carry(
                object_names=list(self.object_names),
                gripper_closedness=np.asarray(self.gripper_closedness, dtype=np.float64),
                contact_counts=counts,
                contact_forces=forces,
                object_pos=np.asarray(self.object_pos, dtype=np.float64),
                ee_pos=np.asarray(self.ee_pos, dtype=np.float64),
                sample_dt_s=sample_dt_s,
            )
        }
        objects = []
        for object_idx, object_name in enumerate(self.object_names):
            object_penetration = (
                penetration[:, object_idx]
                if penetration.ndim == 2 and penetration.shape[1] > object_idx
                else np.empty(0, dtype=np.float64)
            )
            object_counts = (
                counts[:, object_idx]
                if counts.ndim == 2 and counts.shape[1] > object_idx
                else np.empty(0, dtype=np.int64)
            )
            object_forces = (
                forces[:, object_idx]
                if forces.ndim == 2 and forces.shape[1] > object_idx
                else np.empty(0, dtype=np.float64)
            )
            object_links = (
                links[:, object_idx]
                if links.ndim == 2 and links.shape[1] > object_idx
                else np.empty(0, dtype=str)
            )
            positive_penetration = object_penetration[object_penetration > 0.0]
            object_pad_penetration = (
                pad_penetration[:, object_idx]
                if pad_penetration.ndim == 2
                and pad_penetration.shape[1] > object_idx
                else np.empty(0, dtype=np.float64)
            )
            object_nonpad_penetration = (
                nonpad_penetration[:, object_idx]
                if nonpad_penetration.ndim == 2
                and nonpad_penetration.shape[1] > object_idx
                else np.empty(0, dtype=np.float64)
            )
            positive_pad_penetration = object_pad_penetration[
                object_pad_penetration > 0.0
            ]
            positive_nonpad_penetration = object_nonpad_penetration[
                object_nonpad_penetration > 0.0
            ]
            positive_forces = object_forces[object_forces > 0.0]
            contact_mask = object_counts > 0
            padded_contact = np.pad(
                contact_mask.astype(np.int8), (1, 1), constant_values=0
            )
            transitions = np.diff(padded_contact)
            starts = np.flatnonzero(transitions == 1)
            ends = np.flatnonzero(transitions == -1)
            longest_contact_steps = int(
                (ends - starts).max(initial=0)
            )
            link_names = sorted(
                {
                    name
                    for joined_names in object_links
                    for name in str(joined_names).split(",")
                    if name
                }
            )
            objects.append(
                {
                    "name": object_name,
                    "contact_steps": int(np.count_nonzero(object_counts > 0)),
                    "contact_count_sum": int(object_counts.sum(initial=0)),
                    "max_penetration_m": float(
                        object_penetration.max(initial=0.0)
                    ),
                    "penetration_p95_m": (
                        float(np.percentile(positive_penetration, 95))
                        if positive_penetration.size
                        else 0.0
                    ),
                    "pad_max_penetration_m": float(
                        object_pad_penetration.max(initial=0.0)
                    ),
                    "pad_penetration_p95_m": (
                        float(np.percentile(positive_pad_penetration, 95))
                        if positive_pad_penetration.size
                        else 0.0
                    ),
                    "nonpad_max_penetration_m": float(
                        object_nonpad_penetration.max(initial=0.0)
                    ),
                    "nonpad_penetration_p95_m": (
                        float(np.percentile(positive_nonpad_penetration, 95))
                        if positive_nonpad_penetration.size
                        else 0.0
                    ),
                    "max_step_force_sum_n": float(
                        object_forces.max(initial=0.0)
                    ),
                    "force_sum_p95_n": (
                        float(np.percentile(positive_forces, 95))
                        if positive_forces.size
                        else 0.0
                    ),
                    "longest_contact_steps": longest_contact_steps,
                    "longest_contact_duration_s": (
                        longest_contact_steps * sample_dt_s
                    ),
                    "contact_link_names": link_names,
                    **{
                        key: value
                        for key, value in carry_by_name.get(object_name, {}).items()
                        if key != "name"
                    },
                }
            )
        return {
            "schema_version": 4,
            "sampling": "post-policy-control-step",
            "sample_dt_s": sample_dt_s,
            "collision_metadata": self.collision_metadata,
            "objects": objects,
            "global_max_penetration_m": float(
                penetration.max(initial=0.0)
            ),
            "global_pad_max_penetration_m": float(
                pad_penetration.max(initial=0.0)
            ),
            "global_nonpad_max_penetration_m": float(
                nonpad_penetration.max(initial=0.0)
            ),
            "global_longest_open_gripper_carry_s": max(
                (
                    float(record["longest_open_gripper_carry_s"])
                    for record in carry_by_name.values()
                ),
                default=0.0,
            ),
        }


def _contact_force_summary(entity, other_entity) -> tuple[int, float]:
    """Return valid contact count and summed force norm for one entity pair."""
    try:
        contacts = entity.get_contacts(with_entity=other_entity)
    except Exception:
        return 0, 0.0
    if not contacts:
        return 0, 0.0
    force = contacts.get("force_a")
    if force is None:
        force = contacts.get("force_b")
    if force is None:
        return 0, 0.0
    force_np = _as_numpy(force)
    if force_np.ndim == 3 and force_np.shape[0] == 1:
        force_np = force_np[0]
    valid = contacts.get("valid_mask")
    if valid is None:
        valid_np = np.ones(force_np.shape[:-1], dtype=bool)
    else:
        valid_np = _as_numpy(valid, dtype=bool)
        if valid_np.ndim == 2 and valid_np.shape[0] == 1:
            valid_np = valid_np[0]
    valid_np = np.asarray(valid_np, dtype=bool).reshape(-1)
    force_np = np.asarray(force_np, dtype=np.float64).reshape(-1, 3)
    count = min(len(valid_np), len(force_np))
    if count == 0:
        return 0, 0.0
    valid_np = valid_np[:count]
    magnitudes = np.linalg.norm(force_np[:count], axis=-1)
    return int(valid_np.sum()), float(magnitudes[valid_np].sum())


class PhysicsStabilityRecorder:
    """High-frequency passive-contact diagnostics that do not require a policy."""

    def __init__(
        self,
        *,
        env: SplatRLEnvBase,
        object_names: list[str],
        background_name: str,
        surface_names: list[str],
        sim_dt: float,
        control_decimation: int,
        contact_threshold: float,
    ) -> None:
        self.env = env
        self.object_names = [name for name in object_names if name in env.entities]
        self.background = env.entities.get(background_name)
        self.surfaces = [env.entities[name] for name in surface_names if name in env.entities]
        self.surface_names = [name for name in surface_names if name in env.entities]
        self.sim_dt = float(sim_dt)
        self.control_decimation = max(1, int(control_decimation))
        self.contact_threshold = float(contact_threshold)
        self.step: list[int] = []
        self.object_pos: list[np.ndarray] = []
        self.object_quat_wxyz: list[np.ndarray] = []
        self.object_linvel: list[np.ndarray] = []
        self.object_angvel: list[np.ndarray] = []
        self.object_bbox_world: list[np.ndarray] = []
        self.background_contact_count: list[np.ndarray] = []
        self.background_contact_force: list[np.ndarray] = []
        self.surface_contact_count: list[np.ndarray] = []
        self.surface_contact_force: list[np.ndarray] = []
        self.support_penetration_z: list[np.ndarray] = []

        masses = []
        inertia_diagonal = []
        for name in self.object_names:
            entity = env.entities[name]
            try:
                masses.append(float(_as_numpy(entity.get_mass()).reshape(-1)[0]))
            except Exception:
                masses.append(float("nan"))
            try:
                mass_mat = _first_env_array(entity.get_mass_mat())
                inertia_diagonal.append(np.diag(np.asarray(mass_mat, dtype=np.float64))[:6])
            except Exception:
                inertia_diagonal.append(np.full(6, np.nan, dtype=np.float64))
        self.object_mass = np.asarray(masses, dtype=np.float32)
        self.object_mass_matrix_diagonal = np.asarray(inertia_diagonal, dtype=np.float32)

    def record(self, step: int) -> None:
        positions = []
        quaternions = []
        linear_velocities = []
        angular_velocities = []
        bboxes = []
        bg_counts = []
        bg_forces = []
        surface_counts = []
        surface_forces = []
        penetration = []

        surface_top_z = float("nan")
        if self.surfaces:
            tops = []
            for surface in self.surfaces:
                try:
                    tops.append(float(_first_env_array(surface.get_AABB()).reshape(2, 3)[1, 2]))
                except Exception:
                    pass
            if tops:
                surface_top_z = max(tops)

        for name in self.object_names:
            entity = self.env.entities[name]
            positions.append(_first_env_array(entity.get_links_pos(ls_idx_local=[0])).reshape(-1, 3)[0])
            quaternions.append(_first_env_array(entity.get_links_quat(ls_idx_local=[0])).reshape(-1, 4)[0])
            linear_velocities.append(_first_env_array(entity.get_links_vel(ls_idx_local=[0])).reshape(-1, 3)[0])
            angular_velocities.append(_first_env_array(entity.get_links_ang(ls_idx_local=[0])).reshape(-1, 3)[0])
            bbox = _first_env_array(entity.get_AABB()).reshape(2, 3)
            bboxes.append(bbox)
            bg_count, bg_force = (
                _contact_force_summary(entity, self.background)
                if self.background is not None
                else (0, 0.0)
            )
            surf_count = 0
            surf_force = 0.0
            for surface in self.surfaces:
                count, force = _contact_force_summary(entity, surface)
                surf_count += count
                surf_force += force
            bg_counts.append(bg_count)
            bg_forces.append(bg_force)
            surface_counts.append(surf_count)
            surface_forces.append(surf_force)
            penetration.append(
                max(0.0, surface_top_z - float(bbox[0, 2]))
                if np.isfinite(surface_top_z)
                else float("nan")
            )

        n_objects = len(self.object_names)
        self.step.append(int(step))
        self.object_pos.append(np.asarray(positions, dtype=np.float32).reshape(n_objects, 3))
        self.object_quat_wxyz.append(np.asarray(quaternions, dtype=np.float32).reshape(n_objects, 4))
        self.object_linvel.append(np.asarray(linear_velocities, dtype=np.float32).reshape(n_objects, 3))
        self.object_angvel.append(np.asarray(angular_velocities, dtype=np.float32).reshape(n_objects, 3))
        self.object_bbox_world.append(np.asarray(bboxes, dtype=np.float32).reshape(n_objects, 2, 3))
        self.background_contact_count.append(np.asarray(bg_counts, dtype=np.int32))
        self.background_contact_force.append(np.asarray(bg_forces, dtype=np.float32))
        self.surface_contact_count.append(np.asarray(surface_counts, dtype=np.int32))
        self.surface_contact_force.append(np.asarray(surface_forces, dtype=np.float32))
        self.support_penetration_z.append(np.asarray(penetration, dtype=np.float32))

    def summary(self, *, warmup_seconds: float = 0.5) -> dict:
        return summarize_physics_stability(
            object_names=self.object_names,
            object_mass=self.object_mass,
            object_pos=np.asarray(self.object_pos, dtype=np.float32),
            object_quat_wxyz=np.asarray(self.object_quat_wxyz, dtype=np.float32),
            background_contact_force=np.asarray(self.background_contact_force, dtype=np.float32),
            surface_contact_force=np.asarray(self.surface_contact_force, dtype=np.float32),
            surface_names=self.surface_names,
            sim_dt=self.sim_dt,
            control_decimation=self.control_decimation,
            contact_threshold=self.contact_threshold,
            warmup_seconds=warmup_seconds,
        )

    def save(self, output_path: str) -> tuple[str, str]:
        npz_path = output_path if output_path.endswith(".npz") else f"{output_path}.npz"
        json_path = os.path.splitext(npz_path)[0] + ".json"
        os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
        np.savez_compressed(
            npz_path,
            step=np.asarray(self.step, dtype=np.int32),
            time_s=np.asarray(self.step, dtype=np.float32) * self.sim_dt,
            sim_dt=np.asarray(self.sim_dt, dtype=np.float32),
            control_decimation=np.asarray(self.control_decimation, dtype=np.int32),
            object_names=np.asarray(self.object_names, dtype=str),
            object_mass=self.object_mass,
            object_mass_matrix_diagonal=self.object_mass_matrix_diagonal,
            object_pos=np.asarray(self.object_pos, dtype=np.float32),
            object_quat_wxyz=np.asarray(self.object_quat_wxyz, dtype=np.float32),
            object_linvel=np.asarray(self.object_linvel, dtype=np.float32),
            object_angvel=np.asarray(self.object_angvel, dtype=np.float32),
            object_bbox_world=np.asarray(self.object_bbox_world, dtype=np.float32),
            background_contact_count=np.asarray(self.background_contact_count, dtype=np.int32),
            background_contact_force=np.asarray(self.background_contact_force, dtype=np.float32),
            surface_contact_count=np.asarray(self.surface_contact_count, dtype=np.int32),
            surface_contact_force=np.asarray(self.surface_contact_force, dtype=np.float32),
            support_penetration_z=np.asarray(self.support_penetration_z, dtype=np.float32),
        )
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(self.summary(), handle, indent=2)
        return npz_path, json_path


# ---------------------------------------------------------------------------
# Recording helpers
# ---------------------------------------------------------------------------
def read_pi_droid_gripper_snapshot(policy: PolicyBase) -> dict[str, float | str] | None:
    """Return the latest Pi DROID gripper adapter snapshot, if available."""
    setup = getattr(policy, "_setup", None)
    adapter = getattr(setup, "adapter", None)
    snapshot = getattr(adapter, "last_diagnostics", None)
    if snapshot is None or "raw_gripper_action" not in snapshot:
        return None
    return {
        "raw_gripper_action": float(snapshot["raw_gripper_action"]),
        "gripper_threshold": float(snapshot["gripper_threshold"]),
        "gripper_intent": str(snapshot["gripper_intent"]),
    }


def read_pi_droid_action_snapshot(policy: PolicyBase) -> dict[str, object] | None:
    """Copy the current Pi adapter diagnostics for delay-safe telemetry."""
    setup = getattr(policy, "_setup", None)
    adapter = getattr(setup, "adapter", None)
    snapshot = getattr(adapter, "last_diagnostics", None)
    if not isinstance(snapshot, dict) or "mode" not in snapshot:
        return None
    copied: dict[str, object] = {}
    for key, value in snapshot.items():
        if isinstance(value, np.ndarray):
            copied[key] = value.copy()
        elif isinstance(value, np.generic):
            copied[key] = value.item()
        else:
            copied[key] = value
    return copied


def read_policy_action_snapshot(policy: PolicyBase) -> dict[str, object] | None:
    """Copy per-action diagnostics exposed by Pi adapters or RLDX setups."""
    pi_snapshot = read_pi_droid_action_snapshot(policy)
    if pi_snapshot is not None:
        return pi_snapshot
    setup = getattr(policy, "_setup", None)
    snapshot = getattr(setup, "last_diagnostics", None)
    if not isinstance(snapshot, dict) or "mode" not in snapshot:
        return None
    copied: dict[str, object] = {}
    for key, value in snapshot.items():
        if isinstance(value, np.ndarray):
            copied[key] = value.copy()
        elif isinstance(value, np.generic):
            copied[key] = value.item()
        else:
            copied[key] = value
    return copied


def read_molmoact2_gripper_snapshot(policy: PolicyBase) -> dict[str, float | str] | None:
    """Return latest MolmoAct2 gripper diagnostics, if available."""
    snapshot = getattr(policy, "last_diagnostics", None)
    if not isinstance(snapshot, dict) or "raw_gripper_action" not in snapshot:
        return None
    return {
        "policy": "molmoact2",
        "raw_gripper_action": float(snapshot["raw_gripper_action"]),
        "gripper_threshold": float(snapshot["gripper_threshold"]),
        "gripper_intent": str(snapshot["gripper_intent"]),
        "gripper_command": float(snapshot.get("gripper_command", float("nan"))),
    }


def read_gripper_snapshot(policy: PolicyBase) -> dict[str, float | str] | None:
    """Return latest policy gripper diagnostics when the adapter exposes them."""
    # The Galaxea DROID setup reuses pi's JointPositionAdapter, so it exposes the
    # same ``_setup.adapter.last_diagnostics`` shape; label it by policy class.
    adapter_snapshot = read_pi_droid_gripper_snapshot(policy)
    if adapter_snapshot is not None:
        adapter_snapshot["policy"] = (
            "galaxea" if isinstance(policy, GalaxeaVlaPolicy) else "pi"
        )
        return adapter_snapshot

    molmoact2_snapshot = read_molmoact2_gripper_snapshot(policy)
    if molmoact2_snapshot is not None:
        return molmoact2_snapshot

    setup = getattr(policy, "_setup", None)
    snapshot = getattr(setup, "last_diagnostics", None)
    if snapshot is None:
        return None
    raw_gripper = snapshot.get("raw_gripper_closedness", snapshot.get("raw_gripper_openness"))
    if raw_gripper is None:
        return None
    close_threshold = float(snapshot.get("gripper_close_threshold", 0.5))
    open_threshold = float(snapshot.get("gripper_open_threshold", 0.5))
    return {
        # RLDX-1 reuses GR00T's OxeDroidSetup, so the diagnostics shape is shared;
        # label it by policy class.
        "policy": "rldx" if RldxPolicy is not None and isinstance(policy, RldxPolicy) else "gr00t",
        "raw_gripper_action": float(raw_gripper),
        "gripper_threshold": float((close_threshold + open_threshold) / 2.0),
        "gripper_close_threshold": close_threshold,
        "gripper_open_threshold": open_threshold,
        "gripper_intent": str(snapshot["gripper_intent"]),
        "gripper_decision": str(snapshot.get("gripper_decision", "")),
        "gripper_command": float(snapshot["gripper_closed_command"]),
    }


def read_parallel_jaw_weld_snapshot(weld_term) -> dict[str, object]:
    """Mirror ``ParallelJawWelding``'s internal grasp test for diagnostics."""
    contact_info = weld_term.entity.get_contacts(exclude_self_contact=True)
    link_a = contact_info["link_a"]
    link_b = contact_info["link_b"]
    force_a = contact_info["force_a"]
    force_b = contact_info["force_b"]
    valid_mask = contact_info["valid_mask"]

    left_idx = weld_term._left_gripper_link_idx
    right_idx = weld_term._right_gripper_link_idx
    left_contact_mask = (((link_a == left_idx) | (link_b == left_idx)) & valid_mask)
    right_contact_mask = (((link_a == right_idx) | (link_b == right_idx)) & valid_mask)

    left_forces = torch.sum(force_a * ((link_a == left_idx) & valid_mask)[..., None], dim=1)
    left_forces += torch.sum(force_b * ((link_b == left_idx) & valid_mask)[..., None], dim=1)
    right_forces = torch.sum(force_a * ((link_a == right_idx) & valid_mask)[..., None], dim=1)
    right_forces += torch.sum(force_b * ((link_b == right_idx) & valid_mask)[..., None], dim=1)

    gripper_pos = weld_term.entity.get_links_pos(ls_idx_local=weld_term._gripper_idx_local)
    left_close_direction = gripper_pos[:, 1] - gripper_pos[:, 0]
    left_close_direction = left_close_direction / left_close_direction.norm(dim=1, keepdim=True).clamp_min(1e-9)
    right_close_direction = -left_close_direction

    left_inward_force = torch.sum(left_forces * left_close_direction, dim=1).abs()
    right_inward_force = torch.sum(right_forces * right_close_direction, dim=1).abs()
    is_grasping = (
        (left_inward_force > weld_term.grasp_force_threshold)
        & (right_inward_force > weld_term.grasp_force_threshold)
    )

    candidate_links = torch.unique(
        torch.cat(
            [
                link_a[
                    is_grasping
                    & ((link_b == left_idx) | (link_b == right_idx))
                    & valid_mask
                ],
                link_b[
                    is_grasping
                    & ((link_a == left_idx) | (link_a == right_idx))
                    & valid_mask
                ],
            ]
        )
    )
    candidate_link_ids = [int(value) for value in candidate_links.detach().cpu().tolist()]
    eligible_link_ids = [
        link_idx for link_idx in candidate_link_ids if link_idx not in weld_term._ignore_links_idx
    ]
    link_name_by_idx = {
        int(link.idx.detach().cpu().reshape(-1)[0].item()) if torch.is_tensor(link.idx) else int(link.idx): link.name
        for link in weld_term.entity.links
    }
    touched_link_ids = torch.unique(torch.cat([link_a[valid_mask], link_b[valid_mask]]))
    gripper_contact_link_names = [
        link_name_by_idx[link_idx]
        for link_idx in [int(value) for value in touched_link_ids.detach().cpu().tolist()]
        if link_idx in link_name_by_idx
    ]

    return {
        "weld_left_pad_contact_count": int(left_contact_mask[0].sum().item()),
        "weld_right_pad_contact_count": int(right_contact_mask[0].sum().item()),
        "weld_left_inward_force": float(left_inward_force.reshape(-1)[0].item()),
        "weld_right_inward_force": float(right_inward_force.reshape(-1)[0].item()),
        "weld_grasp_force_threshold": float(weld_term.grasp_force_threshold),
        "weld_is_grasping": bool(is_grasping.reshape(-1)[0].item()),
        "weld_candidate_link_ids": candidate_link_ids,
        "weld_eligible_link_ids": eligible_link_ids,
        "weld_gripper_contact_link_names": gripper_contact_link_names,
    }


def _draw_gripper_plot_panel(
    *,
    width: int,
    height: int,
    values: list[float],
    step_numbers: list[int] | None,
    threshold: float,
    frame_idx: int,
) -> np.ndarray:
    """Render a compact OpenCV line-plot panel for raw gripper actions."""
    import cv2

    panel = np.full((height, width, 3), 248, dtype=np.uint8)
    left, right = 64, width - 24
    top, bottom = 54, height - 56
    plot_w = max(right - left, 1)
    plot_h = max(bottom - top, 1)

    values_arr = np.asarray(values, dtype=np.float32)
    # NaN = the server omitted the gripper that step (Galaxea DROID); plot the last explicit value.
    finite = np.isfinite(values_arr)
    if not finite.all():
        if finite.any():
            last_idx = np.maximum.accumulate(np.where(finite, np.arange(len(values_arr)), 0))
            values_arr = values_arr[last_idx]
            values_arr[~np.isfinite(values_arr)] = values_arr[finite][0]  # leading omissions
        else:
            values_arr = np.zeros_like(values_arr)
    y_min = float(min(values_arr.min(), threshold, 0.0))
    y_max = float(max(values_arr.max(), threshold, 1.0))
    if abs(y_max - y_min) < 1e-6:
        y_min -= 0.5
        y_max += 0.5
    pad = max((y_max - y_min) * 0.12, 0.05)
    y_min -= pad
    y_max += pad

    def y_to_px(value: float) -> int:
        alpha = (value - y_min) / (y_max - y_min)
        return int(round(bottom - alpha * plot_h))

    def x_to_px(index: int) -> int:
        denom = max(len(values_arr) - 1, 1)
        return int(round(left + (index / denom) * plot_w))

    # Grid + axes.
    cv2.rectangle(panel, (left, top), (right, bottom), (60, 60, 60), 1)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y_val = y_min + frac * (y_max - y_min)
        y_px = y_to_px(y_val)
        cv2.line(panel, (left, y_px), (right, y_px), (220, 220, 220), 1)
        cv2.putText(
            panel,
            f"{y_val:.2f}",
            (8, y_px + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

    threshold_y = y_to_px(threshold)
    cv2.line(panel, (left, threshold_y), (right, threshold_y), (35, 120, 220), 2)
    cv2.putText(
        panel,
        f"threshold {threshold:.2f}",
        (left + 8, max(top + 18, threshold_y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (35, 120, 220),
        1,
        cv2.LINE_AA,
    )

    # Full-series context in light gray; observed-so-far segment in green/red.
    all_points = np.asarray(
        [(x_to_px(i), y_to_px(float(value))) for i, value in enumerate(values_arr)],
        dtype=np.int32,
    )
    if len(all_points) >= 2:
        cv2.polylines(panel, [all_points], False, (180, 180, 180), 1, cv2.LINE_AA)

    current_idx = min(max(frame_idx, 0), len(values_arr) - 1)
    current_step = step_numbers[current_idx] if step_numbers is not None else current_idx
    visible_points = all_points[: current_idx + 1]
    if len(visible_points) >= 2:
        cv2.polylines(panel, [visible_points], False, (40, 150, 60), 2, cv2.LINE_AA)

    current_value = float(values_arr[current_idx])
    current_point = tuple(int(v) for v in all_points[current_idx])
    intent = "close" if current_value > threshold else "open"
    point_color = (25, 80, 210) if intent == "close" else (40, 150, 60)
    cv2.circle(panel, current_point, 5, point_color, -1, cv2.LINE_AA)
    cv2.line(panel, (current_point[0], top), (current_point[0], bottom), (200, 200, 200), 1)

    cv2.putText(
        panel,
        "Raw gripper action",
        (left, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"frame {current_idx:03d}   rollout step {current_step:03d}   raw {current_value:+.3f}   {intent}",
        (left, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        point_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"{step_numbers[0] if step_numbers is not None else 0}",
        (left - 3, bottom + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"{step_numbers[-1] if step_numbers is not None else max(len(values_arr) - 1, 0)}",
        (right - 18, bottom + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    return panel


def write_gripper_composite_video(
    *,
    main_video_path: str,
    wrist_video_path: str,
    output_path: str,
    raw_gripper_values: list[float],
    raw_gripper_steps: list[int] | None,
    threshold: float,
) -> bool:
    """Write ``main | wrist | raw-gripper plot`` diagnostic video."""
    import cv2

    if not raw_gripper_values:
        print("  [recording] Skipping gripper composite: no raw gripper values were captured.")
        return False

    main_cap = cv2.VideoCapture(main_video_path)
    wrist_cap = cv2.VideoCapture(wrist_video_path)
    if not main_cap.isOpened():
        print(f"  [recording] WARNING: could not open main recording for composite: {main_video_path}")
        wrist_cap.release()
        return False

    fps = float(main_cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    main_frame_count = int(round(main_cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if main_frame_count > 0 and main_frame_count != len(raw_gripper_values):
        print(
            "  [recording] WARNING: main-video frame count "
            f"({main_frame_count}) != raw gripper sample count ({len(raw_gripper_values)}); "
            "resampling the plot over video time."
        )

    ok_main, main_frame = main_cap.read()
    if not ok_main:
        print(f"  [recording] WARNING: main recording had no frames: {main_video_path}")
        main_cap.release()
        wrist_cap.release()
        return False

    frame_h, frame_w = main_frame.shape[:2]
    wrist_panel_w = frame_w
    plot_panel_w = max(420, int(round(frame_w * 0.75)))
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_w + wrist_panel_w + plot_panel_w, frame_h),
    )
    if not writer.isOpened():
        print(f"  [recording] WARNING: could not open composite writer: {output_path}")
        main_cap.release()
        wrist_cap.release()
        return False

    frame_idx = 0
    last_wrist_frame = np.zeros_like(main_frame)
    while ok_main:
        ok_wrist, wrist_frame = wrist_cap.read()
        if ok_wrist:
            last_wrist_frame = wrist_frame
        wrist_frame = cv2.resize(last_wrist_frame, (wrist_panel_w, frame_h))
        if main_frame_count > 1 and main_frame_count != len(raw_gripper_values):
            sample_idx = int(round(frame_idx * (len(raw_gripper_values) - 1) / (main_frame_count - 1)))
        else:
            sample_idx = frame_idx
        plot_panel = _draw_gripper_plot_panel(
            width=plot_panel_w,
            height=frame_h,
            values=raw_gripper_values,
            step_numbers=raw_gripper_steps,
            threshold=threshold,
            frame_idx=sample_idx,
        )
        writer.write(np.concatenate([main_frame, wrist_frame, plot_panel], axis=1))

        frame_idx += 1
        ok_main, main_frame = main_cap.read()

    main_cap.release()
    wrist_cap.release()
    writer.release()
    return True


# ---------------------------------------------------------------------------
# Calibration loading
# ---------------------------------------------------------------------------
def load_calibration(intrinsics_path: str, extrinsics_path: str):
    K = np.load(intrinsics_path).astype(np.float64)
    T_w2c = np.load(extrinsics_path).astype(np.float64).reshape(4, 4)
    T_c2w = np.linalg.inv(T_w2c)
    correction = np.array([[1.0,  0.0,  0.0],
                            [0.0, -1.0,  0.0],
                            [0.0,  0.0, -1.0]])
    T_c2w[:3, :3] = T_c2w[:3, :3] @ correction

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    W, H = int(round(2 * cx)), int(round(2 * cy))
    fov_y = 2.0 * math.atan(H / (2.0 * fy)) * 180.0 / math.pi

    pos = T_c2w[:3, 3].copy()
    forward = -T_c2w[:3, 2]
    up = T_c2w[:3, 1].copy()
    lookat = pos + forward
    return K, W, H, fov_y, pos, lookat, up


def mirror_camera_about_xz(pos, lookat, up):
    """Reflect a pos/lookat/up camera across the robot's sagittal plane (y=0).

    DROID calibration is expressed in the Franka base frame, which the
    evaluator places at the world origin with identity rotation, so negating
    the y component of all three vectors yields the "opposite side" exterior
    view that the DROID rig's second over-shoulder camera provides.  Reflecting
    every vector keeps the look/up construction consistent (the camera stays
    upright and looks at the mirrored target).
    """
    flip = np.array([1.0, -1.0, 1.0])
    pos = np.asarray(pos, dtype=np.float64) * flip
    lookat = np.asarray(lookat, dtype=np.float64) * flip
    up = np.asarray(up, dtype=np.float64) * flip
    return pos, lookat, up


# ---------------------------------------------------------------------------
# Quaternion helpers (numpy, wxyz)
# ---------------------------------------------------------------------------
def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def quat_z_rot(rz_rad: float) -> np.ndarray:
    half = rz_rad * 0.5
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _axis_quat_np(theta: float, axis: int) -> np.ndarray:
    h = theta * 0.5
    q = np.array([math.cos(h), 0.0, 0.0, 0.0], dtype=np.float64)
    q[axis + 1] = math.sin(h)
    return q


def euler_zyx_to_quat(rx_rad: float, ry_rad: float, rz_rad: float) -> np.ndarray:
    qx = _axis_quat_np(rx_rad, 0)
    qy = _axis_quat_np(ry_rad, 1)
    qz = _axis_quat_np(rz_rad, 2)
    return quat_mul_np(qz, quat_mul_np(qy, qx))


def scaled_splat_ply(path: str, scale: float, cache_dir: str | None = None) -> str:
    """A cached copy of the 3D Gaussian splat PLY at ``path`` with ``scale`` baked in.

    Eden's Nyx env ignores ``PCDOptions.scale`` (eden#1246), so a scaled scene is rendered from a scaled
    file: positions times ``scale`` and every ``scale_*`` (log-scale) plus ``log(scale)``; rotations,
    opacities and SH are unchanged. This is the same placement Eden's gsplat renderer applies (scale about
    the splat origin, then rotate and translate). The copy is keyed by the source's path, size and mtime and
    by ``scale``; a scale of 1 returns ``path`` itself. It is written to ``cache_dir`` (``--cache-dir``),
    else to ``$XDG_CACHE_HOME`` (default ``~/.cache``) ``/robotarena360/scaled_splats``, shared across runs.
    """
    if scale == 1.0:
        return path
    if not scale > 0.0:
        raise ValueError(f"scaled_splat_ply: scale must be positive, got {scale!r} for {path}")
    from plyfile import PlyData, PlyElement

    stat = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime_ns}|{scale!r}".encode()).hexdigest()[:16]
    if cache_dir is None:
        cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        cache_dir = os.path.join(cache_home, "robotarena360", "scaled_splats")
    out = os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(path))[0]}_x{scale:.6g}_{key}.ply")
    if os.path.exists(out):
        return out
    ply = PlyData.read(path)
    vertex = ply["vertex"].data
    log_scales = [name for name in vertex.dtype.names if name.startswith("scale_")]
    missing = [name for name in ("x", "y", "z") if name not in vertex.dtype.names]
    if missing or not log_scales:
        raise ValueError(
            f"{path} is not a Gaussian splat PLY the scale can be baked into: "
            f"vertex properties {list(vertex.dtype.names)} lack {missing or 'scale_*'}."
        )
    scaled = vertex.copy()
    for name in ("x", "y", "z"):
        scaled[name] = vertex[name] * scale
    for name in log_scales:
        scaled[name] = vertex[name] + math.log(scale)
    elements = [PlyElement.describe(scaled, "vertex")] + [el for el in ply.elements if el.name != "vertex"]
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{out}.tmp{os.getpid()}"
    PlyData(elements, text=ply.text, byte_order=ply.byte_order).write(tmp)
    os.replace(tmp, out)
    print(f"[render] baked scene scale {scale:.6g} into {out}")
    return out


def apply_relative_transform_to_quat(orig_quat: np.ndarray, rz_rad: float,
                                     rx_rad: float = 0.0, ry_rad: float = 0.0) -> tuple:
    """Compose ``q_z · q_y · q_x · orig_quat``. With rx=ry=0 this collapses to a pure Z rotation."""
    if rx_rad == 0.0 and ry_rad == 0.0:
        q_rel = quat_z_rot(rz_rad)
    else:
        q_rel = euler_zyx_to_quat(rx_rad, ry_rad, rz_rad)
    q_new = quat_mul_np(q_rel, np.asarray(orig_quat, dtype=np.float64))
    return tuple(float(v) for v in q_new)


def rot_matrix_to_wxyz(R: np.ndarray) -> tuple:
    quat_xyzw = ScipyRotation.from_matrix(R).as_quat()
    return (float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]))


# ---------------------------------------------------------------------------
# Reprojection helper
# ---------------------------------------------------------------------------
def reproject_to_plane(
    X_world: np.ndarray,
    K: np.ndarray,
    T_world2cam: np.ndarray,
    z_plane: float,
) -> tuple[np.ndarray, float]:
    X_world = np.asarray(X_world, dtype=np.float64).reshape(3)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    T_world2cam = np.asarray(T_world2cam, dtype=np.float64).reshape(4, 4)
    R = T_world2cam[:3, :3]
    t = T_world2cam[:3, 3]

    X_cam = R @ X_world + t
    u_h = K @ X_cam
    u = u_h[:2] / u_h[2]

    u_homo = np.array([u[0], u[1], 1.0])
    ray_cam = np.linalg.inv(K) @ u_homo
    ray_world = R.T @ ray_cam
    cam_center_world = -R.T @ t

    if abs(ray_world[2]) < 1e-12:
        raise ValueError("Ray is parallel to the z-plane; intersection undefined.")
    t_scalar = (z_plane - cam_center_world[2]) / ray_world[2]
    X_new = cam_center_world + t_scalar * ray_world

    Z_orig = (R @ X_world + t)[2]
    Z_new  = (R @ X_new  + t)[2]
    scale_factor = Z_new / Z_orig

    return X_new, scale_factor


def fitted_plane_top_z(descriptor_path: str | None) -> float | None:
    """Return the top-face z of the selected plane-fit box, or None."""
    if not descriptor_path or not os.path.exists(descriptor_path):
        return None
    with open(descriptor_path) as f:
        selected = json.load(f).get("selected")
    if not selected:
        return None
    center = np.asarray(selected["center"], dtype=np.float64).reshape(3)
    size = np.asarray(selected["size"], dtype=np.float64).reshape(3)
    quat = selected.get("quat_wxyz")
    if quat is None:
        return float(center[2]) + 0.5 * float(size[2])

    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    quat_norm = float(np.linalg.norm(quat))
    if quat_norm <= 0.0:
        return float(center[2]) + 0.5 * float(size[2])
    quat = quat / quat_norm
    rot = ScipyRotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
    half = 0.5 * size
    corners_local = np.array(
        [
            [sx * half[0], sy * half[1], sz * half[2]]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    corners_world = corners_local @ rot.T + center[None, :]
    return float(corners_world[:, 2].max())


def footprint_top_z(descriptor_path: str | None, role: str) -> float | None:
    """Return the actual top-vertex z for one v2 footprint role."""
    if not descriptor_path or not os.path.exists(descriptor_path):
        return None
    with open(descriptor_path, encoding="utf-8") as handle:
        selected = json.load(handle).get("selected") or {}
    footprint = (selected.get("footprints") or {}).get(str(role)) or {}
    vertices = np.asarray(footprint.get("vertices_world") or [], dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) == 0:
        return None
    finite_z = vertices[:, 2][np.isfinite(vertices[:, 2])]
    return float(finite_z.max()) if len(finite_z) else None


def object_support_plane_z(
    operation_surface_path: str | None,
    receiver_path: str | None,
    *,
    reference_offset: float,
    fallback: float,
) -> tuple[float, float | None, float | None]:
    """Resolve object placement against both the reference and lifted v2 collider."""
    reference_top = fitted_plane_top_z(operation_surface_path)
    physics_top = footprint_top_z(receiver_path, "physics")
    candidates = [float(fallback)]
    if reference_top is not None:
        candidates.append(float(reference_top) + float(reference_offset))
    if physics_top is not None:
        candidates.append(float(physics_top))
    return max(candidates), reference_top, physics_top


def externalize_glb_embedded_textures_for_nyx(
    glb_path: str,
    cache_dir: str,
    *,
    texture_brightness: float = 1.0,
    texture_saturation: float = 1.0,
    texture_gamma: float = 1.0,
) -> str:
    """Return a cached glTF with embedded GLB images written as external files."""
    if not glb_path.lower().endswith(".glb"):
        return glb_path
    try:
        stat = os.stat(glb_path)
        cache_key = hashlib.sha1(
            (
                f"{os.path.abspath(glb_path)}:{stat.st_size}:{stat.st_mtime_ns}:"
                f"brightness={texture_brightness:.4f}:"
                f"saturation={texture_saturation:.4f}:"
                f"gamma={texture_gamma:.4f}"
            ).encode("utf-8")
        ).hexdigest()[:16]
        base_name = os.path.splitext(os.path.basename(glb_path))[0]
        out_dir = os.path.join(cache_dir, f"{base_name}_{cache_key}")
        out_gltf = os.path.join(out_dir, f"{base_name}.gltf")
        if os.path.exists(out_gltf):
            return out_gltf

        with open(glb_path, "rb") as handle:
            magic, version, _length = struct.unpack("<4sII", handle.read(12))
            if magic != b"glTF" or version != 2:
                return glb_path
            json_len, json_type = struct.unpack("<I4s", handle.read(8))
            if json_type != b"JSON":
                return glb_path
            gltf = json.loads(handle.read(json_len).decode("utf-8"))
            bin_blob = b""
            while True:
                header = handle.read(8)
                if not header:
                    break
                chunk_len, chunk_type = struct.unpack("<I4s", header)
                chunk_data = handle.read(chunk_len)
                if chunk_type == b"BIN\x00":
                    bin_blob = chunk_data
                    break

        images = gltf.get("images") or []
        buffer_views = gltf.get("bufferViews") or []
        embedded_images = [
            (idx, image)
            for idx, image in enumerate(images)
            if "bufferView" in image and int(image["bufferView"]) < len(buffer_views)
        ]
        if not embedded_images or not bin_blob:
            return glb_path

        os.makedirs(out_dir, exist_ok=True)
        bin_name = f"{base_name}.bin"
        with open(os.path.join(out_dir, bin_name), "wb") as handle:
            handle.write(bin_blob)

        gltf["buffers"] = [{"uri": bin_name, "byteLength": len(bin_blob)}]
        for idx, image in embedded_images:
            view = buffer_views[int(image["bufferView"])]
            start = int(view.get("byteOffset", 0))
            size = int(view["byteLength"])
            mime_type = image.get("mimeType", "image/png")
            ext = {
                "image/png": ".png",
                "image/jpeg": ".jpg",
                "image/webp": ".webp",
            }.get(mime_type, ".img")
            image_name = f"image_{idx}{ext}"
            image_path = os.path.join(out_dir, image_name)
            with open(image_path, "wb") as handle:
                handle.write(bin_blob[start : start + size])
            if (
                ext in {".png", ".jpg"}
                and (
                    abs(texture_brightness - 1.0) > 1e-6
                    or abs(texture_saturation - 1.0) > 1e-6
                    or abs(texture_gamma - 1.0) > 1e-6
                )
            ):
                try:
                    from PIL import Image, ImageEnhance

                    with Image.open(image_path) as img:
                        corrected = img.convert("RGBA" if img.mode in {"RGBA", "LA"} else "RGB")
                        if abs(texture_gamma - 1.0) > 1e-6:
                            arr = np.asarray(corrected).astype(np.float32)
                            color = arr[..., :3] / 255.0
                            arr[..., :3] = np.power(np.clip(color, 0.0, 1.0), texture_gamma) * 255.0
                            corrected = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), corrected.mode)
                        if abs(texture_saturation - 1.0) > 1e-6:
                            corrected = ImageEnhance.Color(corrected).enhance(texture_saturation)
                        if abs(texture_brightness - 1.0) > 1e-6:
                            corrected = ImageEnhance.Brightness(corrected).enhance(texture_brightness)
                        corrected.save(image_path)
                except Exception as exc:
                    print(
                        f"[nyx texture] WARNING: could not apply texture correction "
                        f"to {image_path}: {exc}"
                    )
            image.pop("bufferView", None)
            image["uri"] = image_name

        with open(out_gltf, "w", encoding="utf-8") as handle:
            json.dump(gltf, handle, separators=(",", ":"))
        print(f"[nyx texture] externalized embedded GLB textures: {glb_path} -> {out_gltf}")
        return out_gltf
    except Exception as exc:
        print(f"[nyx texture] WARNING: could not externalize textures for {glb_path}: {exc}")
        return glb_path


def cached_adjusted_image_texture_for_nyx(
    image_path: str,
    cache_dir: str | None,
    *,
    brightness: float = 1.0,
    target_aspect: float | None = None,
    target_median_srgb: tuple[float, float, float] | None = None,
) -> str:
    """Return a cropped and conservatively color-matched receiver texture."""
    needs_adjustment = (
        abs(float(brightness) - 1.0) > 1e-6
        or target_aspect is not None
        or target_median_srgb is not None
    )
    if not needs_adjustment or cache_dir is None:
        return image_path
    try:
        stat = os.stat(image_path)
        cache_key = hashlib.sha1(
            (
                f"{os.path.abspath(image_path)}:{stat.st_size}:{stat.st_mtime_ns}:"
                f"brightness={brightness:.4f}:target_aspect={target_aspect}:"
                f"target_median_srgb={target_median_srgb}"
            ).encode("utf-8")
        ).hexdigest()[:16]
        base, ext = os.path.splitext(os.path.basename(image_path))
        ext = ext if ext.lower() in {".png", ".jpg", ".jpeg"} else ".png"
        out_dir = os.path.join(cache_dir, "nyx_receiver_texture_cache")
        out_path = os.path.join(out_dir, f"{base}_{cache_key}{ext}")
        if os.path.exists(out_path):
            return out_path

        from PIL import Image, ImageEnhance

        os.makedirs(out_dir, exist_ok=True)
        with Image.open(image_path) as img:
            corrected = img.convert("RGBA" if img.mode in {"RGBA", "LA"} else "RGB")
            if target_aspect is not None and float(target_aspect) > 0.0:
                width, height = corrected.size
                source_aspect = width / max(height, 1)
                if source_aspect > float(target_aspect):
                    crop_width = max(1, int(round(height * float(target_aspect))))
                    left = (width - crop_width) // 2
                    corrected = corrected.crop((left, 0, left + crop_width, height))
                elif source_aspect < float(target_aspect):
                    crop_height = max(1, int(round(width / float(target_aspect))))
                    top = (height - crop_height) // 2
                    corrected = corrected.crop((0, top, width, top + crop_height))
            if target_median_srgb is not None:
                color = np.asarray(corrected).astype(np.float32)
                rgb = color[..., :3] / 255.0
                source_median = np.maximum(np.median(rgb.reshape(-1, 3), axis=0), 0.02)
                target = np.clip(np.asarray(target_median_srgb, dtype=np.float32), 0.0, 1.0)
                # Preserve local texture detail while avoiding unstable gains
                # when one captured channel is nearly zero.
                gain = np.clip(target / source_median, 0.70, 1.40)
                color[..., :3] = np.clip(rgb * gain[None, None, :], 0.0, 1.0) * 255.0
                corrected = Image.fromarray(np.rint(color).astype(np.uint8), corrected.mode)
            corrected = ImageEnhance.Brightness(corrected).enhance(float(brightness))
            corrected.save(out_path)
        print(
            f"[nyx texture] adjusted receiver texture brightness={brightness:.2f} "
            f"target_aspect={target_aspect} color_match={target_median_srgb is not None}: "
            f"{image_path} -> {out_path}"
        )
        return out_path
    except Exception as exc:
        print(f"[nyx texture] WARNING: could not adjust receiver texture {image_path}: {exc}")
        return image_path


# The DROID arm: the hand-less Panda, which is Eden's ``Droid`` default and what every DROID policy was
# trained on. Before Eden #1029 ``FrankaResearch3`` loaded this same model under a mislabelled
# ``arms/franka_research3/fr3.xml``; since then it loads a real FR3 (other joint limits, inertials and
# friction), so the benchmark names the Panda directly.
DROID_ARM_OPTIONS_CLASS = "FrankaEmikaPandaNoHand"

# Robot options class per Nyx material-correction profile. The corrected MJCF is a copy of the very file
# that class loads, fetched through Eden's asset store ($EDEN_ASSETS_DIR), so a corrected and an
# uncorrected run build the same robot on every machine.
NYX_MATERIAL_ROBOT_CLASSES: dict[str, str] = {
    "franka": DROID_ARM_OPTIONS_CLASS,
    "robotiq": "Robotiq2f85",
    "widowx": "WidowX250",
}


# Contact attributes of the benchmark's high-fidelity Robotiq pad box: those of the 2F85 asset's original
# ``pad_sphere`` class (MuJoCo fills the friction triple's torsional/rolling terms with 0.005 / 0.0001).
ROBOTIQ_BENCHMARK_PAD_CONTACT: dict[str, str] = {
    "mass": "1e-6",
    "friction": "0.65 0.005 0.0001",
    "condim": "3",
    "solimp": "0.95 0.99 0.001",
    "solref": "0.004 1",
    "priority": "1",
    "rgba": "0.03 0.03 0.03 1",
}


def _resolve_robot_mjcf(profile: str) -> str | None:
    """Local path of the MJCF the robot class for ``profile`` loads, downloaded if missing; ``None`` on failure."""
    robot_cls = getattr(en.robots, NYX_MATERIAL_ROBOT_CLASSES[profile])
    try:
        path = robot_cls.fetch_family_asset(robot_cls.model_fields["file"].default)
    except Exception as exc:  # noqa: BLE001 - the caller falls back to the uncorrected asset
        print(f"[nyx robot material] WARNING: could not fetch {robot_cls.__name__}'s MJCF: {exc}")
        return None
    return os.path.abspath(path) if path and os.path.exists(path) else None


def _format_xml_float(value: float) -> str:
    return f"{float(value):.6g}"


def _adjust_rgba_rgb_channels(rgba: str, *, scale: float = 1.0, gamma: float = 1.0) -> str:
    parts = rgba.split()
    if len(parts) < 3:
        return rgba
    try:
        values = [float(part) for part in parts]
    except ValueError:
        return rgba
    for idx in range(min(3, len(values))):
        channel = float(np.clip(values[idx] * scale, 0.0, 1.0))
        if abs(float(gamma) - 1.0) > 1e-6:
            channel = float(np.power(channel, float(gamma)))
        values[idx] = float(np.clip(channel, 0.0, 1.0))
    return " ".join(_format_xml_float(value) for value in values)


def _scale_xml_float_attr(element: ET.Element, attr: str, scale: float) -> None:
    if attr not in element.attrib:
        return
    try:
        value = float(element.attrib[attr])
    except ValueError:
        return
    element.set(attr, _format_xml_float(max(0.0, value * scale)))


def cached_adjusted_robot_mjcf_for_nyx(
    xml_path: str,
    cache_dir: str,
    profile: str,
    *,
    bright_material_scale: float = 0.68,
    bright_material_gamma: float = 1.25,
    dark_material_scale: float = 0.65,
    dark_material_gamma: float = 1.10,
    specular_scale: float = 0.5,
    shininess_scale: float = 0.6,
    continuous_robotiq_pads: bool = False,
) -> str:
    """Return a cached Nyx-tuned MJCF that preserves robot material assignments."""
    if not xml_path or not os.path.exists(xml_path):
        return xml_path
    try:
        stat = os.stat(xml_path)
        cache_key = hashlib.sha1(
            (
                f"v2:{os.path.abspath(xml_path)}:{stat.st_size}:{stat.st_mtime_ns}:"
                f"profile={profile}:bright={bright_material_scale:.4f}:"
                f"bright_gamma={bright_material_gamma:.4f}:"
                f"dark={dark_material_scale:.4f}:dark_gamma={dark_material_gamma:.4f}:"
                f"specular={specular_scale:.4f}:shininess={shininess_scale:.4f}:"
                f"continuous_robotiq_pads={int(continuous_robotiq_pads)}"
            ).encode("utf-8")
        ).hexdigest()[:16]
        base_name = os.path.splitext(os.path.basename(xml_path))[0]
        out_dir = os.path.join(cache_dir, "nyx_robot_material_cache", f"{base_name}_{profile}_{cache_key}")
        out_xml = os.path.join(out_dir, os.path.basename(xml_path))
        if os.path.exists(out_xml):
            return out_xml

        tree = ET.parse(xml_path)
        root = tree.getroot()

        compiler = root.find("compiler")
        if compiler is not None:
            xml_dir = os.path.dirname(os.path.abspath(xml_path))
            for attr in ("meshdir", "texturedir"):
                value = compiler.get(attr)
                if value and not os.path.isabs(value):
                    compiler.set(attr, os.path.abspath(os.path.join(xml_dir, value)))

        if profile == "franka":
            rgba_adjustments = {
                "white": (float(bright_material_scale), float(bright_material_gamma)),
                "off_white": (float(bright_material_scale), float(bright_material_gamma)),
                "dark_grey": (float(dark_material_scale), float(dark_material_gamma)),
                # The same 0.25 grey in Eden's panda_nohand.xml (the mislabelled fr3.xml called it dark_grey).
                "black": (float(dark_material_scale), float(dark_material_gamma)),
            }
        elif profile == "robotiq":
            rgba_adjustments = {
                "metal": (
                    min(1.0, max(0.75, float(bright_material_scale))),
                    float(bright_material_gamma),
                ),
                "silicone": (float(dark_material_scale), float(dark_material_gamma)),
                "black": (float(dark_material_scale), float(dark_material_gamma)),
            }
        else:
            rgba_adjustments = {}

        continuous_pad_count = 0
        if profile == "robotiq" and continuous_robotiq_pads:
            # The stock standalone 2F85 asset approximates each fingertip with
            # five 1.55 mm spheres.  The gaps between them permit a thin object
            # surface to visibly enter the pad before a contact is generated.
            # Replace each cluster with one box covering the same outer envelope.
            # Eden's asset store now ships the 2F85 with one ``pad_box`` per pad
            # instead (1.6 x 9.5 x 14.5 mm half-extents, friction 1.2). The box is
            # written with every contact attribute explicit, at the values the
            # sphere pads carried, so the benchmark's pads are the same whichever
            # pad class the asset defines; the class only supplies the parent
            # ``collision`` defaults (collision group).
            pad_classes = {
                default.get("class") for default in root.iter("default")
            } & {"pad_sphere", "pad_box"}
            pad_class_attr = (
                {"class": "pad_sphere" if "pad_sphere" in pad_classes else "pad_box"}
                if pad_classes
                else {}
            )
            for body in root.iter("body"):
                if body.get("name") not in {"left_pad", "right_pad"}:
                    continue
                pad_geoms = [geom for geom in body.findall("geom")]
                for geom in pad_geoms:
                    body.remove(geom)
                ET.SubElement(
                    body,
                    "geom",
                    {
                        **pad_class_attr,
                        "name": f"{body.get('name')}_box",
                        "type": "box",
                        "pos": "0.044258 0 0.1305",
                        "size": "0.00155 0.01055 0.01555",
                        **ROBOTIQ_BENCHMARK_PAD_CONTACT,
                    },
                )
                continuous_pad_count += 1
            if continuous_pad_count != 2:
                raise ValueError(
                    "high-fidelity Robotiq profile expected left_pad and right_pad bodies; "
                    f"updated {continuous_pad_count}"
                )

        changed_materials: list[str] = []
        for material in root.iter("material"):
            name = material.get("name", "")
            if name in rgba_adjustments and "rgba" in material.attrib:
                scale, gamma = rgba_adjustments[name]
                material.set(
                    "rgba",
                    _adjust_rgba_rgb_channels(material.attrib["rgba"], scale=scale, gamma=gamma),
                )
                changed_materials.append(name)
            _scale_xml_float_attr(material, "specular", float(specular_scale))
            _scale_xml_float_attr(material, "shininess", float(shininess_scale))
            _scale_xml_float_attr(material, "reflectance", float(specular_scale))

        os.makedirs(out_dir, exist_ok=True)
        if hasattr(ET, "indent"):
            ET.indent(tree, space="  ")
        tree.write(out_xml, encoding="utf-8", xml_declaration=False)
        changed = ", ".join(sorted(set(changed_materials))) or "none"
        print(
            "[nyx robot material] cached material-preserving MJCF "
            f"profile={profile} bright_scale={bright_material_scale:.2f} "
            f"bright_gamma={bright_material_gamma:.2f} "
            f"dark_scale={dark_material_scale:.2f} "
            f"dark_gamma={dark_material_gamma:.2f} "
            f"specular_scale={specular_scale:.2f} shininess_scale={shininess_scale:.2f} "
            f"continuous_pad_boxes={continuous_pad_count} changed_rgba={changed}: "
            f"{xml_path} -> {out_xml}"
        )
        return out_xml
    except Exception as exc:
        print(f"[nyx robot material] WARNING: could not adjust {profile} MJCF {xml_path}: {exc}")
        return xml_path


# ---------------------------------------------------------------------------
# Scene object loader
# ---------------------------------------------------------------------------
DROID_OBJECT_SOL_PARAMS = (0.002, 1.0, 0.95, 0.999, 0.001, 0.5, 2.0)
DROID_BALANCED_OBJECT_SOL_PARAMS = (0.005, 1.0, 0.95, 0.999, 0.0005, 0.5, 2.0)
# Sits between the global default the objects inherit today (constraint_timeconst
# 0.01 s) and the stiff pad parameters (0.002 s). The 5x stiffness mismatch across
# a pad/object pair is what lets a light body sink into a pad and stay there.
DROID_GRASP_OBJECT_SOL_PARAMS = (0.008, 1.0, 0.95, 0.999, 0.001, 0.5, 2.0)
OBJECT_CONTACT_SOL_PARAMS = {
    "default": None,
    "droid-grasp": DROID_GRASP_OBJECT_SOL_PARAMS,
    "droid-balanced": DROID_BALANCED_OBJECT_SOL_PARAMS,
    "droid-stiff": DROID_OBJECT_SOL_PARAMS,
}


def resolve_object_contact_sol_params(
    profile: str,
) -> tuple[float, ...] | None:
    try:
        return OBJECT_CONTACT_SOL_PARAMS[profile]
    except KeyError as exc:
        raise ValueError(f"Unknown object contact profile: {profile}") from exc


_OBJECT_ROLE_SUFFIXES = {"target", "destination"}
_OBJECT_MATERIAL_PRESETS: dict[str, tuple[str, float | None, float | None]] = {
    # label: (surface kind, metallic, roughness)
    "plastic": ("bsdf", 0.0, 0.45),
    "rough": ("bsdf", 0.0, 0.90),
    "smooth": ("bsdf", 0.0, 0.20),
    "reflective": ("bsdf", 0.0, 0.05),
    "metal": ("bsdf", 1.0, 0.25),
    "iron": ("bsdf", 1.0, 0.30),
    "aluminium": ("bsdf", 1.0, 0.22),
    "aluminum": ("bsdf", 1.0, 0.22),
    "copper": ("bsdf", 1.0, 0.20),
    "gold": ("bsdf", 1.0, 0.18),
    "glass": ("glass", 0.0, 0.05),
    "water": ("glass", 0.0, 0.08),
    "emission": ("emission", None, None),
}


@dataclass(frozen=True)
class ObjectMaterialResolution:
    """Texture-preserving visual surface selected from scene metadata."""

    raw_label: str | None
    normalized_label: str | None
    metadata_source: str | None
    status: str
    surface_kind: str | None = None
    metallic: float | None = None
    roughness: float | None = None
    fallback_reason: str | None = None
    surface: object | None = None

    def to_json_dict(self) -> dict[str, object]:
        return {
            "raw_label": self.raw_label,
            "normalized_label": self.normalized_label,
            "metadata_source": self.metadata_source,
            "status": self.status,
            "surface_kind": self.surface_kind,
            "metallic": self.metallic,
            "roughness": self.roughness,
            "fallback_reason": self.fallback_reason,
        }


def normalize_object_name(name: object) -> str:
    """Normalize semantic names while dropping dataset-only role suffixes."""
    text = re.sub(r"[^a-z0-9]+", " ", str(name or "").lower()).strip()
    tokens = text.split()
    while tokens and tokens[-1] in _OBJECT_ROLE_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


DEFAULT_OBJECT_MASS_FLOOR_KG = 0.03


def resolve_object_mass(
    phys: dict,
    *,
    mass_floor: float = DEFAULT_OBJECT_MASS_FLOOR_KG,
) -> tuple[float, float]:
    """Return ``(effective_mass, raw_mass)`` for one reconstructed object.

    Scene metadata routinely under-estimates the mass of small objects by an
    order of magnitude (droid820's blocks come back as 2-5 g). At those masses
    the contact impulse from a position-controlled gripper pad dwarfs gravity
    and the body behaves as if it were welded to the pad, so clamp to a floor.
    """
    raw_mass = float(phys.get("mass", 0.1))
    return max(raw_mass, float(mass_floor)), raw_mass


def normalize_object_material_label(label: object) -> str:
    """Normalize Gemini's coarse surface/material label."""
    return re.sub(r"[^a-z0-9]+", " ", str(label or "").lower()).strip()


def _read_object_metadata_file(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[object metadata] WARNING: could not read {path}: {exc}")
        return []
    if not isinstance(data, list):
        print(f"[object metadata] WARNING: expected a list in {path}; ignoring it")
        return []
    return [entry for entry in data if isinstance(entry, dict)]


def _entry_counts(entry: dict) -> list[int]:
    counts = entry.get("count", [])
    if isinstance(counts, (int, float, str)):
        counts = [counts]
    resolved: list[int] = []
    for count in counts:
        try:
            resolved.append(int(count))
        except (TypeError, ValueError):
            continue
    return resolved


def load_scene_object_metadata(data_dir: str) -> dict[int, dict]:
    """Resolve canonical object identities and merge richer Gemini properties.

    ``masks/result.json`` owns the segmentation index. Richer files are joined
    by normalized semantic name first, since some root-level enrichment files
    reorder their ``count`` values.
    """
    source_specs = [
        ("masks/result.json", os.path.join(data_dir, "masks", "result.json")),
        (
            "masks/physical_properties.json",
            os.path.join(data_dir, "masks", "physical_properties.json"),
        ),
        ("physical_properties.json", os.path.join(data_dir, "physical_properties.json")),
    ]
    sources = [
        (source_name, _read_object_metadata_file(path))
        for source_name, path in source_specs
    ]

    canonical_source = next(
        (
            (source_name, entries)
            for source_name, entries in sources
            if entries
        ),
        None,
    )
    if canonical_source is None:
        return {}

    canonical_name, canonical_entries = canonical_source
    resolved: dict[int, dict] = {}
    for entry in canonical_entries:
        for count in _entry_counts(entry):
            item = dict(entry)
            item["_identity_source"] = canonical_name
            item["_field_sources"] = {
                key: canonical_name
                for key in entry
                if key not in {"count", "object_name"}
            }
            item["_metadata_sources"] = [canonical_name]
            resolved[count] = item

    for source_name, entries in sources:
        if source_name == canonical_name or not entries:
            continue
        by_name: dict[str, list[dict]] = {}
        by_count: dict[int, list[dict]] = {}
        for entry in entries:
            normalized_name = normalize_object_name(entry.get("object_name"))
            if normalized_name:
                by_name.setdefault(normalized_name, []).append(entry)
            for count in _entry_counts(entry):
                by_count.setdefault(count, []).append(entry)

        for count, item in resolved.items():
            canonical_normalized = normalize_object_name(item.get("object_name"))
            candidates = by_name.get(canonical_normalized, []) if canonical_normalized else []
            match = candidates[0] if len(candidates) == 1 else None
            if match is None:
                count_candidates = by_count.get(count, [])
                if len(count_candidates) == 1:
                    candidate = count_candidates[0]
                    candidate_normalized = normalize_object_name(candidate.get("object_name"))
                    if (
                        not canonical_normalized
                        or not candidate_normalized
                        or candidate_normalized == canonical_normalized
                    ):
                        match = candidate
            if match is None:
                continue

            item["_metadata_sources"].append(source_name)
            field_sources = item["_field_sources"]
            for key, value in match.items():
                if key in {"count", "object_name"} or value is None:
                    continue
                item[key] = value
                field_sources[key] = source_name

    return resolved


def resolve_object_visual_material(
    metadata: dict,
    *,
    mode: str,
    splat_backend: str,
) -> ObjectMaterialResolution:
    """Map coarse Gemini metadata to a texture-preserving Genesis surface."""
    label_field = next(
        (
            field
            for field in ("material", "surface")
            if metadata.get(field) is not None and str(metadata[field]).strip()
        ),
        "material",
    )
    raw_label = metadata.get(label_field)
    source = (metadata.get("_field_sources") or {}).get(label_field)
    if mode == "asset":
        return ObjectMaterialResolution(
            raw_label=None if raw_label is None else str(raw_label),
            normalized_label=(
                None if raw_label is None else normalize_object_material_label(raw_label)
            ),
            metadata_source=source,
            status="asset",
            fallback_reason="object material mode is asset",
        )

    if raw_label is None or not str(raw_label).strip():
        return ObjectMaterialResolution(
            raw_label=None,
            normalized_label=None,
            metadata_source=source,
            status="asset",
            fallback_reason="material metadata is missing",
        )

    normalized = normalize_object_material_label(raw_label)
    preset = _OBJECT_MATERIAL_PRESETS.get(normalized)
    if preset is None:
        return ObjectMaterialResolution(
            raw_label=str(raw_label),
            normalized_label=normalized,
            metadata_source=source,
            status="asset",
            fallback_reason=f"unknown material label: {raw_label!r}",
        )

    surface_kind, metallic, roughness = preset
    effective_kind = surface_kind
    fallback_reason = None
    if surface_kind == "glass" and splat_backend == "nyx":
        # This installed Nyx exporter does not expose transmission/IOR. Retain
        # plausible highlights without pretending that transparency is active.
        effective_kind = "bsdf"
        fallback_reason = "Nyx glass transmission is unavailable; using opaque dielectric"

    if effective_kind == "glass":
        surface = GlassSurfaceOptions(roughness=roughness)
    elif effective_kind == "emission":
        surface = EmissionSurfaceOptions()
    else:
        surface = BSDFSurfaceOptions(metallic=metallic, roughness=roughness)

    return ObjectMaterialResolution(
        raw_label=str(raw_label),
        normalized_label=normalized,
        metadata_source=source,
        status="metadata",
        surface_kind=effective_kind,
        metallic=metallic,
        roughness=roughness,
        fallback_reason=fallback_reason,
        surface=surface,
    )


def write_object_material_manifest(
    path: str,
    *,
    mode: str,
    splat_backend: str,
    objects: dict[str, dict],
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "version": 1,
                "mode": mode,
                "splat_backend": splat_backend,
                "objects": objects,
            },
            handle,
            indent=2,
            sort_keys=True,
        )


def load_scene_objects(
    data_dir: str,
    asset_dir: str,
    z_plane: float = 0.02,
    *,
    init_collision_enabled: bool = True,
    init_collision_clearance: float = 0.005,
    object_support_clearance: float = 0.0005,
    init_collision_query: BackgroundSupportQuery | None = None,
    init_collision_fallback_support_z: float | None = None,
    init_collision_background_support_max_z: float | None = None,
    init_collision_bottom_slab: float = 0.02,
    nyx_texture_cache_dir: str | None = None,
    nyx_texture_brightness: float = 1.0,
    nyx_texture_saturation: float = 1.0,
    nyx_texture_gamma: float = 1.0,
    droid_grasp_tuning: bool | None = None,
    object_contact_profile: str = "default",
    object_collision_profile: str = "auto",
    object_collision_decimate: bool | None = None,
    object_decompose_error_threshold: float = 0.05,
    object_coacd_threshold: float = 0.03,
    object_collision_legacy_face_num: int = 1000,
    object_mass_floor: float = DEFAULT_OBJECT_MASS_FLOOR_KG,
    collision_selections_out: dict[str, ObjectCollisionSelection] | None = None,
    object_metadata_by_count: dict[int, dict] | None = None,
    object_material_mode: str = "auto",
    splat_backend: str = "legacy",
    material_resolutions_out: dict[str, dict] | None = None,
    placement_specs_out: dict[str, ObjectPlacementSpec] | None = None,
) -> tuple[dict[str, EntityOptions], dict[str, tuple]]:
    transforms_path = os.path.join(data_dir, "masks", "transformations.json")
    with open(transforms_path) as f:
        transformations = json.load(f)

    K_scene = np.load(os.path.join(data_dir, "intrinsics.npy")).astype(np.float64)
    T_w2c_scene = np.load(os.path.join(data_dir, "extrinsics.npy")).astype(np.float64).reshape(4, 4)

    if object_metadata_by_count is None:
        object_metadata_by_count = load_scene_object_metadata(data_dir)

    # Backward-compatible diagnostic override. Production uses default object
    # contact so table contact is not stiffened; Robotiq pad geoms are already
    # stiffened by the gripper preset itself.
    if droid_grasp_tuning is not None:
        object_contact_profile = "droid-stiff" if droid_grasp_tuning else "default"
    object_contact_sol_params = resolve_object_contact_sol_params(
        object_contact_profile
    )

    scene_objects: dict[str, EntityOptions] = {}
    object_quats: dict[str, tuple] = {}

    for key, attributes in transformations.items():
        count = int(key.split("_")[1])
        asset_file = os.path.join(asset_dir, key + ".glb")
        render_asset_file = asset_file

        if not os.path.exists(asset_file):
            print(f"[objects] WARNING: GLB not found, skipping — {asset_file}")
            continue
        if nyx_texture_cache_dir is not None:
            render_asset_file = externalize_glb_embedded_textures_for_nyx(
                asset_file,
                nyx_texture_cache_dir,
                texture_brightness=nyx_texture_brightness,
                texture_saturation=nyx_texture_saturation,
                texture_gamma=nyx_texture_gamma,
            )

        raw_pos = np.array(attributes["translation"], dtype=np.float64)
        try:
            pos_ra, scale_factor = reproject_to_plane(raw_pos, K_scene, T_w2c_scene, z_plane)
        except ValueError as e:
            print(f"[objects] WARNING: reprojection failed for {key}: {e}; using raw position")
            pos_ra = raw_pos
            scale_factor = 1.0

        if not np.isfinite(scale_factor) or scale_factor <= 0:
            print(f"[objects] WARNING: non-positive scale_factor={scale_factor} for {key}; skipping "
                  f"(check --z_plane and scene calibration)")
            continue
        scale = float(attributes["scale"]) * scale_factor

        R_mat = np.array(attributes["rotation"], dtype=np.float64)
        quat_wxyz = rot_matrix_to_wxyz(R_mat)
        # handle if R_mat is identity -> rotation optimization fail -> load original rotation
        if np.allclose(R_mat, np.eye(3)):
            print(f"[objects] WARNING: rotation matrix for {key} is identity; using original rotation")
        else:
            # rotation correction for optimized glb
            quat_wxyz = quat_mul_np((0.7071067811865476, -0.7071067811865476, 0.0, 0.0), quat_wxyz)
            quat_wxyz = quat_mul_np((0, 0, 0.7071, 0.7071), quat_wxyz)
            quat_wxyz = quat_mul_np(quat_wxyz, (0, 0, -0.7071, -0.7071))

        phys = object_metadata_by_count.get(count, {})
        obj_name = phys.get("object_name", key)
        mass, raw_mass = resolve_object_mass(phys, mass_floor=object_mass_floor)
        friction = float(phys.get("friction", 0.5))
        if mass > raw_mass:
            print(
                f"[objects] mass floor applied to {key}: "
                f"{raw_mass:.4f} kg -> {mass:.4f} kg"
            )
        material_resolution = resolve_object_visual_material(
            phys,
            mode=object_material_mode,
            splat_backend=splat_backend,
        )

        pos_eden_arr = np.asarray(pos_ra, dtype=np.float64).reshape(3)
        if init_collision_enabled:
            try:
                init_pos_eden_arr = pos_eden_arr.copy()
                mesh_import_rot = align_up_and_front(
                    np.asarray(DEFAULT_GLB_UP),
                    np.asarray(DEFAULT_GLB_FRONT),
                )
                (
                    vertices_world,
                    contact_points_world,
                    collision_points_world,
                    aabb_min,
                    aabb_max,
                ) = mesh_world_vertices_and_contact_points(
                    asset_file,
                    scale=scale,
                    root_pos=pos_eden_arr,
                    root_quat_wxyz=quat_wxyz,
                    mesh_import_rot=mesh_import_rot,
                    bottom_slab=init_collision_bottom_slab,
                )
                correction = corrected_init_position(
                    pos=pos_eden_arr,
                    aabb_min=aabb_min,
                    aabb_max=aabb_max,
                    background_query=init_collision_query,
                    fallback_support_z=init_collision_fallback_support_z,
                    clearance=object_support_clearance,
                    penetration_clearance=init_collision_clearance,
                    background_support_max_z=init_collision_background_support_max_z,
                    enabled=True,
                    object_vertices_world=vertices_world,
                    object_contact_points_world=contact_points_world,
                    object_collision_points_world=collision_points_world,
                    bottom_slab=init_collision_bottom_slab,
                )
                pos_eden_arr = correction.pos
                floor_lift = 0.0
                if (
                    init_collision_fallback_support_z is not None
                    and np.isfinite(init_collision_fallback_support_z)
                ):
                    object_min_z = correction.object_min_z
                    if object_min_z is None:
                        object_min_z = float(aabb_min[2])
                    applied_lift = float(pos_eden_arr[2] - init_pos_eden_arr[2])
                    current_object_min_z = float(object_min_z) + applied_lift
                    target_floor_z = (
                        float(init_collision_fallback_support_z)
                        + float(object_support_clearance)
                    )
                    floor_lift = max(0.0, target_floor_z - current_object_min_z)
                    if floor_lift > 0.0:
                        pos_eden_arr = pos_eden_arr.copy()
                        pos_eden_arr[2] += floor_lift
                if (
                    correction.lift > 0.0
                    or floor_lift > 0.0
                    or correction.support_z is not None
                ):
                    details = [
                        f"lift={correction.lift:.5f}",
                        f"support={correction.support_z if correction.support_z is not None else 'none'}",
                        f"source={correction.support_source}",
                    ]
                    if floor_lift > 0.0:
                        details.append(f"floor_lift={floor_lift:.5f}")
                        details.append(f"floor={float(init_collision_fallback_support_z):.5f}")
                    if correction.contact_vertex_count:
                        details.append(f"vertices={correction.contact_vertex_count}")
                    if correction.lateral_penetration is not None:
                        details.append(f"penetration={correction.lateral_penetration:.5f}")
                    print(f"[init-collision] {key}: " + "  ".join(details))
            except Exception as e:
                print(f"[init-collision] WARNING: failed for {key}: {e}; using uncorrected z")

        pos_eden = tuple(float(v) for v in pos_eden_arr)
        print(f"[objects] {obj_name:40s}  pos={pos_eden} quat={quat_wxyz} scale={scale:.5f}  "
              f"mass={mass}  friction={friction}  dynamics=dynamic")

        safe_key = "obj_" + key.replace("-", "_")
        object_quats[safe_key] = quat_wxyz
        if placement_specs_out is not None:
            # Captured only for --asset-init-randomization; geometry mirrors the
            # load-time collision guard so per-episode re-poses use the same mesh frame.
            try:
                placement_specs_out[safe_key] = ObjectPlacementSpec.from_asset(
                    safe_key=safe_key,
                    count=count,
                    object_name=obj_name,
                    asset_file=asset_file,
                    scale=scale,
                    base_pos=pos_eden_arr,
                    base_quat_wxyz=quat_wxyz,
                )
            except Exception as exc:
                print(
                    f"[asset-init-random] WARNING: could not capture placement geometry "
                    f"for {key}: {exc}; it will keep its optimized pose"
                )
        material_manifest = {
            "count": count,
            "object_name": obj_name,
            "asset_file": asset_file,
            "render_asset_file": render_asset_file,
            "mass": mass,
            "raw_mass": raw_mass,
            "mass_clamped": bool(mass > raw_mass),
            "friction": friction,
            "metadata_sources": list(phys.get("_metadata_sources", [])),
            **material_resolution.to_json_dict(),
        }
        if material_resolutions_out is not None:
            material_resolutions_out[safe_key] = material_manifest
        material_detail = (
            f"surface={material_resolution.surface_kind} "
            f"metallic={material_resolution.metallic} roughness={material_resolution.roughness}"
            if material_resolution.status == "metadata"
            else f"asset fallback={material_resolution.fallback_reason}"
        )
        print(
            f"[object material] {safe_key}: label={material_resolution.raw_label!r} "
            f"source={material_resolution.metadata_source or 'none'} {material_detail}"
        )

        contact_options = (
            {"default_geoms_sol_params": {".*": object_contact_sol_params}}
            if object_contact_sol_params is not None
            else {}
        )
        try:
            collision_selection = select_object_collision_profile(
                asset_file,
                requested_profile=object_collision_profile,
                inspect_quality=object_collision_profile == "auto",
                decimate_override=object_collision_decimate,
                detailed_decompose_error_threshold=object_decompose_error_threshold,
                detailed_coacd_threshold=object_coacd_threshold,
                legacy_face_num=object_collision_legacy_face_num,
            )
        except Exception as exc:
            # The asset loader will still report a useful error later if the
            # mesh itself is unreadable.  Prefer conservative collision
            # settings when quality inspection is unavailable.
            print(f"[collision profile] WARNING: inspection failed for {key}: {exc}; using legacy")
            collision_selection = ObjectCollisionSelection(
                requested_profile=object_collision_profile,
                selected_profile="legacy",
                decimate=True if object_collision_decimate is None else bool(object_collision_decimate),
                decimate_face_num=int(object_collision_legacy_face_num),
                decimate_aggressiveness=3,
                decompose_object_error_threshold=0.15,
                coacd_threshold=0.05,
                quality=MeshCollisionQuality(
                    face_count=0,
                    vertex_count=0,
                    component_count=0,
                    watertight=False,
                    degenerate_face_fraction=0.0,
                    min_extent_ratio=0.0,
                    risk_score=99,
                    reasons=("inspection-failed",),
                ),
            )
        if collision_selections_out is not None:
            collision_selections_out[safe_key] = collision_selection
        quality = collision_selection.quality
        print(
            f"[collision profile] {safe_key}: requested={object_collision_profile} "
            f"selected={collision_selection.selected_profile} decimate={collision_selection.decimate} "
            f"faces={quality.face_count} components={quality.component_count} "
            f"watertight={quality.watertight} risk={quality.risk_score} "
            f"reasons={list(quality.reasons)}"
        )
        entity_kwargs = {}
        if material_resolution.surface is not None:
            entity_kwargs["surface"] = material_resolution.surface
        scene_objects[safe_key] = EntityOptions(
            file=render_asset_file,
            scale=scale,
            default_root_pos=pos_eden,
            default_root_quat=quat_wxyz,
            is_fixed_base=False,
            convexify=True,
            decimate=collision_selection.decimate,
            decimate_face_num=collision_selection.decimate_face_num,
            decimate_aggressiveness=collision_selection.decimate_aggressiveness,
            decompose_object_error_threshold=collision_selection.decompose_object_error_threshold,
            coacd_threshold=collision_selection.coacd_threshold,
            **contact_options,
            **entity_kwargs,
        )

    return scene_objects, object_quats


def prepare_asset_init_randomization(
    args,
    *,
    parser: ArgumentParser,
    placement_specs: dict[str, ObjectPlacementSpec],
    receiver_descriptor_path: str | None,
    plane_fit_descriptor_path: str | None,
    table_top_z: float,
    support_max_z: float | None,
    robot_name: str,
    reach_cap: float | None,
    background_query: BackgroundSupportQuery | None,
    scene_name: str | None,
    scene_meta_dir: str | None,
    rec_dir: str,
) -> dict[str, object]:
    """Resolve the placement region, goal constraints and sampler config once per run."""
    if not placement_specs:
        parser.error("--asset-init-randomization: no scene objects with placement geometry were loaded.")
    try:
        region = load_placement_region(
            table_top_z=table_top_z,
            robot_name=robot_name,
            receiver_descriptor_path=receiver_descriptor_path,
            plane_fit_descriptor_path=plane_fit_descriptor_path,
            reach_min=args.asset_init_reach_min,
            reach_max=args.asset_init_reach_max,
            reach_cap=reach_cap,
        )
    except ValueError as exc:
        parser.error(f"--asset-init-randomization: {exc}")
    yaw_range_deg = args.asset_init_random_yaw_deg
    if yaw_range_deg is None:
        yaw_range_deg = 30.0 if args.asset_init_random_mode == "jitter" else 180.0
    config = RandomizationConfig(
        seed=int(args.asset_init_random_seed),
        mode=str(args.asset_init_random_mode),
        xy_range=float(args.asset_init_random_xy_range),
        cluster_radius=float(args.asset_init_cluster_radius),
        cluster_center_jitter=float(args.asset_init_cluster_center_jitter),
        yaw_range_deg=float(yaw_range_deg),
        min_gap=float(args.asset_init_random_min_gap),
        table_margin=float(args.asset_init_random_table_margin),
        max_attempts=int(args.asset_init_random_max_attempts),
        goal_margin=float(args.asset_init_goal_margin),
        support_clearance=float(args.object_support_clearance),
        penetration_clearance=float(args.init_collision_clearance),
        bottom_slab=float(args.init_collision_bottom_slab),
        support_max_z=support_max_z,
        ignore_goal_constraints=bool(args.asset_init_ignore_goal_constraints),
    )
    row_to_count = load_row_to_count(scene_meta_dir)
    goal_constraints, warnings = resolve_goal_constraints(
        scene_name, placement_specs, row_to_count=row_to_count
    )
    for line in warnings:
        print(f"[asset-init-random] WARNING: {line}")
    if background_query is None:
        print(
            "[asset-init-random] WARNING: init-collision background query unavailable; "
            "objects will be rested on the fitted z-plane only"
        )
    print(
        "[asset-init-random] enabled "
        f"mode={config.mode} seed={config.seed} xy_range={config.xy_range:.3f}m "
        f"yaw=±{config.yaw_range_deg:.1f}deg "
        f"min_gap={config.min_gap:.3f}m table_margin={config.table_margin:.3f}m "
        f"goal_margin={config.goal_margin:.3f}m objects={len(placement_specs)} "
        f"goal_constraints={len(goal_constraints)} | {region.describe()}"
    )
    for constraint, roles in goal_constraints:
        print(f"[asset-init-random] goal constraint: {constraint} -> {roles}")
    return {
        "specs": placement_specs,
        "region": region,
        "config": config,
        "rng": np.random.default_rng(config.seed),
        "background_query": background_query,
        "goal_constraints": goal_constraints,
        "records": [],
        "rec_dir": rec_dir,
    }


# ---------------------------------------------------------------------------
# Policy registry
# ---------------------------------------------------------------------------
# ``None`` marks a model whose adapter the installed Eden does not ship (see _import_optional_adapter).
POLICY_REGISTRY: dict[str, type[PolicyBase] | None] = {
    "open_pi_zero": OpenPiZeroPolicy,
    "pi":           PiPolicy,
    "molmoact":     MolmoActPolicy,
    "molmoact2":    MolmoAct2Policy,
    "gr00t":        Gr00tPolicy,
    "cosmos3":      Cosmos3Policy,
    "galaxea":      GalaxeaVlaPolicy,
    "rldx":         RldxPolicy,
}

OPTIONAL_POLICY_ADAPTER_MODULES: dict[str, str] = {
    "open_pi_zero": "eden.extensions.policies.open_pi_zero",
    "molmoact": "eden.extensions.policies.molmoact",
    "rldx": "eden.extensions.policies.rldx_1",
}


def require_policy_adapter(model: str) -> type[PolicyBase]:
    """The adapter class for ``model``, refusing a model whose Eden adapter is not installed."""
    policy_cls = POLICY_REGISTRY[model]
    if policy_cls is None:
        raise SystemExit(
            f"--model {model} needs the Eden adapter {OPTIONAL_POLICY_ADAPTER_MODULES[model]}, which the "
            f"installed Eden ({os.path.dirname(en.__file__)}) does not ship. Public Eden has no open_pi_zero, "
            "molmoact or rldx_1 adapter; install Eden from a branch that carries it to run this model."
        )
    return policy_cls

POLICY_DEFAULT_PORTS: dict[str, int] = {
    "open_pi_zero": 9010,
    "pi":           8000,
    "molmoact":     8001,
    "molmoact2":    8000,
    "gr00t":        5555,
    "cosmos3":      8000,
    # Dedicated port used by the Galaxea DROID Slurm launcher.
    "galaxea":      8040,
    # RLDX-1 ZMQ server; offset from the GR00T servers (5555/5556) so both can
    # be up at once.
    "rldx":         5557,
}

WIDOWX_ARM_DOFS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
OPEN_PI_ZERO_WIDOWX_EE_OFFSET = (0.093575, 0.0, 0.0)


def load_validated_shared_gain_profile(
    profile_json: str | None = None,
) -> FrankaArmGainProfile | None:
    """Load the gated shared calibration produced by DROID SysID.

    ``profile_json`` (``--sysid-profile-json``) takes precedence, then the
    ``DROID_SHARED_SYSID_PROFILE`` environment variable, then the historical
    in-container and workstation locations.
    """
    configured = os.environ.get("DROID_SHARED_SYSID_PROFILE")
    candidates = [
        profile_json,
        configured,
        "/workspace/project/results/droid_sysid_shared_v2/shared_sysid_v2.json",
        "/home/pangchil/user_data/Eden/results/droid_sysid_shared_v2/shared_sysid_v2.json",
    ]
    for candidate in candidates:
        if not candidate or not os.path.isfile(candidate):
            continue
        try:
            with open(candidate, encoding="utf-8") as handle:
                payload = json.load(handle)
            allow_candidate = os.environ.get("DROID_ALLOW_UNVALIDATED_SYSID") == "1"
            if payload.get("name") != "shared-sysid-v2" or (
                not payload.get("validated", False) and not allow_candidate
            ):
                print(f"[sysid] Shared profile exists but is not validated: {candidate}")
                continue
            if not payload.get("validated", False):
                print(
                    "[sysid] WARNING: using unvalidated shared-sysid-v2 candidate "
                    "for an explicit smoke test"
                )
            kp = tuple(float(value) for value in payload["kp"])
            kd = tuple(float(value) for value in payload["kd"])
            if len(kp) != 7 or len(kd) != 7:
                raise ValueError("shared gain artifact must contain seven Kp and seven Kd values")
            return FrankaArmGainProfile(
                name="shared-sysid-v2",
                kp=kp,
                kd=kd,
                source=candidate,
                action_delay_steps=int(payload.get("action_delay_steps", 0)),
            )
        except Exception as error:
            print(f"[sysid] WARNING: failed to load shared gain artifact {candidate}: {error}")
    return None


_VALIDATED_SHARED_GAIN_PROFILE = load_validated_shared_gain_profile()
if _VALIDATED_SHARED_GAIN_PROFILE is not None:
    FRANKA_ARM_GAIN_PROFILES[_VALIDATED_SHARED_GAIN_PROFILE.name] = _VALIDATED_SHARED_GAIN_PROFILE


def resolve_franka_arm_gain_profile(
    policy_name: str,
    requested_profile: str = "auto",
) -> FrankaArmGainProfile:
    profile_name = (
        "shared-sysid-v2"
        if requested_profile == "auto" and _VALIDATED_SHARED_GAIN_PROFILE is not None
        else (
            "pi-sysid"
            if requested_profile == "auto" and policy_name == "pi"
            else ("non-pi-sysid" if requested_profile == "auto" else requested_profile)
        )
    )
    try:
        profile = FRANKA_ARM_GAIN_PROFILES[profile_name]
    except KeyError as exc:
        raise ValueError(f"Unknown Franka arm gain profile: {profile_name}") from exc
    if profile.name == "shared-sysid-v3-balanced":
        print(
            "[sysid] WARNING: using shared-sysid-v3-balanced; its 50 Hz "
            "held-out comparison is strong, but the source artifact remains "
            "formally unvalidated."
        )
    return profile


def resolve_franka_receiver_delay_steps(
    *,
    requested_steps: int | None,
    profile_steps: int,
    current_50hz_timing: bool,
) -> tuple[int, str]:
    """Resolve an explicit receiver FIFO override before legacy defaults."""
    if requested_steps is not None:
        if requested_steps < 0:
            raise ValueError("Franka receiver delay must be non-negative")
        return int(requested_steps), "explicit --arm-action-delay-steps"
    if current_50hz_timing:
        return 2, "Eden/results/droid_sysid_50hz_comparison/comparison.json"
    return int(profile_steps), "gain profile"


# ``high-fidelity-eef`` is the production baseline after the August 2026
# GR00T/MolmoAct2 validation. It preserves the exterior EEF geometry at source
# resolution and uses continuous fingertip boxes. The narrower and broader
# alternatives remain available for reproducible diagnostic A/Bs.
GRIPPER_COLLISION_PROFILES: dict[str, list[str]] = {
    "pad-only": [".*pad"],
    "base-pads": ["base", ".*pad"],
    "all-except-couplers": [
        "base",
        ".*_driver",
        ".*_spring_link",
        ".*_follower",
        ".*pad",
    ],
    # Preserve the full-resolution exterior EEF collision meshes and replace
    # the sparse five-sphere fingertip approximation with a continuous box.
    # Couplers remain excluded because they are internal loop-closure members
    # and can wedge an object against the follower mesh.
    "high-fidelity-eef": [
        "base",
        ".*_driver",
        ".*_spring_link",
        ".*_follower",
        ".*pad",
    ],
    "all": [".*"],
}

# Wrist camera mounts: robot-default = the mount baked into the robot config;
# cloak-droid-mean = CLOAK silhouette-calibrated DROID mean (benchmark setting).
WRIST_CAMERA_PROFILES = ("robot-default", "cloak-droid-mean")
FRANKA_50HZ_POLICY_MODELS = {
    "pi",
    "galaxea",
    "gr00t",
    "molmoact2",
    "cosmos3",
    "rldx",
}
RLDX_DROID_ACTION_PERIOD_S = 1.0 / 10.0


def resolve_gripper_collision_patterns(profile: str) -> list[str]:
    try:
        return list(GRIPPER_COLLISION_PROFILES[profile])
    except KeyError as exc:
        raise ValueError(f"Unknown gripper collision profile: {profile}") from exc


def _yaw_mount_about_attach_z(mount: dict[str, object], yaw_deg: float) -> dict[str, object]:
    """Rotate a camera mount (offset and orientation) about its attach link's z axis."""
    if float(yaw_deg) == 0.0:
        return mount
    yaw = math.radians(float(yaw_deg))
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy, oz = (float(v) for v in mount["attach_offset"])
    q_yaw = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], dtype=np.float64)
    q_new = quat_mul_np(q_yaw, np.asarray(mount["attach_quat"], dtype=np.float64))
    return {
        **mount,
        "attach_offset": (c * ox - s * oy, s * ox + c * oy, oz),
        "attach_quat": tuple(float(v) for v in q_new),
        "mount_yaw_deg": float(yaw_deg),
    }


def resolve_wrist_camera_mount(
    robot_cfg: dict, profile: str, *, mount_yaw_deg: float = 0.0
) -> dict[str, object]:
    """Resolve a named wrist-camera mount in Eden link/camera conventions.

    ``mount_yaw_deg`` rotates the mount about the attach link's z axis, to follow a
    ``gripper_mount_yaw_deg`` override: on the real rig the camera is bolted to the gripper,
    so both turn together.
    """
    if profile == "robot-default":
        mount = {
            "profile": profile,
            "attach_entity_name": robot_cfg["wrist_attach_entity"],
            "attach_link_name": robot_cfg["wrist_attach_link"],
            "attach_offset": robot_cfg["wrist_offset"],
            "attach_quat": robot_cfg["wrist_quat"],
        }
        return _yaw_mount_about_attach_z(mount, mount_yaw_deg)
    if profile == "cloak-droid-mean":
        if robot_cfg["name"] != "franka":
            raise ValueError(
                "The cloak-droid-mean wrist profile requires the Franka DROID robot"
            )
        # Stanford-TML/CLOAK silhouette-calibrated DROID mean, already converted
        # from its FR3-flange + OpenCV convention into Eden's `attachment` link
        # + OpenGL camera convention. This conversion is shared with Eden's
        # LiftBoxRGB DROID camera configuration.
        mount = {
            "profile": profile,
            "attach_entity_name": "robot",
            "attach_link_name": "attachment",
            "attach_offset": (0.080, -0.026, 0.005), # (0.070, -0.026, 0.013)
            "attach_quat": (0.103966, 0.692961, 0.703320, 0.119734),
        }
        return _yaw_mount_about_attach_z(mount, mount_yaw_deg)
    raise ValueError(f"Unknown wrist camera profile: {profile}")


# Franka plant timing profiles: rigid step / substeps / controller decimation.
#   stable-1ms    4 ms, 4 substeps (1 ms effective), decimation 5 -> 50 Hz plant. Benchmark setting.
#   legacy-2p5ms  5 ms, 2 substeps (2.5 ms effective), decimation 13. Pre-August-2026 A/B only.
SIM_TIMING_PROFILES = ("stable-1ms", "legacy-2p5ms")


def resolve_sim_timing(
    model: str,
    robot_name: str,
    requested_substeps: int | None = None,
    timing_profile: str = "stable-1ms",
) -> tuple[float, int, int]:
    """Return ``(sim_dt, sim_substeps, decimation)`` for policy execution.

    The tuned Robotiq constraints require an effective rigid timestep no larger
    than 1 ms. Decimation is adjusted independently so adopting that constraint
    does not materially change the policy control cadence.
    """
    if timing_profile not in SIM_TIMING_PROFILES:
        raise ValueError(f"Unknown simulation timing profile: {timing_profile}")
    if robot_name == "franka" and timing_profile == "legacy-2p5ms":
        sim_dt = 0.005
        sim_substeps = 2
        decimation = 67 if model == "molmoact" else 13
    elif robot_name == "franka":
        sim_dt = 0.004
        sim_substeps = 4
        if model in FRANKA_50HZ_POLICY_MODELS:
            # Match Polaris's 50 Hz plant/controller clock. Pi's native
            # 15.625 Hz, Galaxea's 15 Hz, and the other policies' existing
            # 15.625 Hz action cadences are scheduled independently in rollout.
            decimation = 5
        else:
            decimation = 83 if model == "molmoact" else 16
    else:
        sim_dt = 0.005
        sim_substeps = 1
        if model == "molmoact":
            decimation = 67
        elif model == "open_pi_zero":
            sim_dt = 0.002
            decimation = 60
        elif model in ("gr00t", "molmoact2", "rldx"):
            decimation = 13
        else:
            sim_substeps = 2
            decimation = 13

    if requested_substeps is not None:
        if requested_substeps < 1:
            raise ValueError("--sim_substeps must be >= 1")
        sim_substeps = requested_substeps

    if (
        robot_name == "franka"
        and timing_profile == "stable-1ms"
        and sim_dt / sim_substeps > 0.001 + 1e-12
    ):
        raise ValueError(
            "Franka DROID requires --sim_substeps >= 4 so the calibrated "
            "Robotiq effective rigid timestep stays <= 0.001 s"
        )
    return sim_dt, sim_substeps, decimation


def load_droid_recorded_initial_arm_q(
    scene_data_dir: str | None,
    scene_name: str,
    scene_root: str | None = None,
) -> tuple[np.ndarray, str]:
    """Load the Franka pose at the first available frame for a DROID scene.

    Prefer the untrimmed source trajectory.  Some generated evaluation scenes
    do not retain that export, so fall back to the processed scene trajectory;
    its first row is aligned with the scene observations used by evaluation.

    With ``scene_root`` (the RobotArena360 per-scene asset folder) the untrimmed
    trajectory lives at ``<scene_root>/metadata/joints_old.npy`` and the
    processed one at ``<scene_root>/metadata/joints.npy``; there is no separate
    ``DROID_original`` export.
    """
    if scene_root is not None:
        episode_dir = os.path.join(scene_root, "metadata")
        untrimmed_path = os.path.join(episode_dir, "joints_old.npy")
        original_processed_path = os.path.join(episode_dir, "__no_frame_aligned_fallback__.npy")
        scene_processed_path = os.path.join(episode_dir, "joints.npy")
    else:
        episode_dir = os.path.join(scene_data_dir, "DROID_original", scene_name)
        untrimmed_path = os.path.join(episode_dir, "joints_old.npy")
        original_processed_path = os.path.join(episode_dir, "joints.npy")
        scene_processed_path = os.path.join(scene_data_dir, "DROID", scene_name, "joints.npy")
    path = untrimmed_path
    if not os.path.isfile(untrimmed_path):
        if os.path.isfile(original_processed_path):
            path = original_processed_path
        elif os.path.isfile(scene_processed_path):
            path = scene_processed_path
            print(
                "[robot reset] original DROID joint trajectory is absent; using "
                f"processed scene trajectory: {scene_processed_path}"
            )
        else:
            raise FileNotFoundError(
                "recorded DROID reset joints not found: expected either "
                f"{untrimmed_path}, a frame-aligned fallback at "
                f"{original_processed_path}, or the processed scene trajectory at "
                f"{scene_processed_path}. "
                "Use --droid-reset-profile generic-home to retain the old reset."
            )

    joints = np.load(path, allow_pickle=False)
    if joints.ndim != 2 or joints.shape[0] < 1 or joints.shape[1] != len(FRANKA_ARM_DOFS):
        raise ValueError(
            f"recorded DROID reset must have shape (T, {len(FRANKA_ARM_DOFS)}) "
            f"with T >= 1; got {joints.shape} from {path}"
        )

    # ``joints.npy`` is trimmed in some scene exports (for example droid1/2),
    # so it cannot safely replace the original frame-aligned trajectory merely
    # because it exists. Accept it only for exports such as droid7 where its
    # row count exactly matches the source video.
    if path == original_processed_path:
        video_path = os.path.join(episode_dir, "video1.mp4")
        video_frames = 0
        if os.path.isfile(video_path):
            import cv2

            capture = cv2.VideoCapture(video_path)
            try:
                if capture.isOpened():
                    video_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
            finally:
                capture.release()
        if video_frames < 1 or joints.shape[0] != video_frames:
            if not os.path.isfile(scene_processed_path):
                raise ValueError(
                    f"unsafe recorded DROID reset fallback: {original_processed_path} has "
                    f"{joints.shape[0]} rows but {video_path} has {video_frames} frames. "
                    "The processed joint trajectory may be temporally trimmed; use "
                    "joints_old.npy or --droid-reset-profile generic-home."
                )
            path = scene_processed_path
            joints = np.load(path, allow_pickle=False)
            if (
                joints.ndim != 2
                or joints.shape[0] < 1
                or joints.shape[1] != len(FRANKA_ARM_DOFS)
            ):
                raise ValueError(
                    f"recorded DROID reset must have shape "
                    f"(T, {len(FRANKA_ARM_DOFS)}) with T >= 1; got "
                    f"{joints.shape} from {path}"
                )
            print(
                "[robot reset] original trajectory is trimmed or its video is unavailable; "
                f"using processed scene trajectory: {scene_processed_path}"
            )
        else:
            print(
                "[robot reset] joints_old.npy is absent; using frame-aligned "
                f"joints.npy fallback ({video_frames} frames): {original_processed_path}"
            )

    initial_q = np.asarray(joints[0], dtype=np.float64)
    if not np.all(np.isfinite(initial_q)):
        raise ValueError(f"recorded DROID reset contains non-finite values: {path}")
    return initial_q, path


def build_robot(
    robot_name: str,
    policy_name: str,
    *,
    franka_initial_arm_q: np.ndarray | None = None,
    gripper_collision_profile: str = "high-fidelity-eef",
    arm_gain_profile: str = "stock",
    arm_kp_scale: float = 1.0,
    arm_kd_scale: float = 1.0,
    franka_file_override: str | None = None,
    robotiq_file_override: str | None = None,
    widowx_file_override: str | None = None,
    gripper_mount_yaw_deg: float = 0.0,
) -> dict:
    """Return a per-robot config bundle used to wire scene + cameras + policies.

    ``gripper_mount_yaw_deg`` rotates the Robotiq about the arm's ``attachment`` z axis
    (0 = Eden's stock Franka-hand-style weld). The real DROID rig mounts the gripper one
    45-degree bolt position away from it (measured on droid2 from the wrist-camera block and
    fingertip pads); the benchmark uses 45, as the GPT6 layout run did.
    """
    if robot_name == "widowx":
        widowx_kwargs = {"file": widowx_file_override} if widowx_file_override is not None else {}
        robot = en.robots.WidowX250(
            default_root_pos=(0.0, 0.028, 0.0),
            default_dofs_pos={
                "waist": -0.02014876,
                "shoulder": 0.04723017,
                "elbow": 0.22625704,
                "forearm_roll": -0.00307271,
                "wrist_angle": 1.365988,
                "wrist_rotate": -0.00168102,
                "left_finger": 0.037,
                "right_finger": -0.037,
            },
            material=RigidMaterialOptions(gravity_compensation=1.0),
            **widowx_kwargs,
        )
        return {
            "name": "widowx",
            "robot": robot,
            "gripper": None,
            "attachments": None,
            "ee_link": "gripper_link",
            "arm_dofs": list(WIDOWX_ARM_DOFS),
            "wrist_attach_entity": "robot",
            "wrist_attach_link": "gripper_link",
            "wrist_offset": (0.0, 0.0, 0.05),
            "wrist_quat": (0.5, 0.5, -0.5, -0.5),
            "gripper_entity": "robot",
            "gripper_dof": "left_finger",
            "gripper_close_pos": 0.0,
            "gripper_open_pos": 0.037,
            "weld_entity": "robot",
            "weld_link": "gripper_link",
            "weld_left_link": "left_finger_link",
            "weld_right_link": "right_finger_link",
        }
    if robot_name == "franka":
        if franka_initial_arm_q is None:
            franka_initial_arm_q = np.array(
                [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4],
                dtype=np.float64,
            )
        else:
            franka_initial_arm_q = np.asarray(franka_initial_arm_q, dtype=np.float64)
            if franka_initial_arm_q.shape != (len(FRANKA_ARM_DOFS),):
                raise ValueError(
                    "franka_initial_arm_q must contain exactly "
                    f"{len(FRANKA_ARM_DOFS)} joints; got shape {franka_initial_arm_q.shape}"
                )
            if not np.all(np.isfinite(franka_initial_arm_q)):
                raise ValueError("franka_initial_arm_q contains non-finite values")
        franka_default_dofs_pos = dict(zip(FRANKA_ARM_DOFS, franka_initial_arm_q.tolist()))
        gains = resolve_franka_arm_gain_profile(policy_name, arm_gain_profile)
        arm_kp, arm_kd = gains.scaled(
            kp_scale=arm_kp_scale,
            kd_scale=arm_kd_scale,
        )
        gripper_collision_patterns = resolve_gripper_collision_patterns(
            gripper_collision_profile
        )
        franka_kwargs = {"file": franka_file_override} if franka_file_override is not None else {}
        droid_arm_cls = getattr(en.robots, DROID_ARM_OPTIONS_CLASS)
        arm = droid_arm_cls(
            default_dofs_pos=franka_default_dofs_pos,
            # default_dofs_kp={
            #     "joint1": 679.7,
            #     "joint2": 1820,
            #     "joint3": 1179,
            #     "joint4": 1619,
            #     "joint5": 474.5,
            #     "joint6": 1596,
            #     "joint7": 929.8,
            # },
            # default_dofs_kd={
            #     "joint1": 262.1,
            #     "joint2": 600,
            #     "joint3": 394.8,
            #     "joint4": 600,
            #     "joint5": 151.7,
            #     "joint6": 453.5,
            #     "joint7": 333.4,
            # },
            default_dofs_kp=arm_kp,
            default_dofs_kd=arm_kd,
            # default_dofs_kp={
            #    "joint1": 2717.31,
            #    "joint2": 1860.41,
            #    "joint3": 3609,
            #    "joint4": 2515.26,
            #    "joint5": 190,
            #    "joint6": 2198.89,
            #    "joint7": 433.61,
            #},
            #default_dofs_kd={
            #    "joint1": 789.41,
            #    "joint2": 769.40,
            #    "joint3": 799.80,
            #    "joint4": 735.73,
            #    "joint5": 54.42,
            #    "joint6": 572.02,
            #    "joint7": 139.07,
            #},
            material=RigidMaterialOptions(gravity_compensation=1.0),
            **franka_kwargs,
        ) if policy_name in ["pi"] else droid_arm_cls(
            default_dofs_pos=franka_default_dofs_pos,
            default_dofs_kp=arm_kp,
            default_dofs_kd=arm_kd,
            material=RigidMaterialOptions(gravity_compensation=1.0),
            **franka_kwargs,
        )
        robotiq_kwargs = {"file": robotiq_file_override} if robotiq_file_override is not None else {}
        gripper = en.robots.Robotiq2f85(
            batch_fixed_verts=True,
            is_fixed_base=False,
            decimate=gripper_collision_profile != "high-fidelity-eef",
            material=RigidMaterialOptions(gravity_compensation=1.0),
            collision_link_patterns=gripper_collision_patterns,
            default_geoms_sol_params={".*pad": DROID_OBJECT_SOL_PARAMS},
            **robotiq_kwargs,
        )
        droid_kwargs = {}
        if float(gripper_mount_yaw_deg) != 0.0:
            half = 0.5 * math.radians(float(gripper_mount_yaw_deg))
            # The Robotiq's own root pose is the identity with no axis alignment, so this is the
            # gripper base orientation in the attachment frame; attach_offset stays None (its origin).
            droid_kwargs["attach_quat"] = (math.cos(half), 0.0, 0.0, math.sin(half))
            print(
                f"[robot] gripper mount yaw: {float(gripper_mount_yaw_deg):+.1f} deg about the attachment z axis"
            )
        robot = en.robots.Droid(arm=arm, gripper=gripper, **droid_kwargs)
        return {
            "name": "franka",
            "robot": robot,
            "gripper_mount_yaw_deg": float(gripper_mount_yaw_deg),
            # Droid remains first-class in the scene and expands at build time
            # into the same robot/gripper entity names and attachment weld.
            "gripper": None,
            "attachments": None,
            "composite": "Droid",
            "arm_profile": gains.name,
            "arm_profile_source": gains.source,
            "arm_kp_scale": float(arm_kp_scale),
            "arm_kd_scale": float(arm_kd_scale),
            "arm_kp": arm_kp,
            "arm_kd": arm_kd,
            "arm_action_delay_steps": int(gains.action_delay_steps),
            "gripper_collision_profile": gripper_collision_profile,
            "gripper_collision_decimate": gripper.decimate,
            "gripper_continuous_pad_boxes": gripper_collision_profile == "high-fidelity-eef",
            "collision_link_patterns": gripper_collision_patterns,
            "ee_link": "attachment",
            "arm_dofs": list(FRANKA_ARM_DOFS),
            "initial_arm_q": franka_initial_arm_q.tolist(),
            "wrist_attach_entity": "gripper",
            "wrist_attach_link": "base",
            # "wrist_offset": (0.07, -0.031, -0.074),
            # "wrist_quat": (0.0, 0.7071067811865475, 0.7071067811865476, 0.0),
            "wrist_offset": (0.031, 0.06, -0.025),
            "wrist_quat": (0.0, 0.0, 1.0, 0.0),
            "gripper_entity": "gripper",
            "gripper_dof": "left_driver_joint",
            "gripper_close_pos": 0.8,
            "gripper_open_pos": 0.0,
            "weld_entity": "gripper",
            "weld_link": "base",
            "weld_left_link": "left_pad",
            "weld_right_link": "right_pad",
        }
    raise ValueError(f"Unknown robot: {robot_name}")


def build_hold_action(
    action: dict[str, torch.Tensor],
    *,
    env,
    robot_cfg: dict,
    arm_controller_kind: str = "joint_position",
) -> dict[str, torch.Tensor]:
    """Build the command that holds the robot where it is, shaped like ``action``.

    Position controllers hold the measured joint positions while a velocity
    controller holds zero velocity. This avoids feeding position values into a
    velocity controller during a startup delay. ``task_space_delta`` (RLDX-1's
    delta-EEF setup) is zero-initialized for the same reason, and additionally
    has a different width than the arm DOFs — a 6-D task-space command, not one
    entry per joint. The gripper holds its current normalized closedness.
    """
    zero_initialized_arm = arm_controller_kind in ("velocity", "task_space_delta")
    # An absolute pose target is already valid to hold as-is (it is seeded from
    # the measured pose), so it needs neither zeroing nor a joint-vector fill.
    passthrough_arm = arm_controller_kind == "task_space_pose"
    hold = clone_action_dict(action)
    arm_entity = env.entities["robot"]
    _, arm_indices = arm_entity.find_named_dofs_idx_local(
        robot_cfg["arm_dofs"], preserve_order=True
    )
    for key in ("ee_controller", "arm_controller"):
        if key in hold and not passthrough_arm:
            if zero_initialized_arm:
                hold[key] = torch.zeros_like(hold[key])
            else:
                arm_position = arm_entity.get_dofs_pos(
                    dofs_idx_local=arm_indices
                )
                hold[key] = arm_position.to(
                    device=hold[key].device, dtype=hold[key].dtype
                ).reshape_as(hold[key])
    if "gripper_controller" in hold and "gripper" in env.entities:
        gripper_entity = env.entities["gripper"]
        _, gripper_indices = gripper_entity.find_named_dofs_idx_local(
            ["left_driver_joint", "right_driver_joint"], preserve_order=True
        )
        gripper_position = gripper_entity.get_dofs_pos(
            dofs_idx_local=gripper_indices
        )
        close_position = max(float(robot_cfg["gripper_close_pos"]), 1e-6)
        # The two Robotiq driver joints are mimic-coupled, and every policy
        # drives a single normalized closedness command, so read one joint
        # instead of reshaping both into a 1-wide controller.
        normalized_closedness = (
            float(gripper_position.reshape(-1)[0].item()) / close_position
        )
        hold["gripper_controller"] = torch.full_like(
            hold["gripper_controller"], normalized_closedness
        )
    return hold


def delayed_droid_action(
    action: dict[str, torch.Tensor],
    *,
    queue: deque,
    delay_steps: int,
    env,
    robot_cfg: dict,
    arm_controller_kind: str = "joint_position",
    metadata: dict[str, object] | None = None,
    metadata_queue: deque | None = None,
    applied_metadata_out: dict[str, object] | None = None,
) -> dict[str, torch.Tensor]:
    """Apply a receiver FIFO measured in environment control steps.

    Position controllers are initialized from measured joint positions while a
    velocity controller is initialized with zero velocity. This avoids feeding
    position values into a velocity controller during the startup delay.
    ``task_space_delta`` (RLDX-1's delta-EEF setup) is zero-initialized for the
    same reason, and additionally has a different width than the arm DOFs — a
    6-D task-space command, not one entry per joint.
    """
    if delay_steps <= 0:
        if applied_metadata_out is not None:
            applied_metadata_out.clear()
            if metadata is not None:
                applied_metadata_out.update(metadata)
        return action

    if not queue:
        hold = build_hold_action(
            action, env=env, robot_cfg=robot_cfg, arm_controller_kind=arm_controller_kind
        )
        for _ in range(delay_steps):
            queue.append(clone_action_dict(hold))
            if metadata_queue is not None:
                metadata_queue.append(None)

    queue.append(clone_action_dict(action))
    if metadata_queue is not None:
        metadata_queue.append(dict(metadata) if metadata is not None else None)
    delayed_action = queue.popleft()
    if metadata_queue is not None:
        applied_metadata = metadata_queue.popleft()
        if applied_metadata_out is not None:
            applied_metadata_out.clear()
            if applied_metadata is not None:
                applied_metadata_out.update(applied_metadata)
    return delayed_action


def assemble_scene_kwargs(
    *,
    background,
    robot,
    plane,
    scene_objects: dict,
    operation_surface_entities: dict,
    render_receiver_entities: dict,
    gripper=None,
    attachments=None,
) -> dict:
    """Build scene data with every robot attachment chain at the end.

    Genesis 1.2 requires an attached parent and child to be instantiated
    consecutively. Eden topologically sorts attachments, but a child becomes
    ready only after its parent is popped and is appended behind every root
    already in the queue. Putting the robot last among root entities therefore
    makes an expanded Droid ``robot -> gripper`` chain consecutive.
    """
    reserved_names = {"background", "plane", "robot", "gripper", "attachments_dict"}
    provided_entities = {
        **scene_objects,
        **operation_surface_entities,
        **render_receiver_entities,
    }
    collisions = reserved_names.intersection(provided_entities)
    if collisions:
        raise ValueError(f"Scene entities use reserved names: {sorted(collisions)}")

    scene_kwargs = {
        "background": background,
        "plane": plane,
        **provided_entities,
    }
    # Keep this root last. Composite expansion inserts the attached gripper
    # immediately after it; Eden's topo sort then preserves their adjacency.
    scene_kwargs["robot"] = robot
    if gripper is not None:
        scene_kwargs["gripper"] = gripper
    if attachments is not None:
        scene_kwargs["attachments_dict"] = attachments
    return scene_kwargs


def build_action_obs_options(
    model: str,
    use_wrist: bool,
    robot_cfg: dict,
    pi_droid_profile: PiDroidProfile | None = None,
    use_weld: bool = False,
    background_entity_names: list[str] | None = None,
    rldx_setup: str = "droid_eef_delta",
    rldx_action_scale: float = 0.075,
    rldx_rot_scale: float = 0.15,
    rldx_arm_route: str = "accumulated_pose",
    cosmos3_secondary_camera: str | None = None,
    galaxea_gripper_mode: str = "continuous-snap",
    galaxea_gripper_snap_threshold: float = 0.8,
    molmoact2_continuous_gripper: bool = False,
    rldx_gripper_open_threshold: float = 0.5,
    rldx_gripper_close_threshold: float = 0.5,
    rldx_gripper_hold_steps: int = 0,
):
    robot_name = robot_cfg["name"]
    ee_link = robot_cfg["ee_link"]
    arm_dofs = robot_cfg["arm_dofs"]
    gripper_entity = robot_cfg["gripper_entity"]
    gripper_dof = robot_cfg["gripper_dof"]

    if model == "open_pi_zero":
        if robot_name != "widowx":
            raise ValueError(
                "open_pi_zero is only wired for --robot widowx; use --model pi, --model molmoact, "
                "or --model gr00t for franka."
            )
        # Match examples/simpler/inference_policy_client.py: OpenPiZero Bridge
        # actions/proprio are expressed at WidowX's virtual ee_gripper_link,
        # and RobotArena accumulates deltas against the commanded target pose.
        actions = OpenPiZeroPolicy.action_options(
            entity_name="robot",
            execution_mode="pose_ik",
            ee_link_name=ee_link,
            ee_link_offset_pos=OPEN_PI_ZERO_WIDOWX_EE_OFFSET,
        )
        obs = OpenPiZeroPolicy.observation_options(
            camera_name="camera",
            entity_name="robot",
            ee_link_name=ee_link,
            gripper_dof_name=gripper_dof,
            ee_link_offset_pos=OPEN_PI_ZERO_WIDOWX_EE_OFFSET,
        )
    elif model == "pi":
        if robot_name == "widowx":
            actions = PiPolicy.action_options(
                policy_setup="widowx_bridge",
                entity_name="robot",
                ee_link_name=ee_link,
                dofs_name=arm_dofs,
                scale=0.5,
            )
            obs = PiPolicy.observation_options(
                policy_setup="widowx_bridge",
                camera_name="camera",
                entity_name="robot",
                ee_link_name=ee_link,
                gripper_dof_name=gripper_dof,
                open_gripper_pos=0.037,
                use_wrist_image=use_wrist,
                wrist_camera_name="wrist_camera",
            )
        else:  # franka via pi DroidSetup
            if pi_droid_profile is None:
                pi_droid_profile = PI_DROID_PROFILES["official_droid"]
            # droid_jointpos always drives an implicit PD; only droid picks its arm term.
            arm_kind = (
                {"arm_controller_kind": pi_droid_profile.controller}
                if pi_droid_profile.policy_setup == "droid"
                else {}
            )
            actions = PiPolicy.action_options(
                policy_setup=pi_droid_profile.policy_setup,
                arm_entity_name="robot",
                arm_dofs_name=arm_dofs,
                gripper_entity_name=gripper_entity,
                gripper_dof_name=gripper_dof,
                gripper_close_pos=robot_cfg["gripper_close_pos"],
                # The env's gripper term makes the decision; it must match build_policy's.
                gripper_threshold=pi_droid_profile.gripper_threshold,
                **arm_kind,
            )
            obs = PiPolicy.observation_options(
                policy_setup=pi_droid_profile.policy_setup,
                camera_name="camera",
                arm_entity_name="robot",
                arm_dofs_name=arm_dofs,
                gripper_entity_name=gripper_entity,
                gripper_dof_name=gripper_dof,
                gripper_close_pos=robot_cfg["gripper_close_pos"],
                use_wrist_image=use_wrist,
                wrist_camera_name="wrist_camera",
            )
    elif model == "molmoact":
        if robot_name == "widowx":
            actions = MolmoActPolicy.action_options(
                entity_name="robot",
                ee_link_name=ee_link,
                dofs_name=arm_dofs,
                scale=1.0,
            )
        else:
            actions = MolmoActPolicy.action_options(
                entity_name="robot",
                ee_link_name=ee_link,
                dofs_name=arm_dofs,
                scale=1.0,
                gripper_entity_name=gripper_entity,
                gripper_dofs_name=["left_driver_joint", "right_driver_joint"],
                open_action={"left_driver_joint": 0.0, "right_driver_joint": 0.0},
                close_action={"left_driver_joint": 0.8, "right_driver_joint": 0.8},
            )
        obs = MolmoActPolicy.observation_options(
            side_camera="camera",
            wrist_camera="wrist_camera" if use_wrist else None,
        )
    elif model == "molmoact2":
        if robot_name != "franka":
            raise ValueError(
                "molmoact2 is only wired for --robot franka (DROID Franka setup)."
            )
        if not use_wrist:
            raise ValueError(
                "molmoact2 DROID server requires both external and wrist cameras; "
                "do not pass --no_wrist with --model molmoact2."
            )
        actions = MolmoAct2Policy.action_options(
            arm_entity_name="robot",
            arm_dofs_name=arm_dofs,
            gripper_entity_name=gripper_entity,
            gripper_dof_name=gripper_dof,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
            # Must match build_policy: the env's gripper term makes the decision.
            binarize_gripper=not molmoact2_continuous_gripper,
        )
        obs = MolmoAct2Policy.observation_options(
            external_camera="camera",
            wrist_camera="wrist_camera",
            arm_entity_name="robot",
            arm_dofs_name=arm_dofs,
            gripper_entity_name=gripper_entity,
            gripper_dof_name=gripper_dof,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
        )
    elif model == "cosmos3":
        if robot_name != "franka":
            raise ValueError(
                "cosmos3 is only wired for --robot franka (DROID Franka setup)."
            )
        if not use_wrist:
            raise ValueError(
                "cosmos3 DROID server requires both external and wrist cameras; "
                "do not pass --no_wrist with --model cosmos3."
            )
        actions = Cosmos3Policy.action_options(
            arm_entity_name="robot",
            arm_dofs_name=arm_dofs,
            gripper_entity_name=gripper_entity,
            gripper_dof_name=gripper_dof,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
        )
        obs = Cosmos3Policy.observation_options(
            camera_name="camera",
            wrist_camera_name="wrist_camera",
            secondary_camera_name=cosmos3_secondary_camera,
            arm_entity_name="robot",
            arm_dofs_name=arm_dofs,
            gripper_entity_name=gripper_entity,
            gripper_dof_name=gripper_dof,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
        )
    elif model == "galaxea":
        if robot_name != "franka":
            raise ValueError(
                "galaxea is only wired for --robot franka (Droid_Franka embodiment)."
            )
        if not use_wrist:
            raise ValueError(
                "the galaxea DROID server requires both exterior and wrist cameras; "
                "do not pass --no_wrist with --model galaxea."
            )
        actions = GalaxeaVlaPolicy.action_options(
            policy_setup="droid_franka",
            arm_entity_name="robot",
            arm_dofs_name=arm_dofs,
            gripper_entity_name=gripper_entity,
            gripper_dof_name=gripper_dof,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
            # The env gripper term must decode exactly as the policy is configured
            # (check_env_gripper_term raises at policy construction otherwise).
            gripper_decode_mode=galaxea_gripper_mode,
            gripper_snap_threshold=galaxea_gripper_snap_threshold,
        )
        obs = GalaxeaVlaPolicy.observation_options(
            policy_setup="droid_franka",
            camera_name="camera",
            wrist_camera_name="wrist_camera",
            arm_entity_name="robot",
            arm_dofs_name=arm_dofs,
            gripper_entity_name=gripper_entity,
            gripper_dof_name=gripper_dof,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
        )
    elif model == "gr00t":
        if robot_name == "widowx":
            actions = Gr00tPolicy.action_options(
                policy_setup="simpler_env_widowx",
                entity_name="robot",
                ee_link_name=ee_link,
                dofs_name=arm_dofs,
                scale=0.5,
            )
            obs = Gr00tPolicy.observation_options(
                policy_setup="simpler_env_widowx",
                camera_name="camera",
                entity_name="robot",
                ee_link_name=ee_link,
                gripper_dof_name=gripper_dof,
                open_gripper_pos=0.037,
            )
        else:
            if not use_wrist:
                raise ValueError(
                    "the GR00T OXE-DROID checkpoint needs both exterior and wrist cameras "
                    "(NVIDIA's DROID client always sends wrist_image_left); "
                    "do not pass --no_wrist with --model gr00t."
                )
            actions = Gr00tPolicy.action_options(
                policy_setup="oxe_droid_relative_eef_relative_joint",
                entity_name="robot",
                arm_dofs_name=arm_dofs,
                gripper_entity_name=gripper_entity,
                gripper_dof_name=gripper_dof,
                gripper_close_pos=robot_cfg["gripper_close_pos"],
            )
            obs = Gr00tPolicy.observation_options(
                policy_setup="oxe_droid_relative_eef_relative_joint",
                camera_name="camera",
                wrist_camera_name="wrist_camera",
                entity_name="robot",
                ee_link_name=ee_link,
                arm_dofs_name=arm_dofs,
                gripper_dof_name=gripper_dof,
                gripper_entity_name=gripper_entity,
                gripper_close_pos=robot_cfg["gripper_close_pos"],
                # DROID's cartesian_position is the Panda flange (panda_link8); Eden's FR3
                # ``attachment`` is that frame rotated +135 deg about z (fr3.xml), so undo it.
                eef_tool_frame_offset_euler=(0.0, 0.0, -0.75 * math.pi),
            )
    elif model == "rldx":
        # ``droid_eef_delta`` is RLDX-1's own DROID embodiment (task-space
        # delta actions). RLDX reads Eden's raw attachment pose and converts it
        # to DROID's cartesian_position Euler frame (the Panda flange); it
        # deliberately does not reuse GR00T's rot6d correction.
        if robot_name != "franka":
            raise ValueError(
                "rldx is only wired for --robot franka (DROID Franka setup)."
            )
        actions = RldxPolicy.action_options(
            policy_setup=rldx_setup,
            entity_name="robot",
            ee_link_name=ee_link,
            arm_dofs_name=arm_dofs,
            dofs_name=arm_dofs,
            gripper_entity_name=gripper_entity,
            gripper_dof_name=gripper_dof,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
            arm_action_scale=rldx_action_scale,
            arm_rot_scale=rldx_rot_scale,
            arm_action_route=rldx_arm_route,
            # Must match build_policy: the env's gripper term makes the decision.
            gripper_open_threshold=rldx_gripper_open_threshold,
            gripper_close_threshold=rldx_gripper_close_threshold,
            gripper_hold_steps=rldx_gripper_hold_steps,
        )
        obs = RldxPolicy.observation_options(
            policy_setup=rldx_setup,
            camera_name="camera",
            wrist_camera_name="wrist_camera",
            entity_name="robot",
            ee_link_name=ee_link,
            arm_dofs_name=arm_dofs,
            gripper_dof_name=gripper_dof,
            gripper_entity_name=gripper_entity,
            gripper_close_pos=robot_cfg["gripper_close_pos"],
        )
    else:
        raise ValueError(f"Unknown model: {model}")

    if use_weld:
        ignored = list(background_entity_names or ["background", "plane"])
        if robot_cfg["weld_entity"] != "robot":
            ignored.append("robot")
        actions["welding_controller"] = ParallelJawWelding.configure(
            entity_name=robot_cfg["weld_entity"],
            ee_link_name=robot_cfg["weld_link"],
            ignore_entities_name=ignored,
            left_gripper_link_name=robot_cfg["weld_left_link"],
            right_gripper_link_name=robot_cfg["weld_right_link"],
            grasp_force_threshold=1.0,
        )

    return ActionManagerOptions(**actions), ObservationManagerOptions(**obs)


class _PolicyClockPeriodCheck:
    """Mixin for Eden's pi DROID setups: check the evaluator's policy clock in place of ``env.dt``."""

    def _check_control_period(self, policy) -> None:
        clock_period_s = policy._policy_clock_period_s
        if clock_period_s is None:
            super()._check_control_period(policy)
            return
        period_s = 1.0 / self.control_hz
        if not math.isclose(clock_period_s, period_s, rel_tol=1e-6):
            raise ValueError(
                f"PiPolicy.policy_setup={policy.policy_setup!r} executes one action row per {period_s:.6f} s, "
                f"but the evaluator's policy clock steps it every {clock_period_s:.6f} s."
            )


class _PolicyClockDroidSetup(_PolicyClockPeriodCheck, DroidSetup):
    pass


class _PolicyClockDroidJointPositionSetup(_PolicyClockPeriodCheck, DroidJointPositionSetup):
    pass


class PolicyClockPiPolicy(PiPolicy):
    """``PiPolicy`` stepped by the evaluator's ``PolicyActionClock`` instead of once per env step.

    Eden's DROID setups execute one action row per 1/15 s DROID control step and refuse an env
    whose ``env.dt`` is another period, since a plain client is stepped once per env step. The
    evaluator keeps the Franka plant at 50 Hz and steps the policy once per
    ``policy_clock_period_s`` on its separate policy clock, holding the command over the control
    ticks in between, so the setups check that period instead. With ``policy_clock_period_s=None``
    (no separate clock) Eden's ``env.dt`` check applies unchanged.
    """

    SETUP_REGISTRY = {
        **PiPolicy.SETUP_REGISTRY,
        "droid": _PolicyClockDroidSetup,
        "droid_jointpos": _PolicyClockDroidJointPositionSetup,
    }

    def __init__(self, env, options, *, policy_clock_period_s: float | None) -> None:
        # Set before PiPolicy.__init__, which builds (and so checks) the setup.
        self._policy_clock_period_s = policy_clock_period_s
        super().__init__(env=env, options=options)


# Eden client modules whose construction-time ``check_control_rate(env, control_hz=...)`` refuses an env whose
# ``env.dt`` is not the checkpoint's control period. PiPolicy's setups are handled by PolicyClockPiPolicy.
_CONTROL_RATE_CHECK_MODULES = (
    "eden.extensions.policies.molmoact2.policy",
    "eden.extensions.policies.cosmos3.policy",
    "eden.extensions.policies.galaxeavla.policy",
    "eden.extensions.policies.gr00t.setups",
)


@contextmanager
def policy_clock_control_rate(policy_clock_period_s: float | None):
    """While a client is constructed, check its control rate against the evaluator's policy clock.

    The same arrangement as ``PolicyClockPiPolicy``, for the clients whose rate check sits inside their
    ``_post_configure`` among other checks: the evaluator keeps the Franka plant at 50 Hz and steps the policy
    once per ``policy_clock_period_s``, holding its command in between, so ``env.dt`` is not the period a row
    executes for. The check still refuses a clock that is not the checkpoint's ``1 / control_hz``. With
    ``policy_clock_period_s=None`` (no separate clock) Eden's ``env.dt`` check applies unchanged.
    """
    if policy_clock_period_s is None:
        yield
        return

    def check_policy_clock(env, *, control_hz: float, subject: str, **_unused) -> None:
        period_s = 1.0 / float(control_hz)
        if not math.isclose(float(policy_clock_period_s), period_s, rel_tol=1e-6):
            raise ValueError(
                f"{subject} executes one action row per {period_s:.6f} s ({float(control_hz):g} Hz), but the "
                f"evaluator's policy clock steps it every {float(policy_clock_period_s):.6f} s. Fix the "
                "model's period in policy_action_period_s, not the client."
            )

    import importlib

    patched = []
    try:
        for module_name in _CONTROL_RATE_CHECK_MODULES:
            module = importlib.import_module(module_name)
            if hasattr(module, "check_control_rate"):
                patched.append((module, module.check_control_rate))
                module.check_control_rate = check_policy_clock
        yield
    finally:
        for module, original in patched:
            module.check_control_rate = original


def build_policy(
    model: str,
    env: SplatRLEnvBase,
    host: str,
    port: int,
    task_description: str,
    use_wrist: bool,
    timeout: float,
    robot_cfg: dict,
    pi_debug: bool = False,
    pi_droid_profile: PiDroidProfile | None = None,
    pi_droid_temporal_ensemble_steps: int = 0,
    policy_clock_period_s: float | None = None,
    molmoact2_continuous_gripper: bool = False,
    galaxea_gripper_mode: str = "continuous-snap",
    galaxea_gripper_snap_threshold: float = 0.8,
    gr00t_debug: bool = False,
    galaxea_debug: bool = False,
    rldx_gripper_open_threshold: float = 0.5,
    rldx_gripper_close_threshold: float = 0.5,
    rldx_gripper_hold_steps: int = 0,
    rldx_setup: str = "droid_eef_delta",
    rldx_arm_route: str = "accumulated_pose",
    rldx_action_scale: float = 0.075,
    rldx_rot_scale: float = 0.15,
    rldx_video_horizon: int | None = None,
    rldx_video_stride: int = 2,
    rldx_exec_horizon: int | None = None,
    rldx_debug: bool = False,
    cosmos3_secondary_camera: str | None = None,
) -> PolicyBase:
    if model == "open_pi_zero":
        return OpenPiZeroPolicy(
            env=env,
            options=OpenPiZeroPolicy.configure(
                host=host,
                port=port,
                task_description=task_description,
                request_timeout=timeout,
            ),
        )
    if model == "pi":
        if pi_droid_profile is None:
            pi_droid_profile = PI_DROID_PROFILES["official_droid"]
        pi_setup = pi_droid_profile.policy_setup if robot_cfg["name"] == "franka" else "widowx_bridge"
        # Eden's DROID setups read their velocity fields under "droid" only and refuse
        # them set off their defaults under any other setup (droid_jointpos included).
        droid_velocity_fields = (
            {
                "droid_arm_controller_kind": pi_droid_profile.controller,
                "droid_velocity_lag": pi_droid_profile.velocity_lag,
                "droid_velocity_compensation": pi_droid_profile.velocity_compensation,
            }
            if pi_setup == "droid"
            else {}
        )
        droid_fields = (
            {
                "droid_gripper_threshold": pi_droid_profile.gripper_threshold,
                "droid_debug_gripper": pi_debug,
                "pred_action_horizon": pi_droid_profile.pred_action_horizon,
                "exec_horizon": pi_droid_profile.exec_horizon,
                "chunk_temporal_ensemble_steps": pi_droid_temporal_ensemble_steps,
                # Blend only the seven arm joints. Preserve the new chunk's
                # gripper decision so smoothing cannot delay grasp transitions.
                "chunk_temporal_ensemble_dims": 7,
                **droid_velocity_fields,
            }
            if pi_setup in ("droid", "droid_jointpos")
            else {}
        )
        options = PiPolicy.configure(
            host=host,
            port=port,
            policy_setup=pi_setup,
            use_wrist_image=use_wrist,
            task_description=task_description,
            **droid_fields,
        )
        if pi_setup in ("droid", "droid_jointpos"):
            return PolicyClockPiPolicy(
                env=env, options=options, policy_clock_period_s=policy_clock_period_s
            )
        return PiPolicy(env=env, options=options)
    if model == "molmoact":
        return MolmoActPolicy(
            env=env,
            options=MolmoActPolicy.configure(
                host=host,
                port=port,
                task_description=task_description,
                request_timeout=timeout,
            ),
        )
    if model == "molmoact2":
        with policy_clock_control_rate(policy_clock_period_s):
            return MolmoAct2Policy(
                env=env,
                options=MolmoAct2Policy.configure(
                    host=host,
                    port=port,
                    task_description=task_description,
                    request_timeout=timeout,
                    binarize_gripper=not molmoact2_continuous_gripper,
                ),
            )
    if model == "cosmos3":
        with policy_clock_control_rate(policy_clock_period_s):
            return Cosmos3Policy(
                env=env,
                options=Cosmos3Policy.configure(
                    host=host,
                    port=port,
                    task_description=task_description,
                    # Cameras, arm and gripper are read from the env terms build_action_obs_options built
                    # (Eden's adapters no longer take them as options).
                    secondary_camera_name=cosmos3_secondary_camera,
                    # --cosmos3-exterior2 duplicate: repeat the calibrated exterior in the second slot.
                    duplicate_exterior_view=cosmos3_secondary_camera is None,
                    image_size=(360, 640),
                ),
            )
    if model == "galaxea":
        with policy_clock_control_rate(policy_clock_period_s):
            return GalaxeaVlaPolicy(
                env=env,
                options=GalaxeaVlaPolicy.configure(
                    host=host,
                    port=port,
                    policy_setup="droid_franka",
                    task_description=task_description,
                    ws_timeout_s=timeout,
                    # Galaxea actions remain at 15 Hz while the Franka plant runs
                    # at 50 Hz; rollout schedules the two clocks independently.
                    control_frequency=15.0,
                    # Cameras, arm and gripper come from the env terms (GalaxeaVlaPolicy.action_options /
                    # observation_options in build_action_obs_options).
                    gripper_decode_mode=galaxea_gripper_mode,
                    gripper_snap_threshold=galaxea_gripper_snap_threshold,
                    debug_gripper=galaxea_debug,
                ),
            )
    if model == "gr00t":
        gr00t_setup = (
            "oxe_droid_relative_eef_relative_joint"
            if robot_cfg["name"] == "franka"
            else "simpler_env_widowx"
        )
        with policy_clock_control_rate(policy_clock_period_s):
            return Gr00tPolicy(
                env=env,
                options=Gr00tPolicy.configure(
                    host=host,
                    port=port,
                    policy_setup=gr00t_setup,
                    # Cameras (the OXE-DROID setup always sends the wrist view), arm and gripper come from
                    # the env terms built by Gr00tPolicy.action_options / observation_options.
                    timeout_ms=int(timeout * 1000),
                    task_description=task_description,
                    # This server is a fine-tune with delta_indices=[0] (T=1).
                    # Stock OXE-DROID pretrain uses T=2 ([-15, 0]) — drop this
                    # override if pointing at the pretrain checkpoint.
                    video_horizon=1,
                    # exec_horizon: the setup default 15 = NVIDIA's open_loop_horizon. Gripper: a
                    # strict > 0.5 per executed row in the env term, as main_gr00t.py does.
                    debug_gripper=gr00t_debug,
                ),
            )
    if model == "rldx":
        return RldxPolicy(
            env=env,
            options=RldxPolicy.configure(
                host=host,
                port=port,
                policy_setup=rldx_setup,
                entity_name="robot",
                primary_camera_name="camera",
                wrist_camera_name="wrist_camera",
                use_wrist_image=use_wrist,
                timeout_ms=int(timeout * 1000),
                task_description=task_description,
                gripper_n_dofs=2,
                # Must match the served checkpoint's modality config
                # (``len(video.delta_indices)`` and its stride). None keeps the
                # setup's default — 4 frames at stride 2 for droid_eef_delta.
                arm_action_route=rldx_arm_route,
                arm_action_scale=rldx_action_scale,
                arm_rot_scale=rldx_rot_scale,
                video_horizon=rldx_video_horizon,
                video_stride=rldx_video_stride,
                exec_horizon=rldx_exec_horizon,
                gripper_open_threshold=rldx_gripper_open_threshold,
                gripper_close_threshold=rldx_gripper_close_threshold,
                gripper_hold_steps=rldx_gripper_hold_steps,
                debug_gripper=rldx_debug,
            ),
        )
    raise ValueError(f"Unknown model: {model}")


def resolve_arm_controller_kind(args, robot_cfg: dict, pi_droid_profile) -> str:
    """Name the arm command's semantics so the receiver FIFO can hold it correctly.

    ``joint_position`` holds the measured joint vector during startup;
    ``velocity`` and ``task_space_delta`` hold zeros. RLDX-1's ``droid_eef_delta``
    drives :class:`DifferentialIKController` with a 6-D task-space delta, which
    is neither the right width nor the right meaning for a joint-position hold.
    """
    if args.model == "pi" and robot_cfg["name"] == "franka":
        return pi_droid_profile.controller
    if args.model == "rldx" and args.rldx_setup == "droid_eef_delta":
        # accumulated_pose emits an absolute 7-D target pose (idempotent to
        # hold); differential_ik emits a 6-D delta (must be zeroed while held).
        return ("task_space_pose" if args.rldx_arm_route == "accumulated_pose"
                else "task_space_delta")
    return "joint_position"


def check_rldx_server_schema(policy: PolicyBase) -> None:
    """Fail fast when the RLDX-1 server's modality config contradicts the setup.

    RLDX-1 and GR00T both ship an ``OXE_DROID`` embodiment tag, but the schemas
    behind them are unrelated (different video keys, state layout and action
    space). Without this check the mismatch only surfaces on the first policy
    call — after ~70 s of scene build — as an opaque ``KeyError`` from the
    server. Ask the server what it wants and compare before the rollout starts.
    """
    setup = getattr(policy, "_setup", None)
    # eden#1244 moved the ZMQ client to the policy's transport; Eden's own _post_connect check
    # compares keys and horizons, this one also the exact delta indices.
    client = getattr(policy, "_transport", None)
    if setup is None or client is None:
        return
    try:
        cfg = client.call_endpoint("get_modality_config", None, requires_input=False)
    except Exception as exc:
        raise RuntimeError(
            "RLDX-1 schema preflight failed; refusing to start a rollout against "
            "an unreachable or incompatible server"
        ) from exc

    def _field(modality: str, name: str):
        entry = cfg.get(modality)
        body = entry.get("as_json", entry) if isinstance(entry, dict) else {}
        return body.get(name)

    server_video = list(_field("video", "modality_keys") or [])
    server_state = list(_field("state", "modality_keys") or [])
    server_action = list(_field("action", "modality_keys") or [])
    server_language = list(_field("language", "modality_keys") or [])
    server_video_indices = list(_field("video", "delta_indices") or [])
    server_state_indices = list(_field("state", "delta_indices") or [])
    server_action_indices = list(_field("action", "delta_indices") or [])
    server_video_t = len(server_video_indices)
    server_physics = {
        modality: {
            "modality_keys": list(_field(modality, "modality_keys") or []),
            "delta_indices": list(_field(modality, "delta_indices") or []),
        }
        for modality in ("tactile", "torque")
        if modality in cfg
    }
    policy._missing_physics_modalities = server_physics

    print(
        f"[policy] RLDX-1 server schema video={server_video} (T={server_video_t}) "
        f"state={server_state} action={server_action} physics={server_physics or 'none'}"
    )
    if server_physics:
        print(
            "[policy] WARNING: the served RLDX-1 checkpoint advertises physics modalities, "
            "but Eden currently sends no tactile/torque payload. The server zero-fills these "
            "missing inputs; this does not match official droid_deploy.py, which uses "
            "require_physics=True and supplies both sensor histories."
        )

    expected_video = list(getattr(setup, "_history", {}).keys())
    if expected_video and server_video and sorted(expected_video) != sorted(server_video):
        raise RuntimeError(
            f"RLDX-1 setup {policy.policy_setup!r} sends video keys {expected_video}, but the "
            f"server expects {server_video}. RLDX-1's OXE_DROID tag is not GR00T's — pick the "
            f"matching --rldx-setup (droid_eef_delta for RLDX-1's own DROID embodiment)."
        )
    expected_action = list(getattr(setup, "action_keys", ()))
    if expected_action and server_action and list(expected_action) != list(server_action):
        raise RuntimeError(
            f"RLDX-1 setup {policy.policy_setup!r} decodes action keys {expected_action}, but the "
            f"server returns {server_action}; the concatenation order would be wrong."
        )
    expected_state = list(getattr(setup, "state_keys", ()))
    if expected_state and server_state != expected_state:
        raise RuntimeError(
            f"RLDX-1 setup {policy.policy_setup!r} sends state keys {expected_state}, but the "
            f"server expects {server_state}."
        )
    expected_language = [getattr(setup, "language_key", "")]
    if expected_language[0] and server_language != expected_language:
        raise RuntimeError(
            f"RLDX-1 setup {policy.policy_setup!r} sends language key {expected_language}, but "
            f"the server expects {server_language}."
        )
    expected_video_indices = list(
        range(
            -(int(setup.video_horizon) - 1) * int(setup.video_stride),
            1,
            int(setup.video_stride),
        )
    )
    if server_video_indices != expected_video_indices:
        raise RuntimeError(
            f"RLDX-1 video indices resolve to {expected_video_indices}, but the server expects "
            f"{server_video_indices}. Match both --rldx-video-horizon and --rldx-video-stride."
        )
    if server_state_indices != [0]:
        raise RuntimeError(
            f"RLDX-1 DROID setup supplies only current state [0], but the server expects "
            f"{server_state_indices}."
        )
    expected_action_indices = list(range(int(policy.pred_action_horizon)))
    if server_action_indices != expected_action_indices:
        raise RuntimeError(
            f"RLDX-1 policy expects action indices {expected_action_indices}, but the server "
            f"advertises {server_action_indices}."
        )


class WeldFromGripperDecision:
    """Engage ``ParallelJawWelding`` exactly when the env's gripper term decides "closed".

    Clients forward the server's raw gripper scalar, and the env's gripper term decides open/close
    from it: its input convention (closedness / openness / sign / open_sign), its threshold or
    hysteresis + hold steps, and NaN = hold. The weld command is built before ``env.step``, so this
    mirrors that rule. Thresholding the raw value would weld while an openness policy opens.
    ``RobotArenaGripperController`` (open-pi-zero) closes on a positive command. In continuous mode
    the term passes closedness through, and ``threshold`` (``--weld-gripper-threshold``) keeps a
    partial-close target from engaging a weld, as before. A NaN (omitted) command is seeded from the
    physical gripper exactly as the term does (every miss under ``on_missing="measured"``, else only
    before the first command), reading the same pre-step finger position the term reads. Call
    :meth:`reset` at every episode start; the term starts open.
    """

    _INPUTS = ("closedness", "openness", "sign", "open_sign")

    def __init__(self, term, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        if not hasattr(term, "input") and type(term).__name__ == "RobotArenaGripperController":
            self.input = "robotarena"
        else:
            self.input = getattr(term, "input", None)
            if self.input not in self._INPUTS:
                raise ValueError(
                    f"--use-weld cannot follow gripper term {type(term).__name__} (input={self.input!r}); "
                    f"expected a GripperDecisionController with input in {self._INPUTS} or a "
                    "RobotArenaGripperController."
                )
            if getattr(term, "sticky_repeats", 0):
                raise ValueError("--use-weld cannot follow a sticky (Google-robot) gripper term.")
        self.scale = float(getattr(term, "scale", 1.0))
        self.term_threshold = float(getattr(term, "threshold", 0.5))
        self.open_threshold = getattr(term, "open_threshold", None)
        self.close_threshold = getattr(term, "close_threshold", None)
        self.hold_steps = int(getattr(term, "hold_steps", 0) or 0)
        self.zero_holds = bool(getattr(term, "zero_holds", False))
        self.continuous = bool(getattr(term, "continuous", False))
        self.snap_threshold = getattr(term, "snap_threshold", None)
        self.on_missing = getattr(term, "on_missing", "hold")
        self.term = term
        self.reset()

    def reset(self) -> None:
        self._closed = None
        self._hold_remaining = None
        self._seen = None

    def _closedness(self, raw: torch.Tensor) -> torch.Tensor:
        if self.input == "sign":
            return ((raw * self.scale) > 0).float()
        if self.input == "open_sign":
            return ((raw * self.scale) <= 0).float()
        if self.input == "closedness":
            return raw
        return 1.0 - raw  # openness

    def __call__(self, gripper_action) -> torch.Tensor:
        raw = torch.as_tensor(gripper_action)
        if raw.dtype == torch.bool:
            raw = raw.float() * 2.0 - 1.0  # as the term reads a bool command (sign convention)
        raw = raw[..., 0].to(torch.float32)
        if self._closed is None:
            self._closed = torch.zeros_like(raw, dtype=torch.bool)
            self._hold_remaining = torch.zeros_like(raw, dtype=torch.long)
            self._seen = torch.zeros_like(raw, dtype=torch.bool)
        prev = self._closed
        valid = ~torch.isnan(raw)
        if self.input == "robotarena":
            closed = raw > 0
        else:
            seed = ~valid if self.on_missing == "measured" else ~valid & ~self._seen
            measured = self.term._measured_closedness().to(raw.device)
            if self.input == "closedness":
                seeded = measured
            elif self.input == "openness":
                seeded = 1.0 - measured
            else:
                closed_sign = torch.where(measured > 0.5, torch.ones_like(raw), -torch.ones_like(raw))
                closed_sign = closed_sign if self.scale >= 0 else -closed_sign
                seeded = closed_sign if self.input == "sign" else -closed_sign
            raw = torch.where(seed, seeded, raw)
            valid = valid | seed
            self._seen = self._seen | valid
            closedness = self._closedness(raw)
            if self.continuous:
                cmd = closedness.clamp(0.0, 1.0)
                if self.snap_threshold is not None:
                    cmd = torch.where(cmd > self.snap_threshold, torch.ones_like(cmd), cmd)
                closed = cmd > self.threshold
            elif self.input in ("sign", "open_sign"):
                closed = closedness > 0.5
                if self.zero_holds:
                    closed = torch.where(raw == 0, prev, closed)
            elif self.open_threshold is None:
                closed = ~(raw > self.term_threshold) if self.input == "openness" else closedness > self.term_threshold
            else:
                holding = self._hold_remaining > 0
                open_now = prev & (closedness < self.open_threshold)
                close_now = ~prev & (closedness > self.close_threshold)
                closed = torch.where(holding, prev, torch.where(prev, ~open_now, close_now))
                changed = (closed != prev) & ~holding & valid
                self._hold_remaining = torch.where(holding & valid, self._hold_remaining - 1, self._hold_remaining)
                if self.hold_steps > 0:
                    self._hold_remaining = torch.where(
                        changed, torch.full_like(self._hold_remaining, self.hold_steps - 1), self._hold_remaining
                    )
        self._closed = torch.where(valid, closed, prev)
        return self._closed.unsqueeze(-1)


def check_nyx_vulkan_preflight(parser: ArgumentParser) -> None:
    """Surface common Nyx/Vulkan container problems before native code aborts."""
    vulkaninfo = shutil.which("vulkaninfo")
    nvidia_smi = shutil.which("nvidia-smi")
    vk_icd = os.environ.get("VK_ICD_FILENAMES")
    print(
        "[render] Nyx Vulkan preflight "
        f"vulkaninfo={vulkaninfo or 'missing'} "
        f"nvidia-smi={nvidia_smi or 'missing'} "
        f"VK_ICD_FILENAMES={vk_icd or '<unset>'}"
    )

    if nvidia_smi is None and not os.path.exists("/dev/dri"):
        parser.error(
            "Nyx needs a Vulkan-capable GPU device, but this process cannot see "
            "nvidia-smi or /dev/dri. In Apptainer, start the container with GPU "
            "passthrough, usually `apptainer exec --nv ...`, and make sure the "
            "host Vulkan ICD/device files are visible inside the container."
        )

    if vulkaninfo is None:
        print(
            "[render] WARNING: `vulkaninfo` is not installed, so Eden cannot "
            "validate Vulkan before Nyx initializes. If Nyx aborts with "
            "`Failed to create the device`, check Apptainer GPU passthrough "
            "(`--nv`), `VK_ICD_FILENAMES`, and the host NVIDIA Vulkan driver."
        )
        return

    result = subprocess.run(
        [vulkaninfo, "--summary"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
        check=False,
    )
    if result.returncode != 0:
        tail = "\n".join(result.stdout.strip().splitlines()[-20:])
        parser.error(
            "Nyx needs a working Vulkan device, but `vulkaninfo --summary` "
            f"failed with exit code {result.returncode}.\n"
            f"{tail}\n"
            "Likely fixes: launch Apptainer with `--nv`; expose the host NVIDIA "
            "Vulkan ICD JSON; set `VK_ICD_FILENAMES` to that ICD JSON; and verify "
            "`nvidia-smi` plus `vulkaninfo --summary` inside the container."
        )


def probe_nyx_shadow_only_visibility_support(env, entity_names: list[str]) -> None:
    """Log whether runtime entities expose plausible shadow-only visibility hooks."""
    keywords = ("shadow", "visible", "visibility", "visual", "camera", "render")
    likely_attrs: list[str] = []

    for entity_name in entity_names:
        wrapper = getattr(env, "entities", {}).get(entity_name)
        if wrapper is None:
            continue
        candidates = [
            ("wrapper", wrapper),
            ("options", getattr(wrapper, "_options", None)),
            ("genesis", getattr(wrapper, "_entity", None)),
            ("morph", getattr(wrapper, "_morph", None)),
        ]
        for label, obj in candidates:
            if obj is None:
                continue
            try:
                attrs = dir(obj)
            except Exception:
                continue
            for attr in attrs:
                low = attr.lower()
                if attr.startswith("__"):
                    continue
                if any(keyword in low for keyword in keywords):
                    likely_attrs.append(f"{entity_name}.{label}.{attr}")

    unique_attrs = sorted(set(likely_attrs))
    if unique_attrs:
        shown = ", ".join(unique_attrs[:16])
        suffix = "" if len(unique_attrs) <= 16 else f", ... (+{len(unique_attrs) - 16} more)"
        print(f"[render] Nyx shadow-only capability probe found visibility-related fields: {shown}{suffix}")
    else:
        print("[render] Nyx shadow-only capability probe found no visibility-related entity fields.")

    concrete = [
        attr
        for attr in unique_attrs
        if "shadow" in attr.lower()
        and ("camera" in attr.lower() or "visible" in attr.lower() or "visibility" in attr.lower())
    ]
    if concrete:
        print(
            "[render] Nyx shadow-only capability probe found possible shadow/camera hooks, "
            "but this evaluator does not enable them until a supported API is verified: "
            + ", ".join(concrete[:8])
        )
    else:
        print(
            "[render] Nyx shadow-only collider visibility is not supported by this installed "
            "Genesis/Nyx stack; using visible operation-surface proxy instead."
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def prefer_software_video_codec() -> None:
    """Keep Genesis' video encoder off the NVIDIA hardware encoder for episode recordings.

    Genesis picks the first working H.264 codec by test-encoding a frame on the encoder's
    background thread the moment the first frame arrives. With ``h264_nvenc`` first in its
    candidate list that probe opens an NVENC/CUDA session while the main thread is inside
    Nyx / gsplat CUDA work, and it intermittently segfaults there (fault-handler stack:
    ``video_encoder._probe_h264_codec`` on the encoder thread). libx264 has no such
    interaction and is negligible at the benchmark's resolution and framerate.
    """
    try:
        import av
        from genesis.utils import video_encoder
    except ImportError:
        return
    if "libx264" not in av.codecs_available:
        return
    video_encoder.H264_CODEC_CANDIDATES = tuple(
        codec for codec in video_encoder.H264_CODEC_CANDIDATES if not codec.endswith(("_nvenc", "_vaapi", "_qsv"))
    ) or ("libx264",)


def main(argv: list[str] | None = None):
    parser = ArgumentParser()

    # ---- Camera / scene routing (matches world_lab_pose_optimization.py) ----
    # Single root --scene_data_dir holds both metadata and assets:
    #   {scene_data_dir}/{scene_type}/{scene_name}/  → intrinsics.npy, extrinsics.npy,
    #                                                  transformations.json, lang.txt, ...
    #   {scene_data_dir}/assets/{scene_name}/         → object GLB files
    #
    # RobotArena360 asset release layout (preferred; overrides the legacy routing):
    #   {scene_root}/metadata/                        → intrinsics/extrinsics/joints/lang/masks
    #   {scene_root}/assets/                          → object GLB files
    #   {scene_root}/interactable_background_assets/  → gaussian_trimmed.ply, collider.glb
    #   {scene_root}/scene_background/                → table texture for the render proxy
    parser.add_argument("--scene-root", type=str, default=None,
                        help="RobotArena360 per-scene asset folder "
                             "(<assets_root>/<scene_name>). When set, metadata, object meshes, "
                             "the background splat/collider and the table texture are read from "
                             "its subfolders instead of --scene_data_dir / echo2.")
    parser.add_argument("--splat-dir", type=str, default=None,
                        help="Directory holding the background splat PLY and collider.glb. "
                             "Defaults to <scene-root>/interactable_background_assets when "
                             "--scene-root is set, else the Eden asset 'echo2/<scene_name>'.")
    parser.add_argument("--sysid-profile-json", type=str, default=None,
                        help="Shared DROID SysID gain profile JSON (shared_sysid_v2.json). "
                             "Overrides DROID_SHARED_SYSID_PROFILE and the built-in locations.")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Writable directory for derived caches (Nyx GLTF textures, robot "
                             "material MJCFs). Defaults to the alignment-result directory in the "
                             "legacy layout, or <rec_dir>/.cache/<scene_name> with --scene-root, so "
                             "downloaded assets are never written to.")
    parser.add_argument("--intrinsics", type=str, default=None,
                        help="Path to intrinsics.npy. Overrides --scene_name lookup if set.")
    parser.add_argument("--extrinsics", type=str, default=None,
                        help="Path to extrinsics.npy. Overrides --scene_name lookup if set.")
    parser.add_argument("--scene_name", type=str, default=None,
                        help="If set, resolve all paths from --scene_data_dir.")
    parser.add_argument("--scene_type", type=str, default="bridge",
                        choices=["bridge", "DROID", "rh20t"],
                        help="Scene type used to route into --scene_data_dir.")
    parser.add_argument("--scene_data_dir", type=str, default=None,
                        help="Root directory holding both scene metadata "
                             "({scene_data_dir}/{scene_type}/{scene_name}/) and object assets "
                             "({scene_data_dir}/{scene_name}/).")
    parser.add_argument("--splat_backend", type=str, default="legacy",
                        choices=["legacy", "nyx"],
                        help="Gaussian splat renderer backend. Legacy is the current default; "
                             "nyx uses NyxSplatEnvBase for a first-pass render trial.")
    parser.add_argument("--splat-ply-name", type=str, default="gaussian.ply",
                        help="Filename of the gaussian PLY under echo2/{scene}/. Override with a "
                             "trimmed cloud (e.g. gaussian_trimmed.ply from trim_gaussian_ply.py) "
                             "to drop floating-gaussian artifacts from the render.")
    parser.add_argument("--nyx-env-brightness", type=float, default=0.0,
                        help="Constant Nyx environment-map brightness. Lower values make splat holes less visible.")
    parser.add_argument("--nyx-spp", type=int, default=32,
                        help="Nyx path-tracing samples per pixel.")
    parser.add_argument("--nyx-max-path-depth", type=int, default=2,
                        help="Requested Nyx path depth. Calibration artifacts record whether the installed "
                             "NyxCameraOptions actually supports this setting.")
    parser.add_argument("--nyx-denoise", dest="nyx_denoise", action="store_true", default=True,
                        help="Enable the Nyx denoiser.")
    parser.add_argument("--no-nyx-denoise", dest="nyx_denoise", action="store_false",
                        help="Disable the Nyx denoiser for temporal-noise A/B tests.")
    parser.add_argument(
        "--nyx-key-light-type",
        choices=["point", "area"],
        default="point",
        help="Nyx key-light type. point is the validated fallback; area enables a soft-shadow A/B.",
    )
    parser.add_argument(
        "--nyx-area-shape",
        choices=["rectangle", "disc", "sphere", "tube"],
        default="disc",
        help="Emitter shape used when --nyx-key-light-type=area.",
    )
    parser.add_argument(
        "--nyx-area-rotation",
        type=float,
        nargs=4,
        default=(0.0, 0.0, 0.0, 1.0),
        metavar=("X", "Y", "Z", "W"),
        help="Area-light world rotation quaternion in Genesis Z-up xyzw order.",
    )
    parser.add_argument("--nyx-point-intensity", type=float, default=35.0,
                        help="Point-light intensity for Nyx-rendered rigid objects.")
    parser.add_argument("--nyx-point-x-offset", type=float, default=0.0,
                        help="Nyx point-light x offset from collider/world origin.")
    parser.add_argument("--nyx-point-y-offset", type=float, default=0.0,
                        help="Nyx point-light y offset from collider/world origin.")
    parser.add_argument("--nyx-point-z-offset", type=float, default=3.0,
                        help="Nyx point-light z offset above collider/world origin.")
    parser.add_argument("--nyx-point-shadow", dest="nyx_point_shadow",
                        action="store_true", default=True,
                        help="Enable shadows from the Nyx point light.")
    parser.add_argument("--no-nyx-point-shadow", dest="nyx_point_shadow",
                        action="store_false",
                        help="Disable shadows from the Nyx point light for visual A/B tuning.")
    parser.add_argument("--nyx-tone-mapper", type=str, default="Neutral",
                        choices=["ACES_1_3", "Neutral", "Off", "Reinhard"],
                        help="Nyx tone mapper. Neutral/Off are usually less washed out than Reinhard.")
    parser.add_argument("--nyx-texture-brightness", type=float, default=1.0,
                        help="Brightness multiplier applied to externalized Nyx object textures.")
    parser.add_argument("--nyx-texture-saturation", type=float, default=1.2,
                        help="Saturation multiplier applied to externalized Nyx object textures.")
    parser.add_argument("--nyx-texture-gamma", type=float, default=2.2,
                        help="Gamma applied to externalized Nyx object textures. Use 1.0 to disable.")
    parser.add_argument("--nyx-robot-material-correction", dest="nyx_robot_material_correction",
                        action="store_true", default=None,
                        help="Use cached Nyx-tuned robot MJCF material definitions while preserving "
                             "the original per-geom material assignments.")
    parser.add_argument("--no-nyx-robot-material-correction", dest="nyx_robot_material_correction",
                        action="store_false",
                        help="Disable Nyx robot MJCF material correction.")
    parser.add_argument("--nyx-robot-bright-material-scale", type=float, default=0.68,
                        help="RGB scale applied only to bright robot materials in the cached Nyx MJCF.")
    parser.add_argument("--nyx-robot-bright-material-gamma", type=float, default=1.25,
                        help="Gamma applied only to bright robot materials in the cached Nyx MJCF.")
    parser.add_argument("--nyx-robot-dark-material-scale", type=float, default=0.65,
                        help="RGB scale applied to dark robot materials such as Franka dark_grey.")
    parser.add_argument("--nyx-robot-dark-material-gamma", type=float, default=1.10,
                        help="Gamma applied to dark robot materials in the cached Nyx MJCF.")
    parser.add_argument("--nyx-robot-specular-scale", type=float, default=0.25,
                        help="Scale applied to robot MJCF material specular/reflectance attributes for Nyx.")
    parser.add_argument("--nyx-robot-shininess-scale", type=float, default=0.35,
                        help="Scale applied to robot MJCF material shininess attributes for Nyx.")
    parser.add_argument("--nyx-raster-ambient-scale", type=float, default=0.55,
                        help="Scale applied to Genesis rasterizer ambient light for Nyx runs.")
    parser.add_argument("--nyx-raster-directional-scale", type=float, default=0.55,
                        help="Scale applied to Genesis rasterizer directional lights for Nyx runs.")
    parser.add_argument(
        "--nyx-shadow-mode",
        choices=["off", "legacy-visible", "native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"],
        default="off",
        help="Gaussian shadow architecture. 'native-catcher' transfers Nyx's native receiver shadow onto a "
             "direct Gaussian-only background; 'plane-catcher' uses the experimental auxiliary depth map; "
             "'gaussian-depth' enables the receiver-free geometry-buffer experiment; 'gaussian-gbuffer' "
             "shadows the full-scene 2DGS G-buffer with a fitted light frustum, slope-scaled bias, "
             "bilinear PCF and PCSS penumbrae (deterministic, GPU).",
    )
    parser.add_argument("--nyx-render-operation-surface", dest="nyx_render_operation_surface",
                        action="store_true",
                        help="Render the fitted operation-surface box as a Nyx-visible tabletop proxy.")
    parser.add_argument("--no-nyx-render-operation-surface", dest="nyx_render_operation_surface",
                        action="store_false",
                        help="Disable the Nyx-visible tabletop proxy; operation-surface collision remains available.")
    parser.add_argument("--nyx-operation-surface-color", type=float, nargs=3,
                        default=(0.72, 0.48, 0.22), metavar=("R", "G", "B"),
                        help="RGB color for the Nyx-visible operation-surface proxy.")
    parser.add_argument("--nyx-operation-surface-brightness", type=float, default=1.0,
                        help="Brightness multiplier for the Nyx-visible operation-surface receiver texture.")
    parser.add_argument("--nyx-operation-surface-z-offset", type=float, default=-0.002,
                        help="Z offset applied to the Nyx-visible operation-surface proxy to reduce z-fighting.")
    parser.add_argument("--nyx-shadow-composite", action="store_true",
                        help="Deprecated single-frame inpaint trial for hiding the Nyx render receiver. "
                             "Disabled unless --nyx-shadow-composite-unsafe-inpaint is also set.")
    parser.add_argument("--nyx-shadow-composite-unsafe-inpaint", action="store_true",
                        help="Allow the deprecated single-frame inpaint receiver composite. This can create "
                             "large tabletop/floor artifacts and should only be used for debugging.")
    parser.add_argument("--nyx-shadow-composite-strength", type=float, default=1.0,
                        help="Strength of the receiver shadow darkening applied during final-image compositing.")
    parser.add_argument(
        "--nyx-shadow-temporal-history-main",
        type=float,
        default=0.25,
        help="Previous-frame weight used to suppress fixed-camera shadow shimmer.",
    )
    parser.add_argument(
        "--nyx-shadow-temporal-history-wrist",
        type=float,
        default=0.20,
        help="Previous-frame weight used to suppress wrist-camera shadow shimmer.",
    )
    parser.add_argument("--nyx-composite-foreground-feather", type=int, default=0,
                        help="Experimental pixel radius for rejecting Nyx receiver-color mixed pixels at "
                             "the inner robot/object boundary. The default 0 uses hard segmentation, which "
                             "is safer because Nyx does not expose coverage alpha.")
    parser.add_argument(
        "--nyx-foreground-matte",
        choices=["coverage", "hard", "spill-reject"],
        default="coverage",
        help="Foreground edge compositor. coverage uses a supersampled geometric matte; hard "
             "uses integer segmentation; spill-reject preserves the legacy RGB heuristic.",
    )
    parser.add_argument(
        "--nyx-matte-scale",
        type=int,
        default=2,
        help="Resolution multiplier for the auxiliary segmentation coverage matte.",
    )
    parser.add_argument(
        "--nyx-shadow-temporal-mode",
        choices=["plane-reproject", "screen", "off"],
        default="plane-reproject",
        help="Shadow history mode. plane-reproject follows the receiver through camera motion.",
    )
    parser.add_argument(
        "--nyx-shadow-map-resolution",
        type=int,
        default=512,
        help="Resolution of the light-space depth map used by plane-catcher and gaussian-depth shadow modes.",
    )
    parser.add_argument(
        "--nyx-shadow-pcf-radius",
        type=int,
        default=3,
        help="PCF filter radius for plane-catcher/gaussian-depth shadow softening. 1=3x3, 3=7x7.",
    )
    gbuffer_group = parser.add_argument_group(
        "gaussian-gbuffer shadows",
        "Only used with --nyx-shadow-mode gaussian-gbuffer; lengths are metres.",
    )
    gbuffer_group.add_argument("--nyx-shadow-light-radius", type=float, default=0.05,
                               help="PCSS emitter radius; larger softens shadows with occluder height. 0 disables PCSS.")
    gbuffer_group.add_argument("--nyx-shadow-bias-constant", type=float, default=0.002,
                               help="Constant depth bias of the light-space shadow test.")
    gbuffer_group.add_argument("--nyx-shadow-bias-slope", type=float, default=0.004,
                               help="Slope-scaled depth bias per tan(theta) between receiver normal and light.")
    gbuffer_group.add_argument("--nyx-shadow-normal-offset", type=float, default=1.0,
                               help="Receiver offset along its normal, in shadow-map texels, before the depth test.")
    gbuffer_group.add_argument("--nyx-shadow-filter-radius", type=float, default=0.003,
                               help="Minimum world-space PCF radius (also used when PCSS is disabled).")
    gbuffer_group.add_argument("--nyx-shadow-normal-smooth", type=int, default=4,
                               help="Pixel radius of the box filter applied to receiver normals before the N.L gate "
                                    "and slope bias. 0 disables.")
    gbuffer_group.add_argument("--nyx-shadow-filter-radius-max", type=float, default=0.08,
                               help="Maximum world-space PCSS penumbra radius.")
    gbuffer_group.add_argument("--nyx-shadow-pcf-samples", type=int, default=24,
                               help="Bilinear PCF taps per receiver pixel.")
    gbuffer_group.add_argument("--nyx-shadow-blocker-samples", type=int, default=16,
                               help="PCSS blocker-search taps per receiver pixel.")
    gbuffer_group.add_argument("--nyx-shadow-pcss-search-height", type=float, default=0.6,
                               help="Assumed maximum occluder height above receivers for the blocker search.")
    gbuffer_group.add_argument("--nyx-shadow-nl-gate", type=float, nargs=2, default=(0.05, 0.25),
                               metavar=("LOW", "HIGH"),
                               help="Smoothstep on N.L below which receivers facing away from the light are left untouched.")
    gbuffer_group.add_argument("--nyx-shadow-contact-ao", type=float, default=0.0,
                               help="Optional contact-occlusion strength near occluder/receiver contact. 0 disables.")
    gbuffer_group.add_argument("--nyx-shadow-contact-ao-radius", type=float, default=0.03,
                               help="World-space search radius of the contact-occlusion term.")
    gbuffer_group.add_argument("--nyx-shadow-frustum-fit", choices=["fixed", "episode", "adaptive"],
                               default="episode",
                               help="Light-camera frustum fit: fixed keeps the 90 degree map; episode fits the "
                                    "workspace once per episode; adaptive additionally grows it mid-episode.")
    gbuffer_group.add_argument("--nyx-shadow-frustum-pad-deg", type=float, default=4.0,
                               help="Angular padding added to the fitted light frustum.")
    gbuffer_group.add_argument("--nyx-shadow-alpha-threshold", type=float, default=0.35,
                               help="Minimum 2DGS alpha for a pixel to act as a shadow receiver.")
    gbuffer_group.add_argument("--nyx-shadow-depth-edge-rel", type=float, default=0.03,
                               help="Relative depth discontinuity above which receiver pixels are rejected.")
    gbuffer_group.add_argument("--nyx-shadow-dist-reject", type=float, default=0.0,
                               help="Optional 2DGS distortion threshold for receiver rejection. 0 disables.")
    gbuffer_group.add_argument("--nyx-shadow-receiver-radius", type=float, default=1.5,
                               help="Receivers farther than this from the footprint origin stay unshadowed. 0 disables.")
    gbuffer_group.add_argument("--nyx-shadow-outside-footprint-weight", type=float, default=1.0,
                               help="Shadow weight outside the lighting polygon (1 = full shadow everywhere, 0 = polygon only).")
    gbuffer_group.add_argument("--nyx-shadow-strength-mode", choices=["manual", "nyx-match"], default="nyx-match",
                               help="manual applies --nyx-shadow-composite-strength directly; nyx-match measures how "
                                    "much Nyx's ray-traced key light darkens the proxy inside the computed shadow and "
                                    "uses strength * (1 - ratio), so the composited shadow matches the foreground lighting.")
    gbuffer_group.add_argument("--nyx-shadow-foreground-pad", type=float, default=0.01,
                               help="Receivers inside any foreground body's AABB padded by this much are never shadowed "
                                    "(hides the splat's baked object copies). Negative disables.")
    gbuffer_group.add_argument("--nyx-shadow-debug-dir", default=None,
                               help="Directory for periodic light-depth/factor/valid PNG dumps and stats JSON.")
    gbuffer_group.add_argument("--nyx-shadow-debug-every", type=int, default=25,
                               help="Frame interval of the debug dumps.")
    parser.add_argument("--nyx-shadow-composite-bg", type=str, default="auto",
                        help="Replacement RGB background for receiver pixels. 'auto' inpaints receiver "
                             "pixels from the live Nyx/Gaussian frame.")
    parser.add_argument(
        "--nyx-shadow-cache-main-background",
        dest="nyx_shadow_cache_main_background",
        action="store_true",
        default=True,
        help="Cache the clean proxy-free Gaussian pass for the fixed main camera.",
    )
    parser.add_argument(
        "--no-nyx-shadow-cache-main-background",
        dest="nyx_shadow_cache_main_background",
        action="store_false",
        help="Re-render the clean main-camera background every frame.",
    )
    parser.add_argument(
        "--nyx-table-bounce-fallback-intensity",
        type=float,
        default=0.0,
        help="Total intensity of four upward spot lights used only when the Nyx bounce probe shows "
             "that secondary diffuse bounce is ineffective. Zero disables the fallback.",
    )
    parser.add_argument(
        "--nyx-bounce-test-result-json",
        default=None,
        help="Optional JSON emitted by nyx_bounce_probe.py; its supported result is logged with the evaluation.",
    )

    # ---- Pose-optimization result routing ----
    parser.add_argument("--result", type=str, default=None,
                        help="Path to aligned_pose.npy. If unset and --scene_name is given, "
                             "defaults to optimization_results/{scene_name}/aligned_pose.npy.")
    parser.add_argument("--scene_scale", type=str, default=None,
                        help="Path to _scene_scale.npy (defaults to result stem + _scene_scale.npy).")
    parser.add_argument("--operation_surface_json", type=str, default=None,
                        help="Optional JSON descriptor from operation_surface_plan_fit.py. "
                             "When provided, instantiate its selected thin-box collider.")
    parser.add_argument("--operation_surface_render_receiver_json", type=str, default=None,
                        help="Optional render-only receiver JSON from "
                             "operation_surface_render_receiver_fit.py. Physics still uses "
                             "--operation_surface_json; Nyx visualization uses this receiver "
                             "when supplied.")
    parser.add_argument(
        "--operation-surface-collision-thickness",
        type=float,
        default=0.03,
        help="Minimum downward-only thickness (m) for the operation-surface physics collider.",
    )
    parser.add_argument(
        "--operation-surface-contact-profile",
        choices=["default", "droid-stiff"],
        default="default",
        help="Contact profile for the fixed support surface. 'default' avoids fully stiff "
             "mesh-on-mesh resting contact; 'droid-stiff' reproduces the unstable A/B baseline.",
    )
    parser.add_argument(
        "--operation-surface-physics-mode",
        choices=["auto", "legacy", "polygon", "off"],
        default="auto",
        help="Physics support geometry. auto prefers the v2 polygon when supplied; legacy uses "
             "the original fitted boxes; off leaves support to the background collider.",
    )
    parser.add_argument(
        "--object-collision-profile",
        choices=["auto", "detailed", "legacy"],
        default="detailed",
        help="Collision policy for reconstructed objects. auto inspects each mesh and uses "
             "legacy decimation only for risky topology.",
    )
    parser.add_argument(
        "--object-contact-profile",
        choices=list(OBJECT_CONTACT_SOL_PARAMS),
        default="default",
        help="Contact solver profile on reconstructed objects. default prevents stiff "
             "object-to-table contact; droid-grasp narrows the stiffness mismatch "
             "against the stiff Robotiq pads without going fully stiff; droid-balanced "
             "is an intermediate diagnostic profile; droid-stiff is retained for "
             "diagnostic A/B only.",
    )
    parser.add_argument(
        "--object-material-mode",
        choices=["auto", "asset"],
        default="auto",
        help="Visual material policy for reconstructed objects. auto maps Gemini material/surface "
             "metadata to texture-preserving Genesis PBR parameters; asset retains embedded "
             "GLB/glTF materials unchanged.",
    )
    parser.add_argument(
        "--object-collision-decimate",
        dest="object_collision_decimate",
        action="store_true",
        help="Force movable-object collision decimation on, overriding the selected profile.",
    )
    parser.add_argument(
        "--no-object-collision-decimate",
        dest="object_collision_decimate",
        action="store_false",
        help="Force movable-object collision decimation off, overriding the selected profile.",
    )
    parser.add_argument(
        "--object-collision-decompose-error-threshold",
        type=float,
        default=0.05,
        help="Relative convex-hull volume error above which movable objects use convex decomposition.",
    )
    parser.add_argument(
        "--object-collision-coacd-threshold",
        type=float,
        default=0.03,
        help="CoACD accuracy threshold for movable-object collision decomposition.",
    )
    parser.add_argument(
        "--object-collision-legacy-face-num",
        type=int,
        default=1000,
        help="Target face count for objects automatically assigned the stable legacy profile.",
    )
    parser.add_argument(
        "--object-mass-floor",
        type=float,
        default=DEFAULT_OBJECT_MASS_FLOOR_KG,
        help="Lower bound (kg) applied to masses read from physical_properties.json. "
             "That metadata can under-estimate small objects by an order of magnitude, "
             "and near-massless bodies get stuck to gripper pads. 0 disables the floor.",
    )

    parser.add_argument("--z_plane", type=float, default=0.02,
                        help="z-plane height (m) used by reproject_to_plane (matches default_test.py). "
                             "Only used as a fallback when no plane-fit JSON is available.")
    parser.add_argument("--z_plane_offset", type=float, default=0.02,
                        help="Offset (m) added above the fitted plane-fit box top "
                             "to form the reproject_to_plane z-plane.")
    parser.add_argument("--init-collision-correction", dest="init_collision_correction",
                        action="store_true",
                        help="Lift loaded objects along z to clear the background collider before sim init.")
    parser.add_argument("--no-init-collision-correction", dest="init_collision_correction",
                        action="store_false",
                        help="Disable pre-init z lifting for loaded objects.")
    parser.add_argument("--init-collision-clearance", type=float, default=0.005,
                        help="Extra z clearance (m) used to escape actual background penetration.")
    parser.add_argument(
        "--object-support-clearance",
        type=float,
        default=0.0005,
        help="Small resting gap (m) above a support surface. This is intentionally separate "
             "from obstacle clearance to prevent objects dropping onto the table.",
    )
    parser.add_argument("--init-collision-footprint-margin", type=float, default=0.015,
                        help="XY footprint expansion (m) when querying background support.")
    parser.add_argument("--init-collision-surface-normal-z", type=float, default=0.75,
                        help="Minimum upward normal z component for treating background triangles as support.")
    parser.add_argument("--init-collision-bottom-slab", type=float, default=0.02,
                        help="Object bottom slab thickness (m) for vertex raycast support/collision tests.")
    # ---- Asset initialization randomization (opt-in; default off) ----
    parser.add_argument(
        "--asset-init-randomization",
        action="store_true",
        help="Re-sample scene-object initial poses every episode: yaw-only rotation on top "
             "of the optimized upright pose plus a bounded XY shift, constrained to the "
             "fitted table top, the robot reach annulus, no object overlap, and per-scene "
             "goal-region avoidance (the task must not already be solved at t0).",
    )
    parser.add_argument("--asset-init-random-mode", type=str, default="cluster",
                        choices=list(SAMPLING_MODES),
                        help="cluster: XY uniform within --asset-init-cluster-radius of the original "
                             "layout's centroid (objects freely rearranged inside the working area); "
                             "table: uniform over the whole reachable table; shuffle: deal the "
                             "optimized positions to a random permutation, then jitter; jitter: "
                             "small disk around the optimized position.")
    parser.add_argument("--asset-init-cluster-radius", type=float, default=0.20,
                        help="cluster mode: disk radius (m) around the layout centroid.")
    parser.add_argument("--asset-init-cluster-center-jitter", type=float, default=0.05,
                        help="cluster mode: per-episode random shift (m) of the layout centroid.")
    parser.add_argument("--asset-init-random-seed", type=int, default=0,
                        help="Seed for the asset-init sampler (episode poses are deterministic per seed).")
    parser.add_argument("--asset-init-random-xy-range", type=float, default=0.06,
                        help="Radius (m) of the XY disk around the optimized/dealt position "
                             "(jitter and shuffle modes; also used for off-table objects).")
    parser.add_argument("--asset-init-random-yaw-deg", type=float, default=None,
                        help="Max |yaw| perturbation (deg) about world +z. Default: 180 for table/"
                             "shuffle, 30 for jitter.")
    parser.add_argument("--asset-init-random-min-gap", type=float, default=0.02,
                        help="Minimum XY AABB separation (m) between objects.")
    parser.add_argument("--asset-init-random-table-margin", type=float, default=0.02,
                        help="Inset (m) of the object footprint from the table-top polygon.")
    parser.add_argument("--asset-init-reach-min", type=float, default=None,
                        help="Minimum distance (m) from the robot base (default: per-robot).")
    parser.add_argument("--asset-init-reach-max", type=float, default=None,
                        help="Maximum distance (m) from the robot base (default: per-robot, "
                             "capped by --collision-crop-radius when cropping is enabled).")
    parser.add_argument("--asset-init-random-max-attempts", type=int, default=200,
                        help="Rejection-sampling attempts per object before keeping its optimized pose.")
    parser.add_argument("--asset-init-goal-margin", type=float, default=0.03,
                        help="Extra clearance (m) applied to every goal-region constraint.")
    parser.add_argument("--asset-init-ignore-goal-constraints", action="store_true",
                        help="Debug: skip per-scene goal-region avoidance.")
    parser.add_argument("--collision-crop-mode", type=str, default="always",
                        choices=["always", "franka", "off"],
                        help="Crop the large background collision mesh to the robot workspace before physics build.")
    parser.add_argument("--collision-crop-radius", type=float, default=1.10,
                        help="Reachable collision crop radius around the robot base in world metres.")
    parser.add_argument("--collision-crop-z-min", type=float, default=-0.15,
                        help="Minimum world z kept by the reachable collision crop.")
    parser.add_argument("--collision-crop-z-max", type=float, default=1.45,
                        help="Maximum world z kept by the reachable collision crop.")
    parser.add_argument("--collision-crop-sides", type=int, default=24,
                        help="Number of sides used for the polygonal cylinder collision crop.")
    parser.add_argument("--collision-crop-cache-dir", type=str, default=None,
                        help="Optional directory for cached cropped collision meshes.")
    parser.add_argument(
        "--background-operation-surface-mask",
        action="store_true",
        help="Remove duplicate upward background-table faces beneath the v2 physics footprint. "
             "Enable when passive diagnostics report simultaneous support contacts.",
    )
    parser.add_argument(
        "--background-surface-mask-vertical-band",
        type=float,
        default=0.05,
        help="Maximum plane-distance (m) for background support faces removed by the footprint mask.",
    )

    # ---- VLA wiring ----
    parser.add_argument("--model", type=str, default="open_pi_zero",
                        choices=list(POLICY_REGISTRY.keys()),
                        help="VLA policy class to drive the rollout.")
    parser.add_argument("--host", type=str, default="localhost",
                        help="Policy server host.")
    parser.add_argument("--port", type=int, default=None,
                        help="Policy server port (default: per-model in POLICY_DEFAULT_PORTS).")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=60)
    parser.add_argument(
        "--render-cadence",
        choices=["control", "action"],
        default="control",
        help="Render image observations at every controller tick (control) or only at "
             "separate policy-action deadlines (action). Physics always remains at the controller rate.",
    )
    parser.add_argument("--no_wrist", dest="wrist", action="store_false",
                        help="Disable wrist camera in the observation pack.")
    parser.add_argument(
        "--wrist-camera-profile",
        choices=WRIST_CAMERA_PROFILES,
        default="cloak-droid-mean",
        help="Wrist mount calibration. cloak-droid-mean (benchmark setting) uses CLOAK's "
             "silhouette-calibrated DROID mean converted to Eden camera conventions; "
             "robot-default uses the mount baked into the robot config.",
    )
    parser.add_argument(
        "--gripper-mount-yaw-deg",
        type=float,
        default=0.0,
        help="Rotate the Robotiq weld about the arm's attachment z axis (degrees). 0 keeps Eden's "
             "stock Franka-hand-style weld; the real DROID rig sits one 45-degree bolt position away "
             "(measured on droid2; the benchmark uses 45). The wrist camera follows unless "
             "--wrist-mount-yaw-deg is given.",
    )
    parser.add_argument(
        "--wrist-mount-yaw-deg",
        type=float,
        default=None,
        help="Rotate the wrist camera mount about its attach link z axis (degrees); defaults to "
             "--gripper-mount-yaw-deg so camera and gripper turn together.",
    )
    parser.add_argument(
        "--wrist-render-scale",
        type=float,
        default=1.0,
        help="Scale factor for the wrist camera intrinsics/resolution (320x180 at 1.0). "
             "cosmos3 composes the wrist view as the full-width top row of its 540x640 "
             "concat input, so 2.0 renders 640x360 and avoids a blurry 2x upscale.",
    )
    parser.add_argument(
        "--cosmos3-exterior2",
        type=str,
        default="duplicate",
        choices=["duplicate", "mirror"],
        help="Source of cosmos3's exterior_image_2_left. 'duplicate' re-sends the calibrated "
             "exterior (legacy). 'mirror' adds a second exterior camera ('camera_2') reflected "
             "across the robot's sagittal plane (y=0) so the concat view carries two "
             "opposite-side views like the DROID rig.",
    )
    parser.add_argument(
        "--cosmos3-exterior-order",
        type=str,
        default="calib-first",
        choices=["calib-first", "left-first"],
        help="With --cosmos3-exterior2 mirror: which view fills exterior_image_1_left. "
             "'calib-first' keeps the calibrated camera in slot 1; 'left-first' puts the "
             "camera on the robot's left (world y > 0) in slot 1.",
    )
    parser.add_argument(
        "--preview-views-out",
        type=str,
        default=None,
        help="Build the scene, reset once, write one PNG per camera (plus the cosmos3 "
             "540x640 concat when applicable) into this directory, then exit before the "
             "rollout. Use it to eyeball novel camera placements before a full run.",
    )
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="HTTP request timeout (seconds) for open_pi_zero / molmoact.")
    parser.add_argument("--pi-debug", action="store_true",
                        help="Print the first few Pi payload/action stats for inference debugging.")
    parser.add_argument("--pi-droid-profile", type=str, default="official_droid",
                        choices=list(PI_DROID_PROFILES.keys()),
                        help="Named Pi DROID action-control profile for Franka evaluation.")
    parser.add_argument("--pi-droid-controller", type=str, default=None,
                        choices=["velocity", "velocity_integrate", "joint_position"],
                        help="Optional controller override for Pi DROID: velocity or velocity_integrate "
                             "(non-official) under the droid setup, joint_position under droid_jointpos.")
    parser.add_argument("--pi-droid-velocity-lag", type=str, default=None,
                        choices=["measured", "off"],
                        help="First-order lag on commanded joint velocity, modelling the real "
                             "DROID controller's ~210-320ms bandwidth (Genesis is ~10x faster). "
                             "'measured' uses DROID_MEASURED_VELOCITY_LAG. Velocity setups only.")
    parser.add_argument(
        "--pi-droid-velocity-compensation",
        type=json.loads,
        default=None,
        help="JSON object containing fitted real_tau_s, real_dc_gain, sim_tau_s, "
             "and sim_dc_gain vectors for an H_real/H_sim command filter.",
    )
    parser.add_argument("--pi-droid-pred-action-horizon", type=int, default=None,
                        help="Optional Pi DROID model horizon override.")
    parser.add_argument("--pi-droid-exec-horizon", type=int, default=None,
                        help="Optional Pi DROID open-loop execution horizon override.")
    parser.add_argument(
        "--pi-droid-temporal-ensemble-steps",
        type=int,
        default=0,
        help="A/B only: blend this many new-chunk arm actions with the aligned unused old tail. "
             "Zero preserves the official execution path.",
    )
    parser.add_argument("--pi-droid-diagnostics", action="store_true",
                        help="Log per-step Pi DROID target-vs-achieved joint velocity diagnostics.")
    parser.add_argument("--pi-droid-diagnostics-out", type=str, default=None,
                        help="Optional JSONL path for Pi DROID diagnostics. Defaults under --rec_dir when enabled.")
    parser.add_argument(
        "--molmoact2-continuous-gripper",
        action="store_true",
        help="Pass MolmoAct2 closedness in [0,1] to the Robotiq position controller instead of binarizing at 0.5.",
    )
    parser.add_argument("--gr00t-debug", action="store_true",
                        help="Print GR00T DROID gripper diagnostics (official per-action > 0.5 rule).")
    parser.add_argument("--galaxea-debug", action="store_true",
                        help="Print GalaxeaVLA DROID gripper binarization diagnostics.")
    parser.add_argument(
        "--galaxea-gripper-mode",
        choices=["binary", "continuous-snap"],
        default="continuous-snap",
        help="continuous-snap (default) reproduces droid-franka-client: continuous closedness, "
        "snapped closed above the snap threshold, measured gripper on an omitted key. "
        "binary thresholds closedness at 0.5.",
    )
    parser.add_argument("--galaxea-gripper-snap-threshold", type=float, default=0.8)
    parser.add_argument(
        "--weld-gripper-threshold",
        type=float,
        default=0.5,
        help="Commanded gripper closedness (read with the gripper term's input convention) above which "
        "grasp welding may engage.",
    )
    parser.add_argument("--rldx-gripper-open-threshold", type=float, default=0.50,
                        help="RLDX-1 DROID closedness threshold for switching from closed to open.")
    parser.add_argument("--rldx-gripper-close-threshold", type=float, default=0.50,
                        help="RLDX-1 DROID closedness threshold for switching from open to closed.")
    parser.add_argument("--rldx-gripper-hold-steps", type=int, default=0,
                        help="RLDX-1 DROID action steps to hold a new gripper state after a transition.")
    parser.add_argument("--rldx-setup", type=str, default="droid_eef_delta",
                        # Unchecked when the rldx_1 adapter is absent: --model rldx is refused then.
                        choices=sorted(RLDX_SETUP_REGISTRY.keys()) or None,
                        help="RLDX-1 embodiment schema. 'droid_eef_delta' is RLDX-1's own DROID "
                             "embodiment (primary/wrist video, EEF state, delta-EEF actions) and "
                             "matches RLWRLD/RLDX-1-MT-DROID served with --embodiment-tag OXE_DROID. "
                             "The 'oxe_droid_...' entry is GR00T's unrelated schema of the same name.")
    parser.add_argument("--rldx-action-scale", type=float, default=0.075,
                        help="DROID maximum one-step translation delta in metres. The official "
                             "RobotIKSolver value is 0.075; commands with L2 norm above one are "
                             "normalized before this scale is applied.")
    parser.add_argument("--rldx-arm-route", type=str, default="accumulated_pose",
                        choices=("accumulated_pose", "differential_ik"),
                        help="How the policy's task-space deltas reach the arm. accumulated_pose "
                             "is the compatibility name for constructing a DROID-style one-step "
                             "target from the current measured pose and driving full IK. "
                             "differential_ik feeds raw deltas to the differential controller, "
                             "and is retained only for comparison.")
    parser.add_argument("--rldx-rot-scale", type=float, default=0.15,
                        help="DROID maximum one-step Euler rotation delta in radians. The official "
                             "RobotIKSolver value is 0.15; angular vectors are norm-clamped first.")
    parser.add_argument("--rldx-video-horizon", type=int, default=None,
                        help="Video frames per camera key sent to the RLDX-1 server. Must match the "
                             "served checkpoint's len(video.delta_indices). Default: the setup's own "
                             "(4 for droid_eef_delta).")
    parser.add_argument("--rldx-video-stride", type=int, default=2,
                        help="10 Hz DROID policy steps between successive video frames, mirroring the server's "
                             "video delta_indices spacing (2 for the [-6,-4,-2,0] schedule).")
    parser.add_argument("--rldx-exec-horizon", type=int, default=None,
                        help="RLDX-1 actions executed per predicted chunk. Default: the setup's own "
                             "(16 for droid_eef_delta, matching droid_deploy.sh --open_loop_horizon).")
    parser.add_argument("--rldx-debug", action="store_true",
                        help="Print RLDX-1 DROID gripper latch diagnostics.")
    parser.add_argument("--rec_dir", type=str, default=None,
                        help="Directory for episode mp4 recordings. If unset and --scene_name is given, "
                             "defaults to optimization_results/{scene_name}/recordings.")
    parser.add_argument("--rec-gripper-plot", action="store_true",
                        help="Also save a composite recording: main camera | wrist camera | raw policy gripper plot.")
    parser.add_argument("--sim-stats", action="store_true",
                        help="Save per-policy-step simulator state arrays as one NPZ per episode.")
    parser.add_argument("--sim-stats-out", type=str, default=None,
                        help="Directory for --sim-stats NPZ files. Defaults to --rec_dir.")
    parser.add_argument("--score-task", dest="score_task", action="store_true", default=True,
                        help="Score each episode in-process with the scene's task spec "
                             "(robotarena360.scoring): the success verdict names the episode files "
                             "and a <stem>_score.json is written beside the sim stats. Requires --sim-stats.")
    parser.add_argument("--no-score-task", dest="score_task", action="store_false",
                        help="Disable in-process task scoring (episodes are tagged by the legacy "
                             "metric-manager check only).")
    parser.add_argument("--score-rubric-tag", type=str, default="v2",
                        help="Free-text rubric label recorded in every _score.json.")
    parser.add_argument(
        "--physics-diagnostic-steps",
        type=int,
        default=0,
        help="Run this many policy-free scene physics steps, save contact/stability diagnostics, and exit.",
    )
    parser.add_argument(
        "--physics-diagnostic-out",
        default=None,
        help="Output NPZ path/stem for --physics-diagnostic-steps. Defaults under --sim-stats-out.",
    )
    parser.add_argument(
        "--physics-diagnostic-contact-threshold",
        type=float,
        default=0.05,
        help="Force threshold (N) for flagging simultaneous background and fitted-surface support.",
    )

    parser.add_argument("--robot", type=str, default=None,
                        choices=["widowx", "franka"],
                        help="Robot stack to spawn. Defaults to franka when --scene_type=droid, widowx otherwise.")
    parser.add_argument(
        "--droid-reset-profile",
        choices=["generic-home", "recorded"],
        default="generic-home",
        help="Initial Franka arm pose. recorded loads frame zero from the untrimmed "
             "DROID trajectory when available, otherwise from the processed scene trajectory; "
             "generic-home preserves the historical evaluator reset.",
    )
    parser.add_argument(
        "--gripper-collision-profile",
        choices=list(GRIPPER_COLLISION_PROFILES),
        default="high-fidelity-eef",
        help="Robotiq collision links. high-fidelity-eef is the production baseline with "
             "non-decimated exterior links and continuous pad boxes; pad-only, base-pads, "
             "and broader profiles are retained for diagnostic A/B variants.",
    )
    parser.add_argument(
        "--arm-gain-profile",
        choices=["auto", *FRANKA_ARM_GAIN_PROFILES],
        default="stock",
        help="Named Franka gain calibration (default: stock, the benchmark setting). "
             "auto selects a validated shared-sysid-v2 artifact when present, otherwise "
             "the legacy Pi/non-Pi SysID selection.",
    )
    parser.add_argument(
        "--arm-kp-scale",
        type=float,
        default=1.0,
        help="Explicit task-level multiplier applied to the selected Franka Kp profile.",
    )
    parser.add_argument(
        "--arm-kd-scale",
        type=float,
        default=1.0,
        help="Explicit task-level multiplier applied to the selected Franka Kd profile.",
    )
    parser.add_argument(
        "--arm-action-delay-steps",
        type=int,
        default=None,
        help="Override the Franka receiver FIFO in controller ticks. Use 0 for no "
             "receiver latency. The current 50 Hz default remains two ticks when omitted.",
    )
    parser.add_argument(
        "--settle-gate",
        action="store_true",
        help="Asynchronous, plant-paced execution: consume the next policy action "
             "only once the arm has tracked the currently applied joint target "
             "(or after --settle-gate-max-wait-steps ticks). Requires the 50 Hz "
             "separate policy clock and a joint-position arm controller. Off by "
             "default; leaves the standard fixed-clock schedule untouched.",
    )
    parser.add_argument(
        "--settle-gate-threshold-rad",
        type=float,
        default=0.02,
        help="Max per-joint |applied target - qpos| (rad) below which the arm counts "
             "as settled for --settle-gate.",
    )
    parser.add_argument(
        "--settle-gate-max-wait-steps",
        type=int,
        default=25,
        help="Per-action wait cap in 20 ms control ticks for --settle-gate; the "
             "action is released after this many ticks even if unsettled.",
    )
    parser.add_argument("--sdf_cell_size", type=float, default=0.05,
                        help="SDF voxel size in metres for the large GLB scene collider. "
                             "Increase this if Genesis reports an oversized SDF grid; "
                             "decrease it only if you need finer collision.")
    parser.add_argument("--sim_substeps", type=int, default=None,
                        help="Override model-specific Genesis rigid substeps. Franka DROID requires >= 4.")
    parser.add_argument(
        "--sim-timing-profile",
        choices=SIM_TIMING_PROFILES,
        default="stable-1ms",
        help="Franka plant timing. stable-1ms: 4 ms rigid step with 4 substeps (1 ms effective) and a 50 Hz "
             "controller clock, the benchmark setting. legacy-2p5ms: the old 5 ms / 2-substep timing, for A/B only.",
    )
    parser.add_argument(
        "--noslip-iterations",
        type=int,
        default=5,
        help="Genesis noslip solver iterations. The noslip pass removes tangential drift "
             "at contacts, which can leave a light object stuck to an open gripper pad; "
             "0 disables it and matches Eden's own default.",
    )

    parser.add_argument("--viser", action="store_true",
                        help="Launch a ViserViewer after env.build() (before rollout) for alignment "
                             "debugging. Blocks until Ctrl-C; rollout will not run.")
    parser.add_argument("--viser_port", type=int, default=8081,
                        help="ViserViewer port (default 8081).")

    parser.add_argument("--vis",  action="store_true")
    parser.add_argument("--dev",  action="store_true")
    parser.add_argument("--rec",  action="store_true")
    parser.add_argument("--cpu",  action="store_true")
    parser.add_argument("--use-weld", dest="use_weld", action="store_true",
                        help="Use Eden ParallelJawWelding to hold valid grasps. Default: off for calibrated DROID, on for WidowX.")
    parser.add_argument("--no-weld", dest="use_weld", action="store_false",
                        help="Disable gripper weld constraint.")
    parser.set_defaults(
        wrist=True,
        use_weld=None,
        init_collision_correction=True,
        nyx_render_operation_surface=None,
        object_collision_decimate=None,
    )
    add_nyx_visual_calibration_arguments(parser)
    add_object_settle_arguments(parser)
    args = parser.parse_args(argv)
    validate_object_settle_args(parser, args)
    require_policy_adapter(args.model)

    if args.sysid_profile_json is not None:
        # The shared SysID profile is normally resolved at import time from the
        # historical locations; an explicit path re-resolves it so the release
        # layout (assets/_global/sysid/) works without environment variables.
        global _VALIDATED_SHARED_GAIN_PROFILE
        _explicit_profile = load_validated_shared_gain_profile(args.sysid_profile_json)
        if _explicit_profile is not None:
            _VALIDATED_SHARED_GAIN_PROFILE = _explicit_profile
            FRANKA_ARM_GAIN_PROFILES[_explicit_profile.name] = _explicit_profile
        elif not os.path.isfile(args.sysid_profile_json):
            parser.error(f"--sysid-profile-json not found: {args.sysid_profile_json}")

    # RLDX produces one action at 10 Hz while the Franka plant runs at 50 Hz.
    # Re-rendering both cameras for the four held controller ticks wastes GPU
    # time and records duplicate frames without changing the policy input.
    if args.model == "rldx" and args.render_cadence != "action":
        print("[render] forcing --render-cadence action for RLDX (10 Hz policy, 50 Hz plant)")
        args.render_cadence = "action"

    if args.rec_gripper_plot and not args.rec:
        print("[recording] --rec-gripper-plot implies --rec; enabling base video recording.")
        args.rec = True
    if args.rldx_gripper_close_threshold < args.rldx_gripper_open_threshold:
        parser.error(
            "--rldx-gripper-close-threshold must be >= --rldx-gripper-open-threshold "
            "for hysteresis."
        )
    if not 0.0 <= args.galaxea_gripper_snap_threshold <= 1.0:
        parser.error("--galaxea-gripper-snap-threshold must be in [0, 1].")
    if not 0.0 <= args.weld_gripper_threshold <= 1.0:
        parser.error("--weld-gripper-threshold must be in [0, 1].")
    if args.rldx_video_horizon is not None and args.rldx_video_horizon < 1:
        parser.error("--rldx-video-horizon must be >= 1.")
    if args.rldx_video_stride < 1:
        parser.error("--rldx-video-stride must be >= 1.")
    if args.rldx_exec_horizon is not None and args.rldx_exec_horizon < 1:
        parser.error("--rldx-exec-horizon must be >= 1.")
    if args.rldx_action_scale <= 0.0:
        parser.error("--rldx-action-scale must be positive.")
    if args.rldx_rot_scale <= 0.0:
        parser.error("--rldx-rot-scale must be positive.")
    if args.arm_kp_scale <= 0.0 or args.arm_kd_scale <= 0.0:
        parser.error("--arm-kp-scale and --arm-kd-scale must be positive.")
    if args.wrist_render_scale <= 0.0:
        parser.error("--wrist-render-scale must be positive.")

    if args.robot is None:
        args.robot = "franka" if args.scene_type.lower() == "droid" else "widowx"
    if args.wrist_camera_profile == "cloak-droid-mean" and args.robot != "franka":
        parser.error("--wrist-camera-profile cloak-droid-mean requires --robot franka.")
    if args.droid_reset_profile == "recorded" and (
        args.robot != "franka" or args.scene_type.lower() != "droid"
    ):
        parser.error("--droid-reset-profile recorded requires a DROID scene and --robot franka.")
    if args.use_weld is None:
        args.use_weld = args.robot == "widowx"
    try:
        sim_dt, sim_substeps, decimation = resolve_sim_timing(
            args.model,
            args.robot,
            requested_substeps=args.sim_substeps,
            timing_profile=args.sim_timing_profile,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.model == "cosmos3" and args.robot != "franka":
        parser.error("cosmos3 is only wired for --robot franka (DROID Franka setup).")
    if args.model == "cosmos3" and not args.wrist:
        parser.error(
            "cosmos3 DROID server requires both external and wrist cameras; "
            "do not pass --no_wrist with --model cosmos3."
        )
    if args.model != "cosmos3" and args.cosmos3_exterior2 != "duplicate":
        parser.error("--cosmos3-exterior2 is only supported with --model cosmos3.")
    if args.model != "cosmos3" and args.cosmos3_exterior_order != "calib-first":
        parser.error("--cosmos3-exterior-order is only supported with --model cosmos3.")
    if args.model == "rldx" and args.robot != "franka":
        parser.error("rldx is only wired for --robot franka (OXE-DROID Franka setup).")
    if args.model == "rldx" and not args.wrist:
        parser.error(
            "the RLDX-1 OXE-DROID setup requires both exterior and wrist cameras; "
            "do not pass --no_wrist with --model rldx."
        )
    if args.collision_crop_radius <= 0.0:
        parser.error("--collision-crop-radius must be positive.")
    if args.operation_surface_collision_thickness <= 0.0:
        parser.error("--operation-surface-collision-thickness must be positive.")
    if args.object_collision_decompose_error_threshold < 0.0:
        parser.error("--object-collision-decompose-error-threshold must be >= 0.")
    if args.object_collision_coacd_threshold <= 0.0:
        parser.error("--object-collision-coacd-threshold must be positive.")
    if args.object_collision_legacy_face_num < 32:
        parser.error("--object-collision-legacy-face-num must be >= 32.")
    if args.object_support_clearance < 0.0:
        parser.error("--object-support-clearance must be >= 0.")
    if args.physics_diagnostic_steps < 0:
        parser.error("--physics-diagnostic-steps must be >= 0.")
    if args.physics_diagnostic_contact_threshold < 0.0:
        parser.error("--physics-diagnostic-contact-threshold must be >= 0.")
    if args.collision_crop_z_max <= args.collision_crop_z_min:
        parser.error("--collision-crop-z-max must be greater than --collision-crop-z-min.")
    if args.collision_crop_sides < 4:
        parser.error("--collision-crop-sides must be >= 4.")
    if args.background_surface_mask_vertical_band <= 0.0:
        parser.error("--background-surface-mask-vertical-band must be positive.")
    if args.nyx_env_brightness < 0.0:
        parser.error("--nyx-env-brightness must be >= 0.")
    if args.nyx_spp < 1:
        parser.error("--nyx-spp must be >= 1.")
    if args.nyx_max_path_depth < 1:
        parser.error("--nyx-max-path-depth must be >= 1.")
    if args.nyx_visual_calibration_exit and not nyx_visual_calibration_enabled(args):
        parser.error("--nyx-visual-calibration-exit requires --nyx-visual-calibration-output.")
    if nyx_visual_calibration_enabled(args) and args.splat_backend != "nyx":
        parser.error("--nyx-visual-calibration-output requires --splat_backend nyx.")
    if args.nyx_point_intensity < 0.0:
        parser.error("--nyx-point-intensity must be >= 0.")
    if args.nyx_texture_brightness <= 0.0:
        parser.error("--nyx-texture-brightness must be > 0.")
    if args.nyx_texture_saturation < 0.0:
        parser.error("--nyx-texture-saturation must be >= 0.")
    if args.nyx_matte_scale < 1:
        parser.error("--nyx-matte-scale must be >= 1.")
    if args.nyx_texture_gamma <= 0.0:
        parser.error("--nyx-texture-gamma must be > 0.")
    if args.nyx_robot_bright_material_scale <= 0.0:
        parser.error("--nyx-robot-bright-material-scale must be > 0.")
    if args.nyx_robot_bright_material_gamma <= 0.0:
        parser.error("--nyx-robot-bright-material-gamma must be > 0.")
    if args.nyx_robot_dark_material_scale <= 0.0:
        parser.error("--nyx-robot-dark-material-scale must be > 0.")
    if args.nyx_robot_dark_material_gamma <= 0.0:
        parser.error("--nyx-robot-dark-material-gamma must be > 0.")
    if args.nyx_robot_specular_scale < 0.0:
        parser.error("--nyx-robot-specular-scale must be >= 0.")
    if args.nyx_robot_shininess_scale < 0.0:
        parser.error("--nyx-robot-shininess-scale must be >= 0.")
    if args.nyx_raster_ambient_scale < 0.0:
        parser.error("--nyx-raster-ambient-scale must be >= 0.")
    if args.nyx_raster_directional_scale < 0.0:
        parser.error("--nyx-raster-directional-scale must be >= 0.")
    if any(channel < 0.0 or channel > 1.0 for channel in args.nyx_operation_surface_color):
        parser.error("--nyx-operation-surface-color values must be in [0, 1].")
    if args.nyx_operation_surface_brightness <= 0.0:
        parser.error("--nyx-operation-surface-brightness must be > 0.")
    if args.nyx_shadow_composite_strength < 0.0:
        parser.error("--nyx-shadow-composite-strength must be >= 0.")
    if not 0.0 <= args.nyx_shadow_temporal_history_main < 1.0:
        parser.error("--nyx-shadow-temporal-history-main must be in [0, 1).")
    if not 0.0 <= args.nyx_shadow_temporal_history_wrist < 1.0:
        parser.error("--nyx-shadow-temporal-history-wrist must be in [0, 1).")
    if args.nyx_composite_foreground_feather < 0:
        parser.error("--nyx-composite-foreground-feather must be >= 0.")
    if args.nyx_table_bounce_fallback_intensity < 0.0:
        parser.error("--nyx-table-bounce-fallback-intensity must be >= 0.")
    for gbuffer_flag in (
        "nyx_shadow_light_radius",
        "nyx_shadow_bias_constant",
        "nyx_shadow_bias_slope",
        "nyx_shadow_normal_offset",
        "nyx_shadow_filter_radius",
        "nyx_shadow_filter_radius_max",
        "nyx_shadow_pcss_search_height",
        "nyx_shadow_contact_ao",
        "nyx_shadow_contact_ao_radius",
        "nyx_shadow_frustum_pad_deg",
        "nyx_shadow_depth_edge_rel",
        "nyx_shadow_dist_reject",
        "nyx_shadow_receiver_radius",
    ):
        if getattr(args, gbuffer_flag) < 0.0:
            parser.error(f"--{gbuffer_flag.replace('_', '-')} must be >= 0.")
    if args.nyx_shadow_pcf_samples < 4:
        parser.error("--nyx-shadow-pcf-samples must be >= 4.")
    if args.nyx_shadow_blocker_samples < 0:
        parser.error("--nyx-shadow-blocker-samples must be >= 0.")
    if args.nyx_shadow_normal_smooth < 0:
        parser.error("--nyx-shadow-normal-smooth must be >= 0.")
    if not args.nyx_shadow_nl_gate[0] < args.nyx_shadow_nl_gate[1]:
        parser.error("--nyx-shadow-nl-gate LOW must be < HIGH.")
    if not 0.0 <= args.nyx_shadow_outside_footprint_weight <= 1.0:
        parser.error("--nyx-shadow-outside-footprint-weight must be in [0, 1].")
    if not 0.0 <= args.nyx_shadow_alpha_threshold <= 1.0:
        parser.error("--nyx-shadow-alpha-threshold must be in [0, 1].")
    if args.nyx_shadow_debug_every < 1:
        parser.error("--nyx-shadow-debug-every must be >= 1.")
    if args.nyx_shadow_mode == "gaussian-gbuffer":
        # Deterministic inputs need far less history than the luminance catcher;
        # only override values the user left at the generic defaults.
        if args.nyx_shadow_temporal_history_main == parser.get_default("nyx_shadow_temporal_history_main"):
            args.nyx_shadow_temporal_history_main = 0.15
        if args.nyx_shadow_temporal_history_wrist == parser.get_default("nyx_shadow_temporal_history_wrist"):
            args.nyx_shadow_temporal_history_wrist = 0.10
    nyx_bounce_test_result = "not-run"
    if args.nyx_bounce_test_result_json:
        try:
            with open(args.nyx_bounce_test_result_json, "r", encoding="utf-8") as handle:
                bounce_probe_metrics = json.load(handle)
            nyx_bounce_test_result = (
                "supported" if bool(bounce_probe_metrics.get("supported")) else "unsupported"
            )
        except (OSError, ValueError) as exc:
            parser.error(f"Could not load --nyx-bounce-test-result-json: {exc}")
    if args.nyx_shadow_mode != "off" and args.splat_backend != "nyx":
        parser.error("--nyx-shadow-mode requires --splat_backend nyx unless the mode is 'off'.")
    if args.nyx_shadow_composite and args.splat_backend != "nyx":
        parser.error("--nyx-shadow-composite requires --splat_backend nyx.")
    if args.nyx_shadow_composite and not args.nyx_shadow_composite_unsafe_inpaint:
        parser.error(
            "--nyx-shadow-composite single-frame inpaint is disabled because it produces "
            "unreliable large receiver artifacts. Omit --nyx-shadow-composite to use the "
            "visible receiver proxy, or add --no-nyx-render-operation-surface for a clean "
            "Gaussian view without proxy shadows. For debugging only, pass both "
            "--nyx-shadow-composite and --nyx-shadow-composite-unsafe-inpaint."
        )
    if args.nyx_shadow_composite_unsafe_inpaint and not args.nyx_shadow_composite:
        parser.error("--nyx-shadow-composite-unsafe-inpaint requires --nyx-shadow-composite.")
    if args.nyx_render_operation_surface is True and args.nyx_shadow_mode == "off":
        print(
            "[render] DEPRECATION: --nyx-render-operation-surface without --nyx-shadow-mode "
            "maps to --nyx-shadow-mode legacy-visible."
        )
        args.nyx_shadow_mode = "legacy-visible"
    if args.nyx_render_operation_surface is None:
        args.nyx_render_operation_surface = args.nyx_shadow_mode != "off"
    if args.nyx_shadow_mode != "off" and not args.nyx_render_operation_surface:
        parser.error("A Nyx shadow mode other than 'off' requires the operation-surface render proxy.")
    if args.nyx_robot_material_correction is None:
        args.nyx_robot_material_correction = args.splat_backend == "nyx"

    if args.port is None:
        args.port = POLICY_DEFAULT_PORTS[args.model]

    pi_droid_profile = resolve_pi_droid_profile(args)
    available_pi_overlap = (
        pi_droid_profile.pred_action_horizon - pi_droid_profile.exec_horizon
    )
    if not 0 <= args.pi_droid_temporal_ensemble_steps <= available_pi_overlap:
        parser.error(
            "--pi-droid-temporal-ensemble-steps must be in "
            f"[0, {available_pi_overlap}] for pred={pi_droid_profile.pred_action_horizon} "
            f"and exec={pi_droid_profile.exec_horizon}."
        )
    if args.model == "pi" and args.robot == "franka":
        # Eden's droid_jointpos setup drives an implicit PD and reads none of the velocity fields.
        if pi_droid_profile.policy_setup == "droid_jointpos" and (
            pi_droid_profile.controller != "joint_position"
            or pi_droid_profile.velocity_lag is not None
            or pi_droid_profile.velocity_compensation is not None
        ):
            parser.error(
                f"--pi-droid-profile {pi_droid_profile.name} (droid_jointpos) takes the server's absolute "
                "joint targets: it needs controller joint_position and no velocity lag or compensation."
            )
        if pi_droid_profile.policy_setup == "droid" and pi_droid_profile.controller == "joint_position":
            parser.error(
                f"--pi-droid-profile {pi_droid_profile.name} (droid) sends joint velocities; "
                "--pi-droid-controller must be velocity or velocity_integrate."
            )

    # -------- Resolve paths --------
    # scene_meta_dir : holds intrinsics/extrinsics/transformations.json/lang.txt
    # scene_asset_dir: holds object GLBs
    intrinsics_path  = args.intrinsics
    extrinsics_path  = args.extrinsics
    scene_meta_dir   = None
    scene_asset_dir  = None
    result_path      = args.result
    scene_scale_path = args.scene_scale
    operation_surface_path = args.operation_surface_json
    operation_surface_render_receiver_path = args.operation_surface_render_receiver_json
    nyx_shadow_composite_bg_path = None
    rec_dir          = args.rec_dir

    if args.scene_root is not None:
        if args.scene_name is None:
            args.scene_name = os.path.basename(os.path.normpath(args.scene_root))
        scene_meta_dir  = os.path.join(args.scene_root, "metadata")
        scene_asset_dir = os.path.join(args.scene_root, "assets")
        if args.splat_dir is None:
            args.splat_dir = os.path.join(args.scene_root, "interactable_background_assets")
        if intrinsics_path is None:
            intrinsics_path = os.path.join(scene_meta_dir, "intrinsics.npy")
        if extrinsics_path is None:
            extrinsics_path = os.path.join(scene_meta_dir, "extrinsics.npy")
        alignment_dir = os.path.join(args.scene_root, "alignment")
        if result_path is None:
            result_path = os.path.join(alignment_dir, "aligned_pose_refined.npy")
        if scene_scale_path is None:
            _ss = os.path.join(alignment_dir, "aligned_pose_scene_scale_refined.npy")
            if os.path.exists(_ss):
                scene_scale_path = _ss
        if operation_surface_path is None:
            _pf = os.path.join(alignment_dir, "operation_surface_plane_fit.json")
            if os.path.exists(_pf):
                operation_surface_path = _pf
        if operation_surface_render_receiver_path is None:
            _rf = os.path.join(alignment_dir, "operation_surface_shadow_v2.json")
            if os.path.exists(_rf):
                operation_surface_render_receiver_path = _rf
    elif args.scene_name is not None and args.scene_data_dir is not None:
        scene_meta_dir  = os.path.join(args.scene_data_dir, args.scene_type, args.scene_name)
        scene_asset_dir = os.path.join(args.scene_data_dir, "assets", args.scene_name)
        if intrinsics_path is None:
            intrinsics_path = os.path.join(scene_meta_dir, "intrinsics.npy")
        if extrinsics_path is None:
            extrinsics_path = os.path.join(scene_meta_dir, "extrinsics.npy")
        if result_path is None:
            result_path = f"optimization_results/{args.scene_name}/aligned_pose.npy"
        if operation_surface_path is None:
            _pf = f"optimization_results/{args.scene_name}/operation_surface_plane_fit.json"
            if os.path.exists(_pf):
                operation_surface_path = _pf
        if rec_dir is None:
            rec_dir = f"optimization_results/{args.scene_name}/inference_recordings_substep{sim_substeps}"

    if rec_dir is None:
        rec_dir = "./recordings"
    if args.nyx_shadow_composite:
        try:
            nyx_shadow_composite_bg_path = resolve_nyx_shadow_composite_bg(
                args.nyx_shadow_composite_bg,
                scene_data_dir=args.scene_data_dir,
                scene_type=args.scene_type,
                scene_name=args.scene_name,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if nyx_shadow_composite_bg_path is not None and not os.path.exists(nyx_shadow_composite_bg_path):
            parser.error(f"--nyx-shadow-composite background not found: {nyx_shadow_composite_bg_path}")
    if args.sim_stats_out is None:
        args.sim_stats_out = rec_dir
    if args.physics_diagnostic_out is None and args.physics_diagnostic_steps > 0:
        diagnostic_tag = args.scene_name or "scene"
        args.physics_diagnostic_out = os.path.join(
            args.sim_stats_out,
            f"{diagnostic_tag}_{args.sim_timing_profile}_{args.operation_surface_contact_profile}_physics",
        )
    if args.pi_droid_diagnostics and args.pi_droid_diagnostics_out is None:
        args.pi_droid_diagnostics_out = os.path.join(rec_dir, "pi_droid_diagnostics.jsonl")

    missing = [n for n, v in [
        ("intrinsics",      intrinsics_path),
        ("extrinsics",      extrinsics_path),
        ("scene_meta_dir",  scene_meta_dir),
        ("scene_asset_dir", scene_asset_dir),
        ("result",          result_path),
    ] if v is None]
    if missing:
        parser.error(
            f"Missing required path(s): {missing}. Supply --scene_name with --scene_data_dir, "
            f"or pass --intrinsics/--extrinsics/--result explicitly."
        )

    droid_initial_arm_q = None
    droid_reset_path = None
    if args.droid_reset_profile == "recorded":
        if args.scene_root is None and (args.scene_data_dir is None or args.scene_name is None):
            parser.error(
                "--droid-reset-profile recorded requires --scene-root, or "
                "--scene_data_dir and --scene_name."
            )
        try:
            droid_initial_arm_q, droid_reset_path = load_droid_recorded_initial_arm_q(
                args.scene_data_dir,
                args.scene_name,
                scene_root=args.scene_root,
            )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))

    print(f"[paths] intrinsics      = {intrinsics_path}")
    print(f"[paths] extrinsics      = {extrinsics_path}")
    print(f"[paths] result          = {result_path}")
    print(f"[paths] operation_surface = {operation_surface_path}")
    print(f"[paths] operation_surface_render_receiver = {operation_surface_render_receiver_path}")
    if args.nyx_shadow_composite:
        print(f"[paths] nyx_shadow_composite_bg = {nyx_shadow_composite_bg_path or 'live-frame inpaint'}")
    print(f"[paths] scene_meta_dir  = {scene_meta_dir}")
    print(f"[paths] scene_asset_dir = {scene_asset_dir}")
    print(f"[paths] rec_dir         = {rec_dir}")
    print(
        f"[robot] droid_reset_profile={args.droid_reset_profile} "
        f"source={droid_reset_path or 'built-in'} "
        f"arm_q={None if droid_initial_arm_q is None else droid_initial_arm_q.tolist()}"
    )
    print(f"[render] splat_backend = {args.splat_backend}")
    if args.sim_stats:
        print(f"[paths] sim_stats_out   = {args.sim_stats_out}")
    if args.physics_diagnostic_steps > 0:
        print(f"[paths] physics_diagnostic_out = {args.physics_diagnostic_out}")
    if args.model == "pi" and args.robot == "franka":
        print(
            "[policy] Pi DROID profile "
            f"name={pi_droid_profile.name} "
            f"setup={pi_droid_profile.policy_setup} "
            f"controller={pi_droid_profile.controller} "
            f"velocity_lag={'measured' if pi_droid_profile.velocity_lag else 'off'} "
            f"velocity_compensation={'on' if pi_droid_profile.velocity_compensation else 'off'} "
            f"pred_horizon={pi_droid_profile.pred_action_horizon} "
            f"exec_horizon={pi_droid_profile.exec_horizon} "
            f"temporal_ensemble_steps={args.pi_droid_temporal_ensemble_steps} "
            f"gripper_threshold={pi_droid_profile.gripper_threshold:.3f}"
        )
    if args.model == "gr00t" and args.robot == "franka":
        print("[policy] GR00T DROID gripper mode=official-per-action close_threshold=0.500 (strict >)")
    if args.model == "molmoact2" and args.robot == "franka":
        print(
            "[policy] MolmoAct2 DROID gripper "
            f"mode={'continuous' if args.molmoact2_continuous_gripper else 'binary'} "
            "weld_threshold=0.500"
        )
    if args.model == "galaxea" and args.robot == "franka":
        print(
            "[policy] Galaxea DROID gripper "
            f"mode={args.galaxea_gripper_mode} "
            f"snap_threshold={args.galaxea_gripper_snap_threshold:.3f} "
            f"weld_threshold={args.weld_gripper_threshold:.3f}"
        )
    if args.model == "rldx":
        print(
            f"[policy] RLDX-1 setup={args.rldx_setup} "
            f"lin_delta={args.rldx_action_scale:.3f} "
            f"rot_delta={args.rldx_rot_scale:.3f} "
            f"video_horizon={args.rldx_video_horizon or 'setup-default'} "
            f"video_stride={args.rldx_video_stride} "
            f"exec_horizon={args.rldx_exec_horizon or 'setup-default'}"
        )
        print(
            "[policy] RLDX-1 gripper "
            f"close_threshold={args.rldx_gripper_close_threshold:.3f} "
            f"open_threshold={args.rldx_gripper_open_threshold:.3f} "
            f"hold_steps={args.rldx_gripper_hold_steps}"
        )

    # -------- Load calibration --------
    K, W, H, fov_y, cam_pos, cam_lookat, cam_up = load_calibration(
        intrinsics_path, extrinsics_path
    )
    print(f"[calib] WxH=({W},{H})  fov_y={fov_y:.2f}  pos={cam_pos}  lookat={cam_lookat}")

    # Exterior camera slots: [(eden_camera_name, pos, lookat, up), ...].  The
    # first entry is always "camera" (the policy's primary exterior + the
    # recorded *_main.mp4); cosmos3's mirror mode adds "camera_2" reflected
    # across the robot's sagittal plane for exterior_image_2_left.
    calib_view = (cam_pos, cam_lookat, cam_up)
    exterior_camera_views = [("camera", *calib_view)]
    cosmos3_secondary_camera: str | None = None
    # The Eden camera that carries the calibrated extrinsics.npy view.  The
    # recorded *_main.mp4 always comes from this camera, whichever policy slot
    # it occupies (in left-first mirror mode it may be "camera_2").
    calib_exterior_camera_name = "camera"
    if args.model == "cosmos3" and args.cosmos3_exterior2 == "mirror":
        mirror_view = mirror_camera_about_xz(*calib_view)
        calib_is_left = float(cam_pos[1]) > 0.0
        calib_first = args.cosmos3_exterior_order == "calib-first" or calib_is_left
        slot1, slot2 = (calib_view, mirror_view) if calib_first else (mirror_view, calib_view)
        exterior_camera_views = [("camera", *slot1), ("camera_2", *slot2)]
        cosmos3_secondary_camera = "camera_2"
        calib_exterior_camera_name = "camera" if calib_first else "camera_2"
        print(
            "[calib] cosmos3 exterior2=mirror "
            f"order={args.cosmos3_exterior_order} calib_side={'left' if calib_is_left else 'right'} "
            f"slot1({'calib' if calib_first else 'mirror'}) pos={np.round(slot1[0], 3)} "
            f"slot2({'mirror' if calib_first else 'calib'}) pos={np.round(slot2[0], 3)} "
            f"lookat={np.round(slot2[1], 3)}"
        )
    exterior_camera_names = [name for name, *_ in exterior_camera_views]

    # -------- Load optimization result --------
    # Layout auto-detected from array length (matches world_lab_scale_optimization.py):
    #   4 → [tx, ty, tz, rz]              (rotate_xy disabled)
    #   6 → [tx, ty, tz, rx, ry, rz]      (rotate_xy enabled)
    result = np.load(result_path)
    if result.shape[0] == 4:
        tx, ty, tz = float(result[0]), float(result[1]), float(result[2])
        rz = float(result[3])
        rx, ry = 0.0, 0.0
    elif result.shape[0] == 6:
        tx, ty, tz = float(result[0]), float(result[1]), float(result[2])
        rx, ry, rz = float(result[3]), float(result[4]), float(result[5])
    else:
        raise ValueError(
            f"Unexpected pose array length {result.shape[0]} in {result_path}; "
            "expected 4 ([tx,ty,tz,rz]) or 6 ([tx,ty,tz,rx,ry,rz])."
        )
    if rx == 0.0 and ry == 0.0:
        print(f"[result] tx={tx:.4f}  ty={ty:.4f}  tz={tz:.4f}  rz={math.degrees(rz):.2f}°")
    else:
        print(f"[result] tx={tx:.4f}  ty={ty:.4f}  tz={tz:.4f}  "
              f"rx={math.degrees(rx):.2f}°  ry={math.degrees(ry):.2f}°  rz={math.degrees(rz):.2f}°")

    # -------- Load scene scale --------
    _scale_path = scene_scale_path or result_path.replace(".npy", "_scene_scale.npy")
    if os.path.exists(_scale_path):
        SCENE_SCALE = float(np.load(_scale_path))
        print(f"[scale] SCENE_SCALE={SCENE_SCALE:.4f}  (loaded from {_scale_path})")
    else:
        SCENE_SCALE = 0.5
        print(f"[scale] WARNING: scale file not found ({_scale_path}), falling back to {SCENE_SCALE}")

    # -------- Compute optimised poses --------
    from genesis.utils.geom import transform_quat_by_quat

    # ADJUSTMENT = np.array([0.01745240643728351, 0.9998476951563912, 0.0, 0.0])  # ~2° X tilt
    # ADJUSTMENT = np.array([1.0, 0.0, 0.0, 0.0])  # 90° Z rotation
    _BASE_ROT   = np.array((0.7071067811865476, 0.7071067811865476, 0.0, 0.0))
    ADJUSTMENT = np.array((0.01745240643728351, 0.0, 0.9998476951563912, 0.0))
    orig_splat_quat = transform_quat_by_quat(
        # np.array([0.7071067811865476, -0.7071067811865476, 0.0, 0.0]),
        # np.array([1.0, 0.0, 0.0, 0.0]),
        _BASE_ROT,
        ADJUSTMENT,
    )
    orig_collider_quat = transform_quat_by_quat(
        np.array([1.0, 0.0, 0.0, 0.0]),
        ADJUSTMENT,
    )

    splat_pos    = (tx / SCENE_SCALE, ty / SCENE_SCALE, tz / SCENE_SCALE)
    collider_pos = (tx, ty, tz)
    optimised_splat_quat    = apply_relative_transform_to_quat(orig_splat_quat,    rz, rx_rad=rx, ry_rad=ry)
    optimised_collider_quat = apply_relative_transform_to_quat(orig_collider_quat, rz, rx_rad=rx, ry_rad=ry)

    print(f"[pose] splat_pos={splat_pos}  collider_pos={collider_pos}")

    # Read the instruction before instantiating reconstructed objects so only
    # the semantic manipulation target needs a dynamic rigid body. Unmatched
    # instructions retain the conservative all-dynamic fallback.
    lang_path = os.path.join(scene_meta_dir, "lang.txt")
    with open(lang_path) as f:
        task_description = f.read().strip()
    if '\n' in task_description:
        task_description = task_description.split('\n')[0]
    print(f"[task] {task_description}")

    # -------- Load scene objects --------
    object_load_started = time.perf_counter()
    print(f"[objects] loading from {scene_meta_dir} ...")
    z_plane, reference_top, physics_top = object_support_plane_z(
        operation_surface_path,
        operation_surface_render_receiver_path,
        reference_offset=args.z_plane_offset,
        fallback=args.z_plane,
    )
    print(
        f"[objects] z_plane = {z_plane:.5f} "
        f"(reference_top={reference_top if reference_top is not None else 'none'} "
        f"offset={args.z_plane_offset:.5f} "
        f"v2_physics_top={physics_top if physics_top is not None else 'none'})"
    )
    if args.splat_dir is not None:
        collider_asset = os.path.join(args.splat_dir, "collider.glb")
    else:
        collider_asset = f"echo2/{args.scene_name}/collider.glb"
    collision_collider_file = collider_asset
    collision_collider_scale = SCENE_SCALE
    collision_collider_pos = collider_pos
    collision_collider_quat = optimised_collider_quat
    collision_collider_up = (0, 1, 0)
    collision_collider_front = (1, 0, 0)
    crop_enabled = (
        args.collision_crop_mode == "always"
        or (args.collision_crop_mode == "franka" and args.robot == "franka")
    )
    if crop_enabled:
        crop_cache_dir = args.collision_crop_cache_dir
        if crop_cache_dir is None and args.scene_root is not None:
            # Pre-cropped colliders ship with the assets; the crop is only rebuilt
            # (into the same folder) when the crop parameters differ.
            crop_cache_dir = os.path.join(args.scene_root, "alignment", "cropped_collision")
        if crop_cache_dir is None and result_path is not None:
            crop_cache_dir = os.path.join(os.path.dirname(result_path), "cropped_collision")
        crop_result = build_reachable_collision_mesh(
            collider_asset,
            scene_name=args.scene_name,
            scene_scale=SCENE_SCALE,
            root_pos=collider_pos,
            root_quat_wxyz=optimised_collider_quat,
            source_mesh_up=collision_collider_up,
            source_mesh_front=collision_collider_front,
            cache_dir=crop_cache_dir,
            radius=args.collision_crop_radius,
            z_min=args.collision_crop_z_min,
            z_max=args.collision_crop_z_max,
            sides=args.collision_crop_sides,
        )
        if args.background_operation_surface_mask:
            if operation_surface_render_receiver_path is None:
                parser.error(
                    "--background-operation-surface-mask requires "
                    "--operation_surface_render_receiver_json"
                )
            try:
                crop_result = build_surface_masked_collision_mesh(
                    crop_result,
                    receiver_descriptor_path=operation_surface_render_receiver_path,
                    cache_dir=crop_cache_dir,
                    vertical_band=args.background_surface_mask_vertical_band,
                )
                print(
                    "[collision-crop] duplicate support masking enabled "
                    f"reason={crop_result.reason} file={crop_result.mesh_path}"
                )
            except ValueError as exc:
                parser.error(f"Could not mask duplicate background support: {exc}")
        collision_collider_file = crop_result.mesh_path
        collision_collider_scale = crop_result.load_scale
        collision_collider_pos = crop_result.load_pos
        collision_collider_quat = crop_result.load_quat_wxyz
        collision_collider_up = crop_result.load_up
        collision_collider_front = crop_result.load_front
        if crop_result.used_crop:
            bounds = ""
            if crop_result.bounds_min is not None and crop_result.bounds_max is not None:
                bounds = f" bounds_min={crop_result.bounds_min} bounds_max={crop_result.bounds_max}"
            original_faces = (
                "unknown" if crop_result.original_face_count < 0 else str(crop_result.original_face_count)
            )
            print(
                "[collision-crop] enabled "
                f"mode={args.collision_crop_mode} reason={crop_result.reason} "
                f"faces={original_faces}->{crop_result.cropped_face_count} "
                f"baked_world={crop_result.baked_world_space} "
                f"load_pos={crop_result.load_pos} load_scale={crop_result.load_scale:.4f} "
                f"load_quat={crop_result.load_quat_wxyz} "
                f"load_up={crop_result.load_up} load_front={crop_result.load_front} "
                f"file={crop_result.mesh_path}{bounds}"
            )
        else:
            print(
                "[collision-crop] WARNING: using original collider "
                f"reason={crop_result.reason} "
                f"faces={crop_result.original_face_count}->{crop_result.cropped_face_count} "
                f"load_pos={crop_result.load_pos} load_scale={crop_result.load_scale:.4f} "
                f"load_quat={crop_result.load_quat_wxyz} "
                f"load_up={crop_result.load_up} load_front={crop_result.load_front}"
            )
    else:
        print(f"[collision-crop] disabled mode={args.collision_crop_mode}")

    init_collision_query = None
    if args.init_collision_correction:
        try:
            collider_mesh_path = resolve_eden_asset_path(collision_collider_file)
            init_collision_query = BackgroundSupportQuery(
                collider_mesh_path,
                scene_scale=collision_collider_scale,
                root_pos=collision_collider_pos,
                root_quat_wxyz=collision_collider_quat,
                footprint_margin=args.init_collision_footprint_margin,
                surface_normal_z=args.init_collision_surface_normal_z,
                mesh_up=collision_collider_up,
                mesh_front=collision_collider_front,
            )
            print(
                "[init-collision] enabled "
                f"clearance={args.init_collision_clearance:.4f} "
                f"footprint_margin={args.init_collision_footprint_margin:.4f} "
                f"surface_normal_z={args.init_collision_surface_normal_z:.3f} "
                f"background={collider_mesh_path}"
            )
        except Exception as e:
            print(f"[init-collision] WARNING: could not build background query: {e}; using z-plane fallback only")
    nyx_texture_cache_dir = None
    franka_file_override = None
    robotiq_file_override = None
    widowx_file_override = None
    if args.splat_backend == "nyx":
        if args.cache_dir is not None:
            cache_root = args.cache_dir
        elif args.scene_root is not None:
            cache_root = os.path.join(rec_dir, ".cache", args.scene_name)
        else:
            cache_root = os.path.dirname(result_path) if result_path is not None else rec_dir
        os.makedirs(cache_root, exist_ok=True)
        nyx_texture_cache_dir = os.path.join(cache_root, "nyx_gltf_texture_cache")
        if args.nyx_robot_material_correction:
            robot_cache_dir = cache_root
            if args.robot == "franka":
                franka_source_xml = _resolve_robot_mjcf("franka")
                if franka_source_xml is None:
                    print("[nyx robot material] WARNING: could not resolve Franka MJCF; using original asset.")
                else:
                    franka_file_override = cached_adjusted_robot_mjcf_for_nyx(
                        franka_source_xml,
                        robot_cache_dir,
                        "franka",
                        bright_material_scale=args.nyx_robot_bright_material_scale,
                        bright_material_gamma=args.nyx_robot_bright_material_gamma,
                        dark_material_scale=args.nyx_robot_dark_material_scale,
                        dark_material_gamma=args.nyx_robot_dark_material_gamma,
                        specular_scale=args.nyx_robot_specular_scale,
                        shininess_scale=args.nyx_robot_shininess_scale,
                    )
                robotiq_source_xml = _resolve_robot_mjcf("robotiq")
                if robotiq_source_xml is None:
                    print("[nyx robot material] WARNING: could not resolve Robotiq MJCF; using original asset.")
                else:
                    robotiq_file_override = cached_adjusted_robot_mjcf_for_nyx(
                        robotiq_source_xml,
                        robot_cache_dir,
                        "robotiq",
                        bright_material_scale=args.nyx_robot_bright_material_scale,
                        bright_material_gamma=args.nyx_robot_bright_material_gamma,
                        dark_material_scale=args.nyx_robot_dark_material_scale,
                        dark_material_gamma=args.nyx_robot_dark_material_gamma,
                        specular_scale=args.nyx_robot_specular_scale,
                        shininess_scale=args.nyx_robot_shininess_scale,
                        continuous_robotiq_pads=(
                            args.gripper_collision_profile == "high-fidelity-eef"
                        ),
                    )
            elif args.robot == "widowx":
                widowx_source_xml = _resolve_robot_mjcf("widowx")
                if widowx_source_xml is None:
                    print("[nyx robot material] WARNING: could not resolve WidowX MJCF; using original asset.")
                else:
                    widowx_file_override = cached_adjusted_robot_mjcf_for_nyx(
                        widowx_source_xml,
                        robot_cache_dir,
                        "widowx",
                        bright_material_scale=args.nyx_robot_bright_material_scale,
                        bright_material_gamma=args.nyx_robot_bright_material_gamma,
                        dark_material_scale=args.nyx_robot_dark_material_scale,
                        dark_material_gamma=args.nyx_robot_dark_material_gamma,
                        specular_scale=args.nyx_robot_specular_scale,
                        shininess_scale=args.nyx_robot_shininess_scale,
                    )
        else:
            print("[nyx robot material] disabled; using original robot MJCF assets.")
    if (
        args.robot == "franka"
        and robotiq_file_override is None
        and args.gripper_collision_profile == "high-fidelity-eef"
    ):
        # The high-fidelity pad box is physics, not rendering: the gsplat backend and Nyx without
        # material correction get the same pads, with the materials left as they are (neutral scales),
        # so the gripper's contact model does not depend on render settings. (Eden's own 2F85 now ships
        # a different pad box, friction 1.2.)
        robotiq_source_xml = _resolve_robot_mjcf("robotiq")
        if robotiq_source_xml is None:
            print("[gripper pads] WARNING: could not resolve Robotiq MJCF; using its own pads.")
        else:
            if args.cache_dir is not None:
                pad_cache_root = args.cache_dir
            elif args.scene_root is not None:
                pad_cache_root = os.path.join(rec_dir, ".cache", args.scene_name)
            else:
                pad_cache_root = os.path.dirname(result_path) if result_path is not None else rec_dir
            os.makedirs(pad_cache_root, exist_ok=True)
            robotiq_file_override = cached_adjusted_robot_mjcf_for_nyx(
                robotiq_source_xml,
                pad_cache_root,
                "robotiq",
                bright_material_scale=1.0,
                bright_material_gamma=1.0,
                dark_material_scale=1.0,
                dark_material_gamma=1.0,
                specular_scale=1.0,
                shininess_scale=1.0,
                continuous_robotiq_pads=True,
            )
    object_metadata_by_count = load_scene_object_metadata(scene_meta_dir)
    if object_metadata_by_count:
        print(
            f"[object metadata] resolved {len(object_metadata_by_count)} canonical object record(s)"
        )
    else:
        print("[object metadata] WARNING: no object metadata found; using evaluator defaults")
    object_collision_selections: dict[str, ObjectCollisionSelection] = {}
    object_material_resolutions: dict[str, dict] = {}
    placement_specs: dict[str, ObjectPlacementSpec] | None = (
        {} if args.asset_init_randomization else None
    )
    scene_objects, object_quats = load_scene_objects(
        data_dir=scene_meta_dir,
        asset_dir=scene_asset_dir,
        z_plane=z_plane,
        init_collision_enabled=args.init_collision_correction,
        init_collision_clearance=args.init_collision_clearance,
        object_support_clearance=args.object_support_clearance,
        init_collision_query=init_collision_query,
        init_collision_fallback_support_z=z_plane,
        init_collision_background_support_max_z=z_plane + args.init_collision_clearance,
        init_collision_bottom_slab=args.init_collision_bottom_slab,
        nyx_texture_cache_dir=nyx_texture_cache_dir,
        nyx_texture_brightness=args.nyx_texture_brightness if args.splat_backend == "nyx" else 1.0,
        nyx_texture_saturation=args.nyx_texture_saturation if args.splat_backend == "nyx" else 1.0,
        nyx_texture_gamma=args.nyx_texture_gamma if args.splat_backend == "nyx" else 1.0,
        object_contact_profile=args.object_contact_profile,
        object_collision_profile=args.object_collision_profile,
        object_collision_decimate=args.object_collision_decimate,
        object_decompose_error_threshold=args.object_collision_decompose_error_threshold,
        object_coacd_threshold=args.object_collision_coacd_threshold,
        object_collision_legacy_face_num=args.object_collision_legacy_face_num,
        object_mass_floor=args.object_mass_floor,
        collision_selections_out=object_collision_selections,
        object_metadata_by_count=object_metadata_by_count,
        object_material_mode=args.object_material_mode,
        splat_backend=args.splat_backend,
        material_resolutions_out=object_material_resolutions,
        placement_specs_out=placement_specs,
    )
    print(
        f"[objects] loaded {len(scene_objects)} object(s) "
        f"in {time.perf_counter() - object_load_started:.3f}s"
    )
    object_material_manifest_path = os.path.join(rec_dir, "object_material_manifest.json")
    write_object_material_manifest(
        object_material_manifest_path,
        mode=args.object_material_mode,
        splat_backend=args.splat_backend,
        objects=object_material_resolutions,
    )
    print(f"[object material] manifest={object_material_manifest_path}")
    if args.physics_diagnostic_steps > 0:
        diagnostic_profile_path = os.path.splitext(args.physics_diagnostic_out)[0] + "_collision_profiles.json"
        write_collision_profile_manifest(diagnostic_profile_path, object_collision_selections)
        print(f"[collision profile] manifest={diagnostic_profile_path}")
    if args.robot == "franka":
        print(
            "[grasp] DROID contact scoping "
            f"object_profile={args.object_contact_profile}; Robotiq pad-only stiffness is enabled "
            "by the gripper preset; global constraint_timeconst remains unset"
        )

    if args.splat_backend == "nyx":
        check_nyx_vulkan_preflight(parser)

    # -------- Init Eden --------
    en.init(
        backend=gs.cpu if args.cpu else gs.gpu,
        debug=True,
        log_root_path="logs/world_lab_evaluate_with_scene",
        performance_mode=True
    )

    legacy_splat_opts = CustomSplatOptions(
        sh_degree=1,
        background=PCDOptions(
            path=(
                os.path.join(args.splat_dir, args.splat_ply_name)
                if args.splat_dir is not None
                else f"echo2/{args.scene_name}/{args.splat_ply_name}"
            ),
            scale=SCENE_SCALE,
            pos=splat_pos,
            quat=optimised_splat_quat,
        )
    )
    splat_opts = legacy_splat_opts
    if args.splat_backend == "nyx":
        from eden.envs.nyx_splat import NyxSplatEnvBase
        from eden.options.splat import NyxSplatOptions

        if args.nyx_key_light_type == "area":
            raise ValueError(
                "--nyx-key-light-type=area needs area-light support that no gs-nyx-plugin release ships and "
                "Eden's Nyx env no longer patches in (eden#1246). Use --nyx-key-light-type point (the default)."
            )

        key_light = {
                "type": args.nyx_key_light_type,
                "pos": (
                    collider_pos[0] + args.nyx_point_x_offset,
                    collider_pos[1] + args.nyx_point_y_offset,
                    collider_pos[2] + args.nyx_point_z_offset,
                ),
                "color": (1.0, 0.96, 0.90),
                "intensity": args.nyx_point_intensity,
                "range": 100.0,
                "shadow": args.nyx_point_shadow,
            }
        nyx_lights = [key_light]
        if args.nyx_table_bounce_fallback_intensity > 0.0:
            from robotarena360.render.gaussian_shadow import build_table_bounce_spot_lights

            bounce_descriptor_path = operation_surface_render_receiver_path or operation_surface_path
            bounce_selected = {}
            if bounce_descriptor_path and os.path.exists(bounce_descriptor_path):
                try:
                    with open(bounce_descriptor_path, "r", encoding="utf-8") as handle:
                        bounce_selected = (json.load(handle).get("selected") or {})
                except (OSError, ValueError):
                    bounce_selected = {}
            bounce_footprint = (bounce_selected.get("footprints") or {}).get("lighting")
            bounce_material = bounce_selected.get("material") or {}
            bounce_lights = build_table_bounce_spot_lights(
                bounce_footprint or {},
                bounce_material,
                total_intensity=float(args.nyx_table_bounce_fallback_intensity),
            )
            nyx_lights.extend(bounce_lights)
            print(
                "[render] table-bounce fallback "
                f"intensity={args.nyx_table_bounce_fallback_intensity:.3f} spots={len(bounce_lights)}"
            )
        # Eden's Nyx env places a splat at PCDOptions.pos (its final world position) and ignores
        # PCDOptions.scale (eden#1246): the scene scale is baked into a cached PLY and the splat sits at
        # the world translation (tx, ty, tz) = collider_pos, as the legacy scale * pos convention did.
        # Splat options keep their PCDs as extras collected into ``pcds``; there is no ``background`` field.
        legacy_background = legacy_splat_opts.pcds["background"]
        nyx_background = PCDOptions(
            path=scaled_splat_ply(
                resolve_eden_asset_path(legacy_background.path),
                float(SCENE_SCALE),
                cache_dir=(
                    os.path.join(args.cache_dir, "scaled_splats")
                    if args.cache_dir is not None
                    else None
                ),
            ),
            pos=collider_pos,
            quat=optimised_splat_quat,
        )
        splat_opts = NyxSplatOptions(
            background=nyx_background,
            spp=args.nyx_spp,
            denoise=args.nyx_denoise,
            # --nyx-max-path-depth is not forwarded: no gs-nyx-plugin release has a path-depth setting, and
            # NyxSplatOptions rejects one. The flag stays for nyx_visual_calibration.py's records.
            lights=nyx_lights,
            env_map_paths=[NyxSplatEnvBase._default_constant_env_map_uri(args.nyx_env_brightness)],
            tone_mapper=args.nyx_tone_mapper,
        )
        print(
            f"[render] Nyx backend selected; scene scale {float(SCENE_SCALE):.6g} is baked into "
            f"{nyx_background.path}. Default Nyx point lighting and a neutral environment "
            f"map are enabled for rigid GLB visibility "
            f"(env={args.nyx_env_brightness:.3f}, "
            f"spp={args.nyx_spp}, denoise={args.nyx_denoise}, "
            f"key_light={args.nyx_key_light_type}:{args.nyx_point_intensity:.1f}, "
            f"key_light_pos=({collider_pos[0] + args.nyx_point_x_offset:.2f},"
            f"{collider_pos[1] + args.nyx_point_y_offset:.2f},"
            f"{collider_pos[2] + args.nyx_point_z_offset:.2f}), "
            f"tone={args.nyx_tone_mapper}, "
            f"texture_brightness={args.nyx_texture_brightness:.2f}, "
            f"texture_saturation={args.nyx_texture_saturation:.2f}, "
            f"texture_gamma={args.nyx_texture_gamma:.2f}, "
            f"robot_material_correction={args.nyx_robot_material_correction}, "
            f"robot_bright_scale={args.nyx_robot_bright_material_scale:.2f}, "
            f"robot_bright_gamma={args.nyx_robot_bright_material_gamma:.2f}, "
            f"robot_dark_scale={args.nyx_robot_dark_material_scale:.2f}, "
            f"robot_dark_gamma={args.nyx_robot_dark_material_gamma:.2f}, "
            f"robot_specular_scale={args.nyx_robot_specular_scale:.2f}, "
            f"robot_shininess_scale={args.nyx_robot_shininess_scale:.2f}, "
            f"raster_ambient_scale={args.nyx_raster_ambient_scale:.2f}, "
            f"raster_directional_scale={args.nyx_raster_directional_scale:.2f})."
        )

    optimised_collider = EntityOptions(
        # file="worldlabs/modern_kitchen/modern_kitchen_no_ceiling.glb",
        file=collision_collider_file,
        scale=collision_collider_scale,
        up=collision_collider_up,
        front=collision_collider_front,
        default_root_pos=collision_collider_pos,
        default_root_quat=collision_collider_quat,
        is_fixed_base=True,
        convexify=True,
        coacd_threshold=0.01,
        decimate_face_num=5000,
        decompose_object_error_threshold=0.0,
        decimate_aggressiveness=2,
        coacd_preprocess_resolution=150,
        vis_mode="collision",
        visualization=args.splat_backend != "nyx",
        material=RigidMaterialOptions(sdf_cell_size=args.sdf_cell_size),
    )
    if args.splat_backend == "nyx":
        print("[render] Nyx background collider visualization disabled; collision remains active.")

    if args.operation_surface_physics_mode == "legacy":
        physics_surface_path = operation_surface_path
        physics_surface_mode = "solid"
    elif args.operation_surface_physics_mode == "polygon":
        if operation_surface_render_receiver_path is None:
            parser.error("--operation-surface-physics-mode polygon requires --operation_surface_render_receiver_json")
        physics_surface_path = operation_surface_render_receiver_path
        physics_surface_mode = "physics_polygon"
    else:
        physics_surface_path = operation_surface_render_receiver_path or operation_surface_path
        physics_surface_mode = (
            "physics_polygon" if operation_surface_render_receiver_path is not None else "solid"
        )
    surface_contact_sol_params = (
        {".*": DROID_OBJECT_SOL_PARAMS}
        if args.operation_surface_contact_profile == "droid-stiff"
        else None
    )
    if args.operation_surface_physics_mode == "off":
        operation_surface_entities, operation_surface_names = {}, []
    else:
        operation_surface_entities, operation_surface_names = load_operation_surface_boxes(
            physics_surface_path,
            mode=physics_surface_mode,
            visualization=False,
            collision=True,
            collision_thickness=args.operation_surface_collision_thickness,
            contact_sol_params=surface_contact_sol_params,
        )
    if operation_surface_names:
        print(
            "[surface] loaded clean operation-surface collider(s): "
            + ", ".join(operation_surface_names)
            + f" path={physics_surface_path} mode={physics_surface_mode} "
            + f"min_thickness={args.operation_surface_collision_thickness:.3f}m "
            + f"contact_profile={args.operation_surface_contact_profile}"
        )
    elif args.operation_surface_physics_mode == "off":
        print("[surface] fitted physics surface disabled; background collider is the only support.")

    render_receiver_entities = {}
    render_receiver_names = []
    lighting_footprint = None
    if args.splat_backend == "nyx" and args.nyx_render_operation_surface:
        render_receiver_path = operation_surface_render_receiver_path or operation_surface_path
        if render_receiver_path is None:
            print(
                "[surface] WARNING: --nyx-render-operation-surface is enabled, but no "
                "operation-surface or render-receiver JSON was found; falling back without "
                "a visible tabletop proxy."
            )
        else:
            receiver_descriptor: dict = {}
            try:
                with open(render_receiver_path, "r", encoding="utf-8") as handle:
                    receiver_descriptor = json.load(handle)
            except (OSError, ValueError):
                receiver_descriptor = {}
            selected_receiver = receiver_descriptor.get("selected") or {}
            lighting_footprint = (selected_receiver.get("footprints") or {}).get("lighting")
            descriptor_version = int(receiver_descriptor.get("version", 1))
            receiver_material = selected_receiver.get("material") or {}
            if args.nyx_shadow_mode == "legacy-visible":
                texture_aspect = None
                footprint_uv = np.asarray(
                    (lighting_footprint or {}).get("boundary_uv")
                    or (lighting_footprint or {}).get("vertices_uv")
                    or [],
                    dtype=np.float64,
                )
                if footprint_uv.ndim == 2 and footprint_uv.shape[0] >= 3:
                    footprint_span = np.ptp(footprint_uv, axis=0)
                    if footprint_span[1] > 1e-6:
                        texture_aspect = float(footprint_span[0] / footprint_span[1])
                albedo_linear = np.clip(
                    np.asarray(receiver_material.get("albedo_linear") or [], dtype=np.float64),
                    0.0,
                    1.0,
                )
                target_table_srgb = None
                if albedo_linear.shape == (3,):
                    target_table_srgb = tuple(
                        np.where(
                            albedo_linear <= 0.0031308,
                            12.92 * albedo_linear,
                            1.055 * np.power(albedo_linear, 1.0 / 2.4) - 0.055,
                        ).tolist()
                    )
                if args.scene_root is not None:
                    _bg_dir = os.path.join(args.scene_root, "scene_background")
                else:
                    _bg_dir = f"{args.scene_data_dir}/scene_background/{args.scene_name}"
                _hybrid_texture = os.path.join(_bg_dir, "tabletop_hybrid", "surface_texture.png")
                _surface_texture = os.path.join(_bg_dir, "surface", "surface_texture.png")
                operation_surface_texture = cached_adjusted_image_texture_for_nyx(
                    _hybrid_texture if os.path.exists(_hybrid_texture) else _surface_texture,
                    nyx_texture_cache_dir,
                    brightness=float(args.nyx_operation_surface_brightness),
                    target_aspect=texture_aspect,
                    target_median_srgb=target_table_srgb,
                )
                operation_surface_surface = gs.surfaces.Plastic(
                    diffuse_texture=gs.textures.ImageTexture(image_path=operation_surface_texture),
                    roughness=0.9,
                    metallic=0.0,
                )
                material_source = "legacy_cropped_texture"
            else:
                albedo = receiver_material.get("albedo_linear", args.nyx_operation_surface_color)
                operation_surface_surface = gs.surfaces.Plastic(
                    color=tuple(float(np.clip(value, 0.0, 1.0)) for value in albedo),
                    roughness=float(receiver_material.get("roughness", 0.9)),
                    metallic=float(receiver_material.get("metallic", 0.0)),
                    double_sided=True,
                )
                material_source = str(receiver_material.get("source", "cli_color_fallback"))
            # Every v2 mode uses the single smooth polygon. Old descriptors
            # automatically fall back to support boxes in the runtime loader.
            render_receiver_mode = "lighting_polygon"
            try:
                render_receiver_entities, render_receiver_names = load_operation_surface_boxes(
                    render_receiver_path,
                    mode=render_receiver_mode,
                    name_prefix="operation_surface_render_receiver",
                    visualization=True,
                    collision=False,
                    surface=operation_surface_surface,
                    z_offset=args.nyx_operation_surface_z_offset,
                )
            except ValueError as exc:
                if operation_surface_render_receiver_path is not None and "no selected candidate" in str(exc):
                    print(
                        "[surface] render receiver JSON has no selected receiver; "
                        "skipping visible tabletop proxy."
                    )
                else:
                    raise
            if render_receiver_names:
                print(
                    "[surface] Nyx operation-surface render receiver enabled "
                    f"path={render_receiver_path} mode={render_receiver_mode} "
                    f"z_offset={args.nyx_operation_surface_z_offset:.4f} "
                    f"brightness={args.nyx_operation_surface_brightness:.2f} "
                    f"shadow_mode={args.nyx_shadow_mode} material={material_source} "
                    f"descriptor_version={descriptor_version} "
                    f"polygon_fallback={render_receiver_mode == 'lighting_polygon' and lighting_footprint is None} "
                    f"bounce_test={nyx_bounce_test_result} "
                    f"entities={', '.join(render_receiver_names)}"
                )

    robot_cfg = build_robot(
        args.robot,
        args.model,
        franka_initial_arm_q=droid_initial_arm_q,
        gripper_collision_profile=args.gripper_collision_profile,
        arm_gain_profile=args.arm_gain_profile,
        arm_kp_scale=args.arm_kp_scale,
        arm_kd_scale=args.arm_kd_scale,
        franka_file_override=franka_file_override,
        robotiq_file_override=robotiq_file_override,
        widowx_file_override=widowx_file_override,
        gripper_mount_yaw_deg=args.gripper_mount_yaw_deg,
    )
    control_dt = float(sim_dt * decimation)
    policy_action_period_s = (
        # Eden's pi DROID setups execute one action row per DROID control step.
        DROID_CONTROL_PERIOD_S
        if args.model == "pi" and robot_cfg["name"] == "franka"
        else (
            # DROID clients run at DROID's 15 Hz control rate (Galaxea droid-franka-client, GR00T
            # main_gr00t.py, and the RobotEnv control_hz=15 data MolmoAct2-DROID and
            # Cosmos3-Nano-Policy-DROID were trained on; those two used the legacy 64 ms period
            # before Eden's clients started checking it).
            1.0 / 15.0
            if args.model == "galaxea"
            or (args.model in ("gr00t", "molmoact2", "cosmos3") and robot_cfg["name"] == "franka")
            else (
                RLDX_DROID_ACTION_PERIOD_S
                if args.model == "rldx"
                else (
                    0.064
                    if (
                        robot_cfg["name"] == "franka"
                        and args.model in FRANKA_50HZ_POLICY_MODELS
                    )
                    else control_dt
                )
            )
        )
    )
    separate_policy_clock_enabled = (
        args.model in FRANKA_50HZ_POLICY_MODELS
        and robot_cfg["name"] == "franka"
        and args.sim_timing_profile == "stable-1ms"
    )
    if args.render_cadence == "action" and not separate_policy_clock_enabled:
        parser.error(
            "--render-cadence action requires the stable-1ms Franka 50 Hz timing profile "
            "with a separate policy clock."
        )
    if args.settle_gate:
        if not separate_policy_clock_enabled:
            parser.error(
                "--settle-gate requires the current Franka 50 Hz timing profile "
                "with a separate policy clock."
            )
        settle_controller_kind = resolve_arm_controller_kind(args, robot_cfg, pi_droid_profile)
        if settle_controller_kind != "joint_position":
            parser.error(
                "--settle-gate only supports joint-position arm controllers; "
                f"got {settle_controller_kind!r}."
            )
        if args.settle_gate_threshold_rad <= 0.0 or args.settle_gate_max_wait_steps < 0:
            parser.error(
                "--settle-gate-threshold-rad must be positive and "
                "--settle-gate-max-wait-steps must be >= 0."
            )
        print(
            f"Settle gate: enabled threshold={args.settle_gate_threshold_rad} rad "
            f"max_wait={args.settle_gate_max_wait_steps} ticks"
        )
    delay_steps, delay_source = resolve_franka_receiver_delay_steps(
        requested_steps=args.arm_action_delay_steps,
        profile_steps=int(robot_cfg.get("arm_action_delay_steps", 0)),
        current_50hz_timing=separate_policy_clock_enabled,
    )
    if separate_policy_clock_enabled:
        expected_control_dt = 0.020
        if abs(control_dt - expected_control_dt) > 1e-12:
            raise ValueError(
                f"{args.model} DROID Polaris timing requires a 20 ms control period, "
                f"got {control_dt:.9f}s"
            )
    robot_cfg["arm_action_delay_steps"] = delay_steps
    robot_cfg["arm_action_delay_s"] = delay_steps * control_dt
    robot_cfg["arm_action_delay_source"] = delay_source
    wrist_camera_mount = resolve_wrist_camera_mount(
        robot_cfg,
        args.wrist_camera_profile,
        mount_yaw_deg=(
            args.wrist_mount_yaw_deg
            if args.wrist_mount_yaw_deg is not None
            else args.gripper_mount_yaw_deg
        ),
    )
    print(f"[robot] using {args.robot}  ee_link={robot_cfg['ee_link']}  arm_dofs={robot_cfg['arm_dofs']}")
    print(
        "[camera] wrist mount "
        f"profile={wrist_camera_mount['profile']} "
        f"link={wrist_camera_mount['attach_entity_name']}."
        f"{wrist_camera_mount['attach_link_name']} "
        f"offset={wrist_camera_mount['attach_offset']} "
        f"quat={wrist_camera_mount['attach_quat']}"
    )
    if args.robot == "franka":
        print(
            "[robot] composite="
            f"{robot_cfg['composite']} arm_profile={robot_cfg['arm_profile']} "
            f"receiver_delay={robot_cfg.get('arm_action_delay_steps', 0)}steps/"
            f"{1000.0 * robot_cfg.get('arm_action_delay_s', 0.0):.1f}ms "
            f"gain_scale=kp:{robot_cfg['arm_kp_scale']:.3f}/kd:{robot_cfg['arm_kd_scale']:.3f} "
            f"gripper_collision_profile={robot_cfg['gripper_collision_profile']} "
            f"gripper_decimate={robot_cfg['gripper_collision_decimate']} "
            f"continuous_pad_boxes={robot_cfg['gripper_continuous_pad_boxes']} "
            f"gripper_collision={robot_cfg['collision_link_patterns']} "
            f"grasp_mode={'weld fallback' if args.use_weld else 'native Robotiq'}"
        )

    # The fitted operation-surface boxes stay in the weld/collision ignore list.
    # In legacy they are collision-only. In Nyx they may be visible as a small
    # tabletop proxy, but they still should not be treated as splat background
    # mask entities.
    collision_background_entity_names = ["background", "plane", *operation_surface_names]

    rldx_action_obs_kwargs = (
        {
            "rldx_setup": args.rldx_setup,
            "rldx_action_scale": args.rldx_action_scale,
            "rldx_rot_scale": args.rldx_rot_scale,
            "rldx_arm_route": args.rldx_arm_route,
            "rldx_gripper_open_threshold": args.rldx_gripper_open_threshold,
            "rldx_gripper_close_threshold": args.rldx_gripper_close_threshold,
            "rldx_gripper_hold_steps": args.rldx_gripper_hold_steps,
        }
        if args.model == "rldx"
        else {}
    )
    action_options, observation_options = build_action_obs_options(
        args.model,
        args.wrist,
        robot_cfg,
        pi_droid_profile=pi_droid_profile,
        use_weld=args.use_weld,
        background_entity_names=collision_background_entity_names,
        cosmos3_secondary_camera=cosmos3_secondary_camera,
        galaxea_gripper_mode=args.galaxea_gripper_mode,
        galaxea_gripper_snap_threshold=args.galaxea_gripper_snap_threshold,
        molmoact2_continuous_gripper=args.molmoact2_continuous_gripper,
        **rldx_action_obs_kwargs,
    )

    scene_kwargs = assemble_scene_kwargs(
        background=optimised_collider,
        robot=robot_cfg["robot"],
        plane=PlaneOptions(default_root_pos=(collider_pos[0], collider_pos[1], collider_pos[2] - 2.0)),
        scene_objects=scene_objects,
        operation_surface_entities=operation_surface_entities,
        render_receiver_entities=render_receiver_entities,
        gripper=robot_cfg["gripper"],
        attachments=robot_cfg["attachments"],
    )

    # Brighten the rasterizer-rendered GLB objects. The splat is unaffected
    # (it has its own SH-based shading); these options drive Genesis's
    # pyrender rasterizer used for the rigid object meshes. EnvBase already
    # forwards allowed EnvOptions extras into the Genesis Scene constructor;
    # EvaluationEnvOptions opts into that hook without modifying Eden.
    raster_ambient_scale = args.nyx_raster_ambient_scale if args.splat_backend == "nyx" else 1.0
    raster_directional_scale = args.nyx_raster_directional_scale if args.splat_backend == "nyx" else 1.0
    bright_vis = gs.options.VisOptions(
        ambient_light=tuple(0.5 * float(raster_ambient_scale) for _ in range(3)),
        lights=[
            {"type": "directional", "dir": (-1, -1, -1), "color": (1.0, 1.0, 1.0), "intensity": 4.0 * float(raster_directional_scale)},
            {"type": "directional", "dir": ( 1,  1, -1), "color": (1.0, 1.0, 1.0), "intensity": 2.0 * float(raster_directional_scale)},
            {"type": "directional", "dir": ( 0,  0,  1), "color": (1.0, 1.0, 1.0), "intensity": 1.5 * float(raster_directional_scale)},
        ],
    )
    if args.splat_backend == "nyx":
        print(
            "[render] Nyx rasterizer light scale "
            f"ambient={raster_ambient_scale:.2f} directional={raster_directional_scale:.2f}"
        )

    # Timing was resolved immediately after CLI parsing so output paths and the
    # physics config agree. DROID uses a 1 ms effective rigid timestep for the
    # tuned Robotiq while decimation preserves each policy's control cadence.
    print(
        f"[ctrl] sim_dt={sim_dt}  sim_substeps={sim_substeps}  "
        f"effective_rigid_dt={sim_dt / sim_substeps}  decimation={decimation}  "
        f"→ {1.0 / (sim_dt * decimation):.2f} Hz profile={args.sim_timing_profile}  "
        f"noslip_iterations={args.noslip_iterations}"
    )
    if separate_policy_clock_enabled:
        print(
            f"[ctrl] {args.model} action clock "
            f"period={1000.0 * policy_action_period_s:.1f}ms "
            f"→ {1.0 / policy_action_period_s:.3f}Hz"
        )
        if args.model == "pi":
            print(
                "[ctrl] Pi chunk contract "
                f"pred_horizon={pi_droid_profile.pred_action_horizon} "
                f"exec_horizon={pi_droid_profile.exec_horizon} "
                f"open_loop={pi_droid_profile.exec_horizon * policy_action_period_s:.3f}s"
            )

    camera_background_entity_names = ["background", "plane"]
    # The gsplat env shows the splat behind these entities only in a camera that declares a
    # SplatComposite overlay (Eden's replacement for CameraOptions.background_entities). Nyx
    # path-traces the splat itself; its sensor cameras never composited a background.
    if args.splat_backend == "nyx":
        camera_background_kwargs = {}
    else:
        from eden.entities.camera_overlays import SplatComposite

        camera_background_kwargs = {
            "overlays": [SplatComposite.configure(entities=list(camera_background_entity_names))]
        }

    # Keep the environment's own episode horizon beyond the requested policy
    # rollout.  Derive this from the selected policy profile rather than
    # assuming a fixed action frequency (the official Pi DROID profile uses a
    # 64 ms action period, so 1,200 actions require 76.8 seconds).
    requested_rollout_s = args.max_steps * (
        policy_action_period_s if separate_policy_clock_enabled else control_dt
    )
    episode_length_s = max(
        100.0,
        requested_rollout_s
        + float(robot_cfg.get("arm_action_delay_s", 0.0))
        + 5.0,
    )
    print(
        f"[ctrl] episode horizon={episode_length_s:.1f}s "
        f"for requested rollout={requested_rollout_s:.1f}s"
    )

    # `splat_options` lives on the config root (it selects the env class), and each backend has
    # its own config leaf: Nyx is a non-RL `EdenConfig` leaf (no termination surface), while the
    # gsplat backend keeps the RL leaf.
    if args.splat_backend == "nyx":
        cfg_cls = EdenNyxSplatConfig
        rl_cfg_kwargs = {}
    else:
        cfg_cls = EdenSplatRLConfig
        rl_cfg_kwargs = {"termination_options": None}

    cfg = cfg_cls(
        env_options=EvaluationEnvOptions(
            num_envs=1,
            episode_length_s=episode_length_s,
            sim_dt=sim_dt,
            sim_substeps=sim_substeps,
            decimation=decimation,
            vis_options=bright_vis,
            noslip_iterations=args.noslip_iterations,
            ls_iterations=100,
            iterations=100,
            max_collision_pairs=2000,
        ),
        splat_options=splat_opts,
        scene_options=CustomSceneOptions(**scene_kwargs),
        cameras_options=CamerasOptions(
            **{
                exterior_name: CameraOptions(
                    cam_pos=tuple(float(v) for v in exterior_pos),
                    cam_lookat=tuple(float(v) for v in exterior_lookat),
                    cam_up=tuple(float(v) for v in exterior_up),
                    cam_fov=float(fov_y),
                    cam_resolution=(W, H),
                    **camera_background_kwargs,
                )
                for exterior_name, exterior_pos, exterior_lookat, exterior_up in exterior_camera_views
            },
            wrist_camera=CameraOptions(
                # Base wrist intrinsics give a 320x180 render (W=2*cx, H=2*cy);
                # --wrist-render-scale multiplies the top two rows so the FOV is
                # unchanged while the resolution scales.
                cam_intrinsic= np.array(
                    [
                        [184.5 * args.wrist_render_scale,   0.0, 160.0 * args.wrist_render_scale],
                        [  0.0, 184.5 * args.wrist_render_scale,  90.0 * args.wrist_render_scale],
                        [  0.0,   0.0,   1.0],
                    ]
                ),
                # K if args.robot == "widowx" else np.array(
                #     [[1280 * 2.8 / 5.376, 0.0, 1280 / 2],
                #     [0.0, 720 * 2.8 / 3.024, 720 / 2],
                #     [0.0, 0.0, 1.0],]
                # ),
                attach_entity_name=wrist_camera_mount["attach_entity_name"],
                attach_link_name=wrist_camera_mount["attach_link_name"],
                attach_offset=wrist_camera_mount["attach_offset"],
                attach_quat=wrist_camera_mount["attach_quat"],
                **camera_background_kwargs,
            ),
        ),
        action_options=action_options,
        observation_options=observation_options,
        language_instructions=[task_description],
        **rl_cfg_kwargs,
    )

    if args.dev:
        cfg.env_options.show_camera_frustums = True
        cfg.env_options.show_world_frame = True

    cfg.save_as_json()

    if args.splat_backend == "nyx":
        env = NyxSplatEnvBase.from_config(
            cfg,
            show_viewer=args.vis and args.dev,
            eval_mode=True,
        )
    else:
        env = SplatRLEnvBase.from_config(cfg, show_viewer=args.vis and args.dev, eval_mode=True)

    gripper_entity_name = robot_cfg["gripper_entity"]
    if gripper_entity_name != "robot":
        entity_order = list(env.entities)
        robot_index = entity_order.index("robot")
        gripper_index = entity_order.index(gripper_entity_name)
        if gripper_index != robot_index + 1:
            raise RuntimeError(
                "Attached robot entities are not consecutive before Genesis build: "
                f"robot_index={robot_index}, {gripper_entity_name}_index={gripper_index}, "
                f"order={entity_order}"
            )
        print(
            "[scene] attachment-safe entity order "
            f"robot_index={robot_index} {gripper_entity_name}_index={gripper_index}"
        )

    gaussian_shadow_renderer = None
    gaussian_shadow_subset_name = None
    if (
        args.nyx_shadow_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"}
        or nyx_visual_calibration_enabled(args)
    ):
        from robotarena360.render.gaussian_depth_splat_renderer import GaussianDepthSplatRenderer

        gaussian_shadow_renderer = GaussianDepthSplatRenderer(
            sh_degree=legacy_splat_opts.sh_degree,
            bg_color=legacy_splat_opts.bg_color,
            device=env.device,
        )
        gaussian_shadow_renderer.add_splats(legacy_splat_opts.pcds)
        print(
            "[render] Gaussian-only clean background enabled for "
            f"{args.nyx_shadow_mode}; simulation entities will never be moved for compositing."
        )
        if args.nyx_shadow_mode == "gaussian-depth" and lighting_footprint is not None:
            from robotarena360.render.gaussian_shadow import footprint_mask_from_world_points

            gaussian_xyz_world = (
                gaussian_shadow_renderer.world_xyz.detach().cpu().numpy()
            )
            prior_origin = np.asarray(lighting_footprint["plane_origin"], dtype=np.float64)
            prior_normal = np.asarray(lighting_footprint["plane_normal"], dtype=np.float64)
            prior_normal /= max(float(np.linalg.norm(prior_normal)), 1e-12)
            prior_band = float((receiver_descriptor.get("parameters") or {}).get("gaussian_plane_band", 0.025))
            gaussian_surface_prior = (
                np.abs((gaussian_xyz_world - prior_origin[None, :]) @ prior_normal) <= prior_band
            )
            gaussian_surface_prior &= footprint_mask_from_world_points(
                gaussian_xyz_world,
                lighting_footprint,
            )
            if gaussian_surface_prior.any():
                gaussian_shadow_subset_name = "operation_surface"
                gaussian_shadow_renderer.register_subset(
                    gaussian_shadow_subset_name,
                    torch.as_tensor(gaussian_surface_prior, device=gaussian_shadow_renderer.device),
                )
                print(
                    "[render] Gaussian-depth persistent surface subset "
                    f"count={int(gaussian_surface_prior.sum())}/{len(gaussian_surface_prior)} "
                    f"plane_band={prior_band:.4f}"
                )
            else:
                print(
                    "[render] WARNING: Gaussian-depth surface prior is empty; "
                    "the mode will use full-scene Gaussian buffers and retain per-pixel footprint rejection."
                )
        for shadow_camera_name in (*exterior_camera_names, "wrist_camera"):
            shadow_camera = env.cameras.get(shadow_camera_name)
            if shadow_camera is None:
                continue
            shadow_width, shadow_height = (int(v) for v in shadow_camera.cam_resolution)
            shadow_fov_y = math.radians(float(shadow_camera.cam_fov))
            shadow_fov_x = 2.0 * math.atan(
                math.tan(0.5 * shadow_fov_y) * float(shadow_width) / max(float(shadow_height), 1.0)
            )
            gaussian_shadow_renderer.add_camera(
                shadow_camera_name,
                fov_x=shadow_fov_x,
                fov_y=shadow_fov_y,
                width=shadow_width,
                height=shadow_height,
            )
    nyx_shadow_segmentation_cameras = {}
    effective_shadow_temporal_history_main = args.nyx_shadow_temporal_history_main
    effective_shadow_temporal_history_wrist = args.nyx_shadow_temporal_history_wrist
    if args.render_cadence == "action" and separate_policy_clock_enabled:
        effective_shadow_temporal_history_main = temporal_history_weight_for_cadence(
            args.nyx_shadow_temporal_history_main,
            source_period_s=control_dt,
            target_period_s=policy_action_period_s,
        )
        effective_shadow_temporal_history_wrist = temporal_history_weight_for_cadence(
            args.nyx_shadow_temporal_history_wrist,
            source_period_s=control_dt,
            target_period_s=policy_action_period_s,
        )
        print(
            "[render] temporal shadow history rescaled for action cadence "
            f"main:{args.nyx_shadow_temporal_history_main:.3f}->"
            f"{effective_shadow_temporal_history_main:.3f} "
            f"wrist:{args.nyx_shadow_temporal_history_wrist:.3f}->"
            f"{effective_shadow_temporal_history_wrist:.3f}"
        )
    use_receiver_compositor = args.nyx_shadow_composite or args.nyx_shadow_mode in {
        "native-catcher",
        "plane-catcher",
        "gaussian-depth",
        "gaussian-gbuffer",
    }
    if (use_receiver_compositor and render_receiver_names) or nyx_visual_calibration_enabled(args):
        nyx_shadow_segmentation_cameras = prepare_nyx_receiver_shadow_segmentation_cameras(
            env,
            camera_names=[*exterior_camera_names, "wrist_camera"],
            matte_scale=args.nyx_matte_scale,
        )
    nyx_shadow_light_camera = None
    if args.nyx_shadow_mode in {"plane-catcher", "gaussian-depth", "gaussian-gbuffer"} and render_receiver_names:
        nyx_shadow_light_camera = prepare_nyx_shadow_light_camera(
            env,
            position=(
                collider_pos[0] + args.nyx_point_x_offset,
                collider_pos[1] + args.nyx_point_y_offset,
                collider_pos[2] + args.nyx_point_z_offset,
            ),
            lookat=tuple(float(v) for v in collider_pos),
            resolution=args.nyx_shadow_map_resolution,
            fov=90.0,
        )
    env_build_started = time.perf_counter()
    env.build()
    print(f"[performance] env.build={time.perf_counter() - env_build_started:.3f}s")
    if args.splat_backend == "nyx":
        probe_nyx_shadow_only_visibility_support(env, ["background", *operation_surface_names, *render_receiver_names])

    for surface_name in [*operation_surface_names, *render_receiver_names]:
        if surface_name in env.entities:
            surface_options = operation_surface_entities.get(surface_name) or render_receiver_entities[surface_name]
            surface_quat = surface_options.default_root_quat
            env.entities[surface_name].set_quat(surface_quat, relative=False)

    # Objects are NOT re-oriented here. Eden's post_build already wrote each object's
    # default_root_quat (== object_quats) in the authored mesh frame (relative=True), the frame
    # the transformations.json / GPT6 poses are expressed in. The old evaluator re-applied it
    # with relative=False: harmless on Genesis 1.2, but on Genesis >= 1.4 that is the solver frame
    # (centre of mass + principal axes of a free body), so every object came out rotated by its
    # own inertial alignment (droid2's tiger by 12 deg, enough to topple it) and reset_state below
    # captured that pose for every episode.

    shadow_excluded_names = {
        *camera_background_entity_names,
        *operation_surface_names,
        *render_receiver_names,
    }
    shadow_foreground_names = [
        name for name in env.entities if name not in shadow_excluded_names
    ]

    # gaussian-gbuffer-only compositor options; empty for every other mode so
    # the existing install calls are byte-identical.
    gbuffer_compositor_kwargs: dict[str, object] = {}
    if args.nyx_shadow_mode == "gaussian-gbuffer":
        from robotarena360.render.gaussian_shadow_gbuffer import GBufferShadowParams

        gbuffer_compositor_kwargs = {
            "gbuffer_params": GBufferShadowParams(
                bias_constant=args.nyx_shadow_bias_constant,
                bias_slope=args.nyx_shadow_bias_slope,
                normal_offset_texels=args.nyx_shadow_normal_offset,
                filter_radius_world=args.nyx_shadow_filter_radius,
                filter_radius_max_world=args.nyx_shadow_filter_radius_max,
                light_radius_world=args.nyx_shadow_light_radius,
                pcss_search_height=args.nyx_shadow_pcss_search_height,
                pcf_samples=args.nyx_shadow_pcf_samples,
                blocker_samples=args.nyx_shadow_blocker_samples,
                nl_gate_low=float(args.nyx_shadow_nl_gate[0]),
                nl_gate_high=float(args.nyx_shadow_nl_gate[1]),
                contact_ao_strength=args.nyx_shadow_contact_ao,
                contact_ao_radius_world=args.nyx_shadow_contact_ao_radius,
            ),
            "gbuffer_alpha_threshold": args.nyx_shadow_alpha_threshold,
            "gbuffer_depth_edge_rel": args.nyx_shadow_depth_edge_rel,
            "gbuffer_dist_threshold": args.nyx_shadow_dist_reject,
            "gbuffer_normal_smooth_radius": args.nyx_shadow_normal_smooth,
            "receiver_radius": args.nyx_shadow_receiver_radius,
            "outside_footprint_weight": args.nyx_shadow_outside_footprint_weight,
            "foreground_exclusion_pad": args.nyx_shadow_foreground_pad,
            "strength_mode": args.nyx_shadow_strength_mode,
            "frustum_fit_mode": args.nyx_shadow_frustum_fit,
            "frustum_pad_deg": args.nyx_shadow_frustum_pad_deg,
            "debug_dir": args.nyx_shadow_debug_dir,
            "debug_every": args.nyx_shadow_debug_every,
        }

    def refit_shadow_light_frustum(reason: str) -> None:
        """Fit the shared light camera to the workspace (gaussian-gbuffer only)."""
        if (
            args.nyx_shadow_mode != "gaussian-gbuffer"
            or args.nyx_shadow_frustum_fit == "fixed"
            or nyx_shadow_light_camera is None
        ):
            return
        from robotarena360.render.nyx_shadow_composite import refit_nyx_shadow_light_frustum

        refit_nyx_shadow_light_frustum(
            env,
            nyx_shadow_light_camera,
            foreground_names=shadow_foreground_names,
            lighting_footprint=lighting_footprint,
            pad_deg=args.nyx_shadow_frustum_pad_deg,
            mode="episode",
            reason=reason,
        )
        for compositor in getattr(env, "_nyx_shadow_compositors", []):
            compositor.reset_temporal_history()

    if use_receiver_compositor:
        if not render_receiver_names:
            print(
                "[render] WARNING: --nyx-shadow-composite requested, but no render receiver "
                "entities were loaded; leaving Nyx cameras unmodified."
            )
        else:
            for exterior_name in exterior_camera_names:
                # The recorded clean-background plate only matches the
                # calibrated "camera"; any synthesized exterior re-renders
                # its clean background like the wrist camera does.
                is_primary_exterior = exterior_name == "camera"
                install_nyx_receiver_shadow_compositor(
                    env,
                    camera_name=exterior_name,
                    receiver_names=render_receiver_names,
                    background_path=nyx_shadow_composite_bg_path if is_primary_exterior else None,
                    strength=args.nyx_shadow_composite_strength,
                    segmentation_camera=nyx_shadow_segmentation_cameras.get(exterior_name),
                    clean_rerender=args.nyx_shadow_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"},
                    cache_clean_background=bool(args.nyx_shadow_cache_main_background) and is_primary_exterior,
                    geometry_mode=args.nyx_shadow_mode,
                    geometry_renderer=gaussian_shadow_renderer,
                    geometry_camera_name=exterior_name,
                    geometry_subset_name=gaussian_shadow_subset_name,
                    lighting_footprint=lighting_footprint,
                    light_camera=nyx_shadow_light_camera,
                    foreground_names=shadow_foreground_names,
                    foreground_feather_radius=args.nyx_composite_foreground_feather,
                    foreground_matte_mode=args.nyx_foreground_matte,
                    matte_scale=args.nyx_matte_scale,
                    temporal_history_weight=effective_shadow_temporal_history_main,
                    temporal_mode=args.nyx_shadow_temporal_mode,
                    pcf_radius=args.nyx_shadow_pcf_radius,
                    **gbuffer_compositor_kwargs,
                )
            wrist_composite_status = "wrist camera unavailable"
            if "wrist_camera" in env.cameras:
                install_nyx_receiver_shadow_compositor(
                    env,
                    camera_name="wrist_camera",
                    receiver_names=render_receiver_names,
                    background_path=None,
                    strength=args.nyx_shadow_composite_strength,
                    segmentation_camera=nyx_shadow_segmentation_cameras.get("wrist_camera"),
                    clean_rerender=args.nyx_shadow_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"},
                    cache_clean_background=False,
                    geometry_mode=args.nyx_shadow_mode,
                    geometry_renderer=gaussian_shadow_renderer,
                    geometry_camera_name="wrist_camera",
                    geometry_subset_name=gaussian_shadow_subset_name,
                    lighting_footprint=lighting_footprint,
                    light_camera=nyx_shadow_light_camera,
                    foreground_names=shadow_foreground_names,
                    foreground_feather_radius=args.nyx_composite_foreground_feather,
                    foreground_matte_mode=args.nyx_foreground_matte,
                    matte_scale=args.nyx_matte_scale,
                    temporal_history_weight=effective_shadow_temporal_history_wrist,
                    temporal_mode=args.nyx_shadow_temporal_mode,
                    pcf_radius=args.nyx_shadow_pcf_radius,
                    **gbuffer_compositor_kwargs,
                )
                wrist_composite_status = (
                    "live-pose Gaussian-only"
                    if args.nyx_shadow_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"}
                    else "wrist live-frame inpaint"
                )
            main_composite_status = (
                "cached Gaussian-only"
                if args.nyx_shadow_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"}
                and args.nyx_shadow_cache_main_background
                else (
                    "live-pose Gaussian-only"
                    if args.nyx_shadow_mode in {"native-catcher", "plane-catcher", "gaussian-depth", "gaussian-gbuffer"}
                    else (nyx_shadow_composite_bg_path or "live-frame inpaint")
                )
            )
            print(
                "[render] Nyx receiver shadow composite enabled "
                f"(mode={args.nyx_shadow_mode}, strength={args.nyx_shadow_composite_strength:.2f}, "
                f"temporal_history=main:{effective_shadow_temporal_history_main:.3f}/"
                f"wrist:{effective_shadow_temporal_history_wrist:.3f}, "
                f"temporal_mode={args.nyx_shadow_temporal_mode}, "
                f"foreground_matte={args.nyx_foreground_matte}@{args.nyx_matte_scale}x, "
                f"main_bg={main_composite_status}, "
                f"wrist_bg={wrist_composite_status}, "
                f"receivers={', '.join(render_receiver_names)})."
            )

    env.reset_state = env.scene.get_state()
    env.reset()
    refit_shadow_light_frustum("initial reset")

    if nyx_visual_calibration_enabled(args):
        calibration_metrics = capture_nyx_visual_calibration_pose(
            env=env,
            args=args,
            gaussian_renderer=gaussian_shadow_renderer,
            segmentation_camera=nyx_shadow_segmentation_cameras.get("camera"),
            foreground_names=shadow_foreground_names,
            receiver_names=render_receiver_names,
        )
        print(
            "[visual calibration] saved fixed-pose capture "
            f"to {args.nyx_visual_calibration_output} "
            f"score={calibration_metrics['ranking_score']:.6f}"
        )
        if args.nyx_visual_calibration_exit:
            env.destroy()
            return

    # -------- Optional: ViserViewer for alignment debugging --------
    if args.viser:
        from eden.extensions.visualization.viser import ViserViewer
        vis = ViserViewer(env, port=args.viser_port)
        vis.build()
        env.step(None)
        vis.update()
        print(f"[viser] open  http://localhost:{args.viser_port}  "
              f"(scene={args.scene_name}, robot={args.robot})")
        print("[viser] debug viewer running — Ctrl-C to exit (rollout will not run)")
        try:
            while True:
                pass
        except KeyboardInterrupt:
            return

    # -------- Set physics properties after build --------
    for safe_key in scene_objects:
        count = int(safe_key.split("_")[2])
        phys = object_metadata_by_count.get(count, {})
        mass, _raw_mass = resolve_object_mass(phys, mass_floor=args.object_mass_floor)
        friction = float(phys.get("friction", 0.5))
        entity = env.entities.get(safe_key)
        if entity is None:
            continue
        try:
            entity.set_mass(mass)
            entity.set_friction(friction)
        except AttributeError:
            pass

    # -------- Asset initialization randomization (per-episode re-posing) --------
    asset_init_state: dict[str, object] | None = None
    if args.asset_init_randomization:
        asset_init_background_query = init_collision_query
        if crop_enabled and crop_result.baked_world_space:
            # The reachable crop is exported by trimesh in world (z-up) coordinates, so
            # the trimesh-based support query must load it with an identity root pose.
            # (``load_quat_wxyz`` is the Genesis import correction and is left untouched
            # for the load-time guard to keep existing runs byte-identical.)
            try:
                asset_init_background_query = BackgroundSupportQuery(
                    resolve_eden_asset_path(crop_result.mesh_path),
                    scene_scale=1.0,
                    root_pos=(0.0, 0.0, 0.0),
                    root_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                    footprint_margin=args.init_collision_footprint_margin,
                    surface_normal_z=args.init_collision_surface_normal_z,
                    mesh_up=(0.0, 0.0, 1.0),
                    mesh_front=(1.0, 0.0, 0.0),
                )
                print(
                    "[asset-init-random] background support query built in the baked world "
                    f"frame from {crop_result.mesh_path}"
                )
            except Exception as exc:
                print(
                    "[asset-init-random] WARNING: could not build a world-frame support "
                    f"query ({exc}); falling back to the load-time query"
                )
        asset_init_state = prepare_asset_init_randomization(
            args,
            parser=parser,
            placement_specs=placement_specs or {},
            receiver_descriptor_path=operation_surface_render_receiver_path,
            plane_fit_descriptor_path=operation_surface_path,
            # Same start height as the load-time placement (objects settle onto the
            # physics surface during warmup exactly as in stock runs).
            table_top_z=z_plane,
            support_max_z=z_plane + args.init_collision_clearance,
            robot_name=args.robot,
            reach_cap=args.collision_crop_radius if crop_enabled else None,
            background_query=asset_init_background_query,
            scene_name=args.scene_name,
            scene_meta_dir=scene_meta_dir,
            rec_dir=rec_dir,
        )

    if args.physics_diagnostic_steps > 0:
        print(
            "[physics diagnostic] starting policy-free passive run "
            f"steps={args.physics_diagnostic_steps} sim_dt={sim_dt:.6f}s "
            f"surface_profile={args.operation_surface_contact_profile} "
            f"surface_mode={args.operation_surface_physics_mode} "
            f"object_profile={args.object_collision_profile} "
            f"object_decimate_override={args.object_collision_decimate}"
        )
        diagnostic = PhysicsStabilityRecorder(
            env=env,
            object_names=list(scene_objects.keys()),
            background_name="background",
            surface_names=operation_surface_names,
            sim_dt=sim_dt,
            control_decimation=decimation,
            contact_threshold=args.physics_diagnostic_contact_threshold,
        )
        diagnostic.record(0)
        for diagnostic_step in range(1, args.physics_diagnostic_steps + 1):
            env.scene.step()
            diagnostic.record(diagnostic_step)
        npz_path, json_path = diagnostic.save(args.physics_diagnostic_out)
        summary = diagnostic.summary()
        print(f"[physics diagnostic] saved {npz_path} and {json_path}")
        for object_summary in summary["objects"]:
            print(
                "[physics diagnostic] "
                f"{object_summary['name']} "
                f"p95_translation_control={object_summary['translation_control_p95_mm']:.4f}mm "
                f"p95_rotation_control={object_summary['rotation_control_p95_deg']:.4f}deg "
                f"dual_support={100.0 * object_summary['dual_support_fraction']:.2f}%"
            )
        if summary["background_mask_recommended"]:
            print(
                "[physics diagnostic] WARNING: simultaneous fitted-surface/background support "
                "exceeded the configured threshold; mask the background table region before promotion."
            )
        env.destroy()
        return

    # -------- Build policy --------
    print(f"[policy] {args.model}  →  {args.host}:{args.port}  (timeout={args.timeout}s)")
    if args.preview_views_out is not None:
        # Runs before the policy client is constructed so no policy server is
        # needed to eyeball camera placements.
        write_camera_previews(
            env,
            out_dir=os.path.join(args.preview_views_out, args.scene_name or "scene"),
            camera_names=[*exterior_camera_names, "wrist_camera"],
            cosmos3_concat=args.model == "cosmos3",
            cosmos3_secondary_camera=cosmos3_secondary_camera,
        )
        print(f"[preview] wrote camera previews to {args.preview_views_out}; exiting before rollout.")
        return

    policy = build_policy(
        model=args.model,
        env=env,
        host=args.host,
        port=args.port,
        task_description=task_description,
        use_wrist=args.wrist,
        timeout=args.timeout,
        robot_cfg=robot_cfg,
        pi_debug=args.pi_debug,
        pi_droid_profile=pi_droid_profile,
        pi_droid_temporal_ensemble_steps=args.pi_droid_temporal_ensemble_steps,
        policy_clock_period_s=(
            policy_action_period_s if separate_policy_clock_enabled else None
        ),
        molmoact2_continuous_gripper=args.molmoact2_continuous_gripper,
        galaxea_gripper_mode=args.galaxea_gripper_mode,
        galaxea_gripper_snap_threshold=args.galaxea_gripper_snap_threshold,
        gr00t_debug=args.gr00t_debug,
        galaxea_debug=args.galaxea_debug,
        rldx_gripper_open_threshold=args.rldx_gripper_open_threshold,
        rldx_gripper_close_threshold=args.rldx_gripper_close_threshold,
        rldx_gripper_hold_steps=args.rldx_gripper_hold_steps,
        rldx_setup=args.rldx_setup,
        rldx_arm_route=args.rldx_arm_route,
        rldx_action_scale=args.rldx_action_scale,
        rldx_rot_scale=args.rldx_rot_scale,
        rldx_video_horizon=args.rldx_video_horizon,
        rldx_video_stride=args.rldx_video_stride,
        rldx_exec_horizon=args.rldx_exec_horizon,
        rldx_debug=args.rldx_debug,
        cosmos3_secondary_camera=cosmos3_secondary_camera,
    )
    if args.model == "rldx":
        check_rldx_server_schema(policy)
    droid_diag = None
    if args.pi_droid_diagnostics and args.model == "pi" and robot_cfg["name"] == "franka":
        os.makedirs(os.path.dirname(args.pi_droid_diagnostics_out) or ".", exist_ok=True)
        droid_diag = PiDroidDiagnostics(
            env=env,
            policy=policy,
            profile=pi_droid_profile,
            output_path=args.pi_droid_diagnostics_out,
            policy_action_period_s=policy_action_period_s,
        )
        print(f"[policy] Pi DROID diagnostics -> {args.pi_droid_diagnostics_out}")

    sim_stats_recorder = None
    if args.sim_stats:
        os.makedirs(args.sim_stats_out, exist_ok=True)
        sim_stats_recorder = SimulationStatsRecorder(
            env=env,
            robot_cfg=robot_cfg,
            object_names=list(scene_objects.keys()),
            controller_mode=resolve_arm_controller_kind(
                args,
                robot_cfg,
                pi_droid_profile,
            ),
            collision_metadata={
                "requested_profile": args.object_collision_profile,
                "gripper_collision_profile": args.gripper_collision_profile,
                "gripper_collision_decimate": robot_cfg.get("gripper_collision_decimate"),
                "gripper_continuous_pad_boxes": robot_cfg.get("gripper_continuous_pad_boxes"),
                "arm_gain_profile": robot_cfg.get("arm_profile"),
                "arm_gain_profile_source": robot_cfg.get("arm_profile_source"),
                "arm_action_delay_steps": robot_cfg.get("arm_action_delay_steps", 0),
                "arm_action_delay_s": robot_cfg.get("arm_action_delay_s", 0.0),
                "arm_action_delay_source": robot_cfg.get("arm_action_delay_source"),
                "arm_kp_scale": robot_cfg.get("arm_kp_scale"),
                "pi_chunk_temporal_ensemble_steps": (
                    args.pi_droid_temporal_ensemble_steps if args.model == "pi" else 0
                ),
                "arm_kd_scale": robot_cfg.get("arm_kd_scale"),
                "wrist_camera_profile": args.wrist_camera_profile,
                "wrist_camera_mount": wrist_camera_mount,
                "droid_reset_profile": args.droid_reset_profile,
                "droid_reset_source": droid_reset_path,
                "initial_arm_q": robot_cfg.get("initial_arm_q"),
                "rldx_exec_horizon": (
                    getattr(policy, "exec_horizon", None)
                    if args.model == "rldx"
                    else None
                ),
                "rldx_workspace_min": (
                    list(getattr(policy, "arm_workspace_min", ()))
                    if args.model == "rldx"
                    else None
                ),
                "rldx_workspace_max": (
                    list(getattr(policy, "arm_workspace_max", ()))
                    if args.model == "rldx"
                    else None
                ),
                "rldx_max_joint_delta_rad": 0.2 if args.model == "rldx" else None,
                "rldx_joint_limit_margin_rad": 0.3 if args.model == "rldx" else None,
                "rldx_missing_physics_modalities": (
                    getattr(policy, "_missing_physics_modalities", None)
                    if args.model == "rldx"
                    else None
                ),
                "gripper_collision_link_patterns": robot_cfg.get(
                    "collision_link_patterns", []
                ),
                "contact_profile": args.object_contact_profile,
                "contact_sol_params": (
                    list(resolve_object_contact_sol_params(args.object_contact_profile))
                    if resolve_object_contact_sol_params(args.object_contact_profile)
                    is not None
                    else None
                ),
                "sim_dt": sim_dt,
                "sim_substeps": sim_substeps,
                "control_decimation": decimation,
                "control_dt": control_dt,
                "control_hz": 1.0 / control_dt,
                "policy_action_period_s": (
                    policy_action_period_s
                    if separate_policy_clock_enabled
                    else control_dt
                ),
                "policy_action_hz": (
                    1.0 / policy_action_period_s
                    if separate_policy_clock_enabled
                    else 1.0 / control_dt
                ),
                "effective_rigid_dt": sim_dt / sim_substeps,
                "noslip_iterations": args.noslip_iterations,
                "dynamics_profile": "all-dynamic",
                "decimate_override": args.object_collision_decimate,
                "support_clearance_m": args.object_support_clearance,
                "penetration_clearance_m": args.init_collision_clearance,
                "object_mass_floor_kg": args.object_mass_floor,
                "object_material_mode": args.object_material_mode,
                "object_materials": object_material_resolutions,
                "asset_init_randomization": (
                    asset_init_state["config"].to_json_dict()
                    if asset_init_state is not None
                    else None
                ),
                "objects": {
                    key: selection.to_json_dict()
                    for key, selection in object_collision_selections.items()
                },
            },
        )
        print(f"[sim stats] recording per-step simulator state -> {args.sim_stats_out}")

    # -------- Rollout --------
    camera = env.cameras["camera"]
    wrist_camera = env.cameras["wrist_camera"]
    # Extra exterior cameras (cosmos3 mirror mode) are rendered by the
    # observation manager for the policy; only the calibrated view is recorded.
    extra_exterior_cameras = {
        name: env.cameras[name] for name in exterior_camera_names if name != "camera"
    }
    # Only the calibrated (extrinsics.npy) exterior view is recorded as
    # *_main.mp4; mirrored exterior cameras are still rendered for the policy
    # but are not saved.
    recording_camera = env.cameras[calib_exterior_camera_name]
    if calib_exterior_camera_name != "camera":
        print(f"[recording] *_main.mp4 will come from '{calib_exterior_camera_name}' (calibrated view)")
    action_render_gates: dict[str, ActionDeadlineRenderGate] = {}
    if args.render_cadence == "action":
        for camera_name, rollout_camera in (
            ("camera", camera),
            *extra_exterior_cameras.items(),
            ("wrist_camera", wrist_camera),
        ):
            gate = ActionDeadlineRenderGate(rollout_camera)
            gate.install()
            action_render_gates[camera_name] = gate
        print(
            "[render] action-deadline cadence enabled: physics/controls remain "
            f"{1.0 / control_dt:.2f}Hz; {'+'.join(action_render_gates)} RGB refresh at "
            f"{1.0 / policy_action_period_s:.3f}Hz."
        )

    if args.rec:
        os.makedirs(rec_dir, exist_ok=True)

    # The weld follows the env gripper term's own open/close decision (built here so an
    # unsupported gripper term fails before the rollout, not on its first step).
    weld_follower = (
        WeldFromGripperDecision(
            env.action_manager.terms.get("gripper_controller"), threshold=args.weld_gripper_threshold
        )
        if args.use_weld
        else None
    )
    print("Starting rollout...")
    print(f"Task: {task_description}")
    successes = 0
    for ep in range(args.episodes):
        print(f"\nEpisode {ep + 1}/{args.episodes}")
        episode_wall_started = time.perf_counter()
        episode_env_steps = 0
        if weld_follower is not None:
            weld_follower.reset()
        for gate in action_render_gates.values():
            gate.invalidate()
        obs, _ = env.reset()
        asset_init_placed = None
        asset_init_episode_log: list[str] = []
        if asset_init_state is not None:
            asset_init_placed = sample_episode_poses(
                asset_init_state["specs"],
                asset_init_state["region"],
                asset_init_state["rng"],
                asset_init_state["config"],
                background_query=asset_init_state["background_query"],
                goal_constraints=asset_init_state["goal_constraints"],
                log=asset_init_episode_log,
            )
            missing_entities = apply_poses(env, asset_init_placed)
            if missing_entities:
                asset_init_episode_log.append(
                    f"WARNING: entities not found in the scene: {missing_entities}"
                )
            for line in asset_init_episode_log:
                print(f"  [asset-init-random] {line}")
            for line in format_pose_lines(asset_init_placed):
                print(f"  [asset-init-random] {line}")
            # Observations were computed by reset() before the re-pose; refresh them so the
            # first policy input already shows the randomized layout.
            try:
                obs = env.observation_manager.compute(update_history=True)
            except Exception as exc:  # pragma: no cover - defensive; warmup re-renders anyway
                print(f"  [asset-init-random] WARNING: observation refresh failed: {exc}")
            asset_init_state["records"].append(
                {
                    "episode": ep,
                    "objects": [pose.to_json_dict() for pose in asset_init_placed],
                    "log": list(asset_init_episode_log),
                }
            )
        if args.object_settle_on_reset and scene_objects:
            # Settle the objects at their commanded (refined or randomized) poses before the
            # warmup, as the GPT6 layout was validated; otherwise they fall from their load
            # height during the warmup and can tip over. Cameras sit behind the render gates
            # here, so the settle steps are physics only.
            try:
                settle_report = settle_objects(
                    env,
                    list(scene_objects.keys()),
                    steps=args.object_settle_steps,
                    mode=args.object_settle_mode,
                    hold_steps=args.object_settle_hold_steps,
                    hold_until_rest=args.object_settle_hold_until_rest,
                    object_names={
                        key: str(value.get("object_name", key))
                        for key, value in object_material_resolutions.items()
                    },
                )
                for line in settle_report.log_lines():
                    print(f"  [object settle] {line}")
            except Exception as exc:
                print(f"  [object settle] SIM ERROR: {exc}")
            for gate in action_render_gates.values():
                gate.invalidate()
            try:
                obs = env.observation_manager.compute(update_history=True)
            except Exception as exc:  # pragma: no cover - defensive; warmup re-renders anyway
                print(f"  [object settle] WARNING: observation refresh failed: {exc}")
        refit_shadow_light_frustum(f"episode {ep + 1}")
        if sim_stats_recorder is not None:
            sim_stats_recorder.start_episode()
        if hasattr(policy, "reset_server"):
            # Let a failure stop the run: a server that missed its reset starts this episode from
            # the previous one's state (e.g. GalaxeaVLA's cached chunk). Policies without a server
            # reset API send nothing here, and RldxPolicy already treats its reset as advisory.
            policy.reset_server()

        episode_gripper_values: list[float] = []
        episode_gripper_steps: list[int] = []
        episode_gripper_threshold: float | None = None
        episode_recording_started = False
        success = False
        receiver_action_queue: deque = deque()
        receiver_metadata_queue: deque = deque()
        applied_metadata: dict[str, object] = {}
        held_policy_action: dict[str, torch.Tensor] | None = None
        held_policy_metadata: dict[str, object] = {}
        policy_clock = (
            PolicyActionClock(
                action_period_s=policy_action_period_s,
                control_dt_s=control_dt,
                settle_mode=bool(args.settle_gate),
            )
            if separate_policy_clock_enabled
            else None
        )
        # Settle-gated async execution (off unless --settle-gate). Everything
        # below that touches ``settle_gate`` is skipped when it is None.
        settle_gate = None
        settle_arm_idx = None
        settle_last_applied_target: np.ndarray | None = None
        settle_ticks_since_consume = 0
        settle_log: dict[str, list] = {
            "step": [],
            "action_index": [],
            "gate_active": [],
            "wait_steps": [],
            "tracking_error_rad": [],
            "consumed": [],
            "consumed_wait_steps": [],
        }
        if args.settle_gate and policy_clock is not None:
            from robotarena360.physics.settle_gate import SettleGate

            settle_gate = SettleGate(
                threshold_rad=args.settle_gate_threshold_rad,
                max_wait_steps=args.settle_gate_max_wait_steps,
            )
            _, settle_arm_idx = env.entities["robot"].find_named_dofs_idx_local(
                robot_cfg["arm_dofs"], preserve_order=True
            )
        # Preserve the old five-action (320 ms) settling duration when Pi's
        # environment clock changes from 64 ms to 20 ms.
        warmup_steps = (
            math.ceil(5 * policy_action_period_s / control_dt)
            if policy_clock is not None
            else 5
        )
        from tqdm import trange
        warmup_failed = False
        for warmup_step in range(warmup_steps):
            try:
                obs, _, _, _, _ = env.step(None)
                episode_env_steps += 1
            except Exception as e:
                print(
                    f"  [warmup {warmup_step + 1}/{warmup_steps}] "
                    f"SIM ERROR: {e}"
                )
                warmup_failed = True
                break
        # Begin after warmup so recording frame 0 corresponds to the first
        # policy action, not to an unlabelled settling frame.
        if not warmup_failed and args.rec and not episode_recording_started:
            # Eden streams frames to the encoder as they render, so the output path and
            # framerate are fixed at start_recording(). The final filename embeds the
            # episode outcome, which is unknown until scoring, so record to a provisional
            # per-camera path and rename once the episode is stopped. Distinct paths per
            # camera matter: both cameras falling back to Eden's default
            # ``video_{timestamp}.mp4`` opened the same file and interleaved two streams.
            recording_fps = (
                1.0 / policy_action_period_s
                if action_render_gates
                else 60
            )
            os.makedirs(rec_dir, exist_ok=True)
            prefer_software_video_codec()
            from datetime import datetime as _dt
            provisional_stem = os.path.join(rec_dir, f".recording_ep{ep:02d}_{_dt.now().strftime('%Y%m%d_%H%M%S_%f')}")
            provisional_main_path = f"{provisional_stem}_main.mp4"
            provisional_wrist_path = f"{provisional_stem}_wrist.mp4"
            recording_camera.start_recording(provisional_main_path, fps=recording_fps)
            wrist_camera.start_recording(provisional_wrist_path, fps=recording_fps)
            episode_recording_started = True
        episode_render_start = {
            name: gate.fresh_render_count
            for name, gate in action_render_gates.items()
        }

        rollout_control_steps = (
            math.ceil(
                (
                    args.max_steps * policy_action_period_s
                    + float(robot_cfg.get("arm_action_delay_s", 0.0))
                )
                / control_dt
            )
            if policy_clock is not None
            else args.max_steps
        )
        if settle_gate is not None:
            # Budget for every action waiting its full cap; the settle-mode
            # early exit below stops the loop once all actions are drained.
            rollout_control_steps += args.max_steps * args.settle_gate_max_wait_steps
        if warmup_failed:
            rollout_control_steps = 0
        for control_step in trange(rollout_control_steps):
            is_new_policy_action = False
            policy_action_due = (
                policy_clock is None
                or (
                    policy_clock.action_due
                    and policy_clock.action_index < args.max_steps
                )
            )
            settle_error_rad = float("nan")
            settle_waited_now = False
            if settle_gate is not None and policy_action_due:
                settle_qpos = _first_env_array(
                    env.entities["robot"].get_dofs_pos(dofs_idx_local=settle_arm_idx),
                    dtype=np.float64,
                )
                if not settle_gate.ready(settle_qpos, settle_last_applied_target):
                    settle_gate.note_wait()
                    settle_waited_now = True
                    policy_action_due = False
                settle_error_rad = settle_gate.last_error_rad
            if policy_action_due:
                if action_render_gates:
                    obs = refresh_action_deadline_observation(env, action_render_gates)
                held_policy_action = clone_action_dict(policy.step(obs))
                is_new_policy_action = True
                if policy_clock is not None:
                    held_policy_metadata = policy_clock.consume_action()
                    if settle_gate is not None:
                        held_policy_metadata["settle_wait_steps"] = settle_gate.note_consume()
                        settle_ticks_since_consume = 0
                    if args.model == "pi":
                        held_policy_metadata.update(
                            {
                                "chunk_index": (
                                    int(held_policy_metadata["action_index"])
                                    // pi_droid_profile.exec_horizon
                                ),
                                "chunk_action_index": (
                                    int(held_policy_metadata["action_index"])
                                    % pi_droid_profile.exec_horizon
                                ),
                                "predicted_chunk_length": (
                                    getattr(
                                        policy,
                                        "last_prediction_chunk_length",
                                        pi_droid_profile.pred_action_horizon,
                                    )
                                ),
                                "executed_chunk_length": (
                                    pi_droid_profile.exec_horizon
                                ),
                            }
                        )
                        adapter_snapshot = read_pi_droid_action_snapshot(policy)
                        if adapter_snapshot is not None:
                            held_policy_metadata["adapter_diagnostics"] = adapter_snapshot
                    elif args.model == "rldx":
                        held_policy_metadata.update(
                            dict(getattr(policy, "last_action_metadata", {}))
                        )
                        adapter_snapshot = read_policy_action_snapshot(policy)
                        if adapter_snapshot is not None:
                            held_policy_metadata["adapter_diagnostics"] = adapter_snapshot
                else:
                    held_policy_metadata = {
                        "action_index": control_step,
                        "scheduled_time_s": control_step * control_dt,
                        "actual_time_s": control_step * control_dt,
                    }
                    if args.model == "pi":
                        adapter_snapshot = read_pi_droid_action_snapshot(policy)
                        if adapter_snapshot is not None:
                            held_policy_metadata["adapter_diagnostics"] = adapter_snapshot
                    elif args.model == "rldx":
                        held_policy_metadata.update(
                            dict(getattr(policy, "last_action_metadata", {}))
                        )
                        adapter_snapshot = read_policy_action_snapshot(policy)
                        if adapter_snapshot is not None:
                            held_policy_metadata["adapter_diagnostics"] = adapter_snapshot

            if held_policy_action is None:
                raise RuntimeError("policy clock did not produce its initial action")

            policy_metadata = dict(held_policy_metadata)
            policy_metadata["is_new"] = is_new_policy_action
            action = clone_action_dict(held_policy_action)
            policy_action = clone_action_dict(action)
            if args.rec_gripper_plot and is_new_policy_action:
                snapshot = read_gripper_snapshot(policy)
                if snapshot is not None:
                    episode_gripper_values.append(float(snapshot["raw_gripper_action"]))
                    episode_gripper_steps.append(
                        int(held_policy_metadata["action_index"])
                        if action_render_gates and "action_index" in held_policy_metadata
                        else int(control_step)
                    )
                    episode_gripper_threshold = float(snapshot["gripper_threshold"])
            action = delayed_droid_action(
                action,
                queue=receiver_action_queue,
                delay_steps=int(robot_cfg.get("arm_action_delay_steps", 0)),
                env=env,
                robot_cfg=robot_cfg,
                arm_controller_kind=resolve_arm_controller_kind(args, robot_cfg, pi_droid_profile),
                metadata=policy_metadata,
                metadata_queue=receiver_metadata_queue,
                applied_metadata_out=applied_metadata,
            )
            if applied_metadata:
                applied_metadata["actual_time_s"] = control_step * control_dt
            if settle_gate is not None:
                for settle_key in ("ee_controller", "arm_controller"):
                    if settle_key in action:
                        settle_last_applied_target = _first_env_array(
                            action[settle_key], dtype=np.float64
                        ).reshape(-1)
                        break
            if weld_follower is not None:
                action["welding_controller"] = weld_follower(action["gripper_controller"])
            try:
                obs, _, _, _, _ = env.step(action)
                episode_env_steps += 1
            except Exception as e:
                print(f"  [control step {control_step + 1}] SIM ERROR: {e}")
                break
            if droid_diag is not None:
                droid_diag.record(control_step)
            if sim_stats_recorder is not None:
                sim_stats_recorder.record(
                    control_step,
                    policy_action=policy_action,
                    applied_action=action,
                    policy_metadata=policy_metadata,
                    applied_metadata=applied_metadata,
                    control_time_s=control_step * control_dt,
                )
            if policy_clock is not None:
                policy_clock.advance()
            if settle_gate is not None:
                settle_log["step"].append(int(control_step))
                settle_log["action_index"].append(int(policy_clock.action_index))
                settle_log["gate_active"].append(bool(settle_waited_now))
                settle_log["wait_steps"].append(int(settle_gate.wait_steps))
                settle_log["tracking_error_rad"].append(float(settle_error_rad))
                settle_log["consumed"].append(bool(is_new_policy_action))
                settle_log["consumed_wait_steps"].append(
                    int(held_policy_metadata.get("settle_wait_steps", 0))
                    if is_new_policy_action
                    else -1
                )
                settle_ticks_since_consume += 1
                if (
                    policy_clock.action_index >= args.max_steps
                    and settle_ticks_since_consume
                    >= math.ceil(
                        (
                            policy_action_period_s
                            + float(robot_cfg.get("arm_action_delay_s", 0.0))
                        )
                        / control_dt
                    )
                ):
                    # All policy actions consumed and drained through the
                    # receiver FIFO; do not burn the unused settle budget.
                    break

            if args.vis and env.scene._visualizer.has_display:
                import cv2
                # Prefer the image observation that was already rendered by
                # ``env.step(action)``.  Rendering the camera again while
                # recording would add an extra MP4 frame with no matching
                # policy action.
                rgb = obs.get("image")
                if rgb is None:
                    rgb = camera.render_rgb()
                if not isinstance(rgb, np.ndarray):
                    rgb = rgb.cpu().numpy() if hasattr(rgb, "cpu") else np.asarray(rgb)
                if rgb.ndim == 4:
                    rgb = rgb[0]
                cv2.imshow("Eden VLA - Main Camera", rgb[..., ::-1])
                cv2.waitKey(1)

            # The main camera and, when enabled, the wrist camera are already
            # rendered by the observation manager.  Only render the wrist
            # camera manually when it is absent from observations, so the
            # standalone wrist recording still has one frame per action.
            if args.rec and not args.wrist and not action_render_gates:
                wrist_camera.render_rgb()

            if env.metric_manager is not None and env.metric_manager.success_buf.any():
                print(f"  [control step {control_step + 1}] SUCCESS")
                success = True
                break

        # Task scoring on the recorded arrays: the success verdict names the episode
        # files; the same npz can be re-scored offline with `ra360 score --rescore`.
        from datetime import datetime
        episode_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        policy_tag = args.model
        if args.model == "pi":
            policy_tag = f"{args.model}_{args.pi_droid_profile}"
        score_record = None
        scored = False
        if args.score_task and sim_stats_recorder is not None:
            score_record, score_error = score_recorded_episode(
                sim_stats_recorder,
                scene_name=args.scene_name or "scene",
                policy_tag=policy_tag,
                run_stamp=episode_stamp,
                episode_index=ep,
                assets_root=os.path.dirname(args.scene_root) if args.scene_root else None,
                rubric_tag=args.score_rubric_tag,
            )
            if score_record is None:
                print(f"  [score] unscored ({score_error})")
            else:
                scored = True
                success = bool(score_record["success"])
                reached = score_record.get("success_step")
                print(
                    f"  [score] {'SUCCESS' if success else 'FAIL'} "
                    f"score={score_record['score']:.3f} peak={score_record['peak_score']:.3f} "
                    f"final={score_record['final_score']:.3f} clean={score_record['cleanliness']:.2f}"
                    + (f" success_step={reached}" if reached is not None else "")
                    + (f" variant={score_record['variant']}" if score_record.get("variant") else "")
                )
        elif args.score_task and sim_stats_recorder is None:
            print("  [score] unscored (--score-task needs --sim-stats)")

        if not success:
            print(f"  [step {args.max_steps}] TIMEOUT" if not scored else "  [episode] FAIL")
        else:
            successes += 1
        episode_wall_seconds = time.perf_counter() - episode_wall_started
        print(
            f"  [performance] episode_wall={episode_wall_seconds:.3f}s "
            f"env_steps={episode_env_steps} "
            f"wall_per_env_step={episode_wall_seconds / max(episode_env_steps, 1):.4f}s"
        )
        if action_render_gates:
            render_counts = {
                name: gate.fresh_render_count - episode_render_start[name]
                for name, gate in action_render_gates.items()
            }
            print(
                "  [performance] action-deadline RGB renders "
                + " ".join(f"{name}={count}" for name, count in render_counts.items())
                + f" controller_steps={max(episode_env_steps - warmup_steps, 0)}"
            )

        if args.rec and episode_recording_started:
            if args.score_task and sim_stats_recorder is not None and not scored:
                outcome = "unscored"
            else:
                outcome = "success" if success else "fail"
            tag = args.scene_name or "scene"
            timestamp = episode_stamp
            # Episode folder: <scene>_<timestamp>_<model>[_<pi profile>]. The pi adapter
            # serves several checkpoints, so its profile disambiguates; other models
            # carry no suffix (the old "_default" tag named nothing and was confused
            # with the "default" gain variant).
            episode_tag = f"{tag}_{timestamp}_{args.model}"
            if args.model == "pi":
                episode_tag = f"{episode_tag}_{args.pi_droid_profile}"
            rec_dir_timestamped = os.path.join(rec_dir, episode_tag)
            os.makedirs(rec_dir_timestamped, exist_ok=True)
            stem = os.path.join(rec_dir_timestamped, f"{tag}_{timestamp}_{args.robot}_ep{ep:02d}_{args.model}_{outcome}")
            main_recording_path = f"{stem}_main.mp4"
            wrist_recording_path = f"{stem}_wrist.mp4"
            # Flush both encoders before renaming either, so one camera failing to
            # finalize does not leave the other file open.
            recording_camera.stop_recording()
            wrist_camera.stop_recording()
            saved_recordings = []
            for provisional_path, final_path in (
                (provisional_main_path, main_recording_path),
                (provisional_wrist_path, wrist_recording_path),
            ):
                if os.path.exists(provisional_path):
                    os.replace(provisional_path, final_path)
                    saved_recordings.append(final_path)
                else:
                    print(f"  WARNING: no frames were recorded for {os.path.basename(final_path)}")
            print("  Recordings saved: " + " + ".join(saved_recordings))
            if asset_init_state is not None and asset_init_placed is not None:
                asset_init_path = f"{stem}_asset_init.json"
                write_episode_record(
                    asset_init_path,
                    episode=ep,
                    scene_name=args.scene_name,
                    config=asset_init_state["config"],
                    region=asset_init_state["region"],
                    placed=asset_init_placed,
                    log_lines=asset_init_episode_log,
                )
                print(f"  Asset-init record saved: {asset_init_path}")
            if args.rec_gripper_plot:
                if episode_gripper_threshold is None:
                    print("  [recording] Skipping gripper composite: raw policy gripper actions were unavailable.")
                else:
                    composite_path = f"{stem}_gripper_composite.mp4"
                    wrote_composite = write_gripper_composite_video(
                        main_video_path=main_recording_path,
                        wrist_video_path=wrist_recording_path,
                        output_path=composite_path,
                        raw_gripper_values=episode_gripper_values,
                        raw_gripper_steps=episode_gripper_steps,
                        threshold=episode_gripper_threshold,
                    )
                    if wrote_composite:
                        print(f"  Composite recording saved: {composite_path}")
            if sim_stats_recorder is not None:
                sim_stats_path = f"{stem}_sim_stats.npz"
                sim_stats_recorder.save(sim_stats_path)
                print(f"  Simulation stats saved: {sim_stats_path}")
                if score_record is not None:
                    score_path = f"{stem}_score.json"
                    with open(score_path, "w", encoding="utf-8") as handle:
                        json.dump(score_record, handle, indent=2)
                    print(f"  Task score saved: {score_path}")
            if settle_gate is not None:
                settle_stats_path = f"{stem}_settle_stats.npz"
                save_settle_stats(settle_stats_path, settle_log, settle_gate, args)
                print(f"  Settle-gate stats saved: {settle_stats_path}")
        elif sim_stats_recorder is not None:
            tag = args.scene_name or "scene"
            timestamp = episode_stamp
            stem = os.path.join(
                args.sim_stats_out,
                f"{timestamp}_{tag}_{args.robot}_ep{ep:02d}_{args.model}",
            )
            sim_stats_path = f"{stem}_sim_stats.npz"
            sim_stats_recorder.save(sim_stats_path)
            print(f"  Simulation stats saved: {sim_stats_path}")
            if score_record is not None:
                score_path = f"{stem}_score.json"
                with open(score_path, "w", encoding="utf-8") as handle:
                    json.dump(score_record, handle, indent=2)
                print(f"  Task score saved: {score_path}")
            if settle_gate is not None:
                settle_stats_path = f"{stem}_settle_stats.npz"
                save_settle_stats(settle_stats_path, settle_log, settle_gate, args)
                print(f"  Settle-gate stats saved: {settle_stats_path}")

    if droid_diag is not None:
        droid_diag.close()

    if asset_init_state is not None:
        summary_path = os.path.join(rec_dir, "asset_init_randomization.json")
        os.makedirs(rec_dir, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "scene": args.scene_name,
                    "model": args.model,
                    "robot": args.robot,
                    "config": asset_init_state["config"].to_json_dict(),
                    "region": asset_init_state["region"].describe(),
                    "goal_constraints": [
                        f"{constraint} {roles}"
                        for constraint, roles in asset_init_state["goal_constraints"]
                    ],
                    "episodes": asset_init_state["records"],
                },
                handle,
                indent=2,
            )
        print(f"[asset-init-random] run summary saved: {summary_path}")

    for compositor in getattr(env, "_nyx_shadow_compositors", []):
        average_ms = 1000.0 * compositor.total_render_seconds / max(compositor.render_count, 1)
        if compositor.geometry_mode == "gaussian-depth":
            buffer_source = "gaussian-depth-persistent-subset"
        elif compositor.geometry_mode == "gaussian-gbuffer":
            buffer_source = "gaussian-gbuffer-fullscene"
        elif compositor.geometry_mode == "plane-catcher":
            buffer_source = "stable-plane-shared-light-depth"
        else:
            buffer_source = "legacy-receiver-luminance"
        gbuffer_report = ""
        if compositor.geometry_mode == "gaussian-gbuffer":
            flicker = compositor.flicker_report()
            light_holder = compositor.light_camera or {}
            ratio = flicker.get("nyx_shadow_ratio")
            ratio_text = f"{ratio:.3f}" if ratio is not None else "n/a"
            gbuffer_report = (
                f" flicker_raw={flicker['flicker_raw']:.5f} flicker_post={flicker['flicker_post']:.5f}"
                f" frames_static={flicker['frames_static']}"
                f" nyx_shadow_ratio={ratio_text}"
                f" effective_strength={float(flicker['effective_strength']):.3f}"
                f" light_fov={float(light_holder.get('fov', float('nan'))):.2f}"
                f" refits={int(light_holder.get('_fit_count', 0))}"
            )
        print(
            "[render] shadow runtime "
            f"camera={compositor.camera_name} mode={compositor.geometry_mode} "
            f"frames={compositor.render_count} avg_ms={average_ms:.2f} "
            f"buffer_source={buffer_source}{gbuffer_report}"
        )

    print(f"\nResults: {successes}/{args.episodes} episodes succeeded "
          f"({100 * successes / max(args.episodes, 1):.1f}%)")


if __name__ == "__main__":
    main()
