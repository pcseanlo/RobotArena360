from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from genesis.utils.geom import inv_quat, transform_by_quat

import eden as en
from eden.managers.action_manager import ACTION_TERM_REGISTRY, ActionTerm
from eden.managers.terms.actions.welding_actions import ParallelJawWelding
from eden.utils.geom import combine_frame_transforms

if TYPE_CHECKING:
    from eden.envs.base import EnvBase
    from eden.options.managers.actions import ActionTermOptions


@ACTION_TERM_REGISTRY.register()
class OpenPiZeroIKPoseController(ActionTerm):
    """IK position controller for OpenPiZero accumulated target poses.

    The action is a base-frame target pose ``[x, y, z, qw, qx, qy, qz]``.
    This mirrors RobotArena's execution style after the policy has accumulated
    raw EE deltas into a target pose.
    """

    ee_link_name: str = "gripper_link"
    ee_link_offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ee_link_offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    # Optional safety limits for callers that execute velocity-policy targets.
    # They default to disabled so existing OpenPiZero behavior is unchanged.
    max_joint_delta: float | None = None
    joint_limit_margin: float = 0.0
    max_ik_position_error: float | None = None
    max_ik_rotation_error: float | None = None

    def __init__(self, env: EnvBase, options: ActionTermOptions):
        super().__init__(env=env, options=options)
        self._ee_link = None
        self._ee_link_offset_pos_inv = None
        self._ee_link_offset_quat_inv = None

    def build(self) -> None:
        super().build()
        self._ee_link = self.entity.get_link(self.ee_link_name)
        offset_pos = torch.as_tensor(self.ee_link_offset_pos, dtype=torch.float32, device=self.device).unsqueeze(0)
        offset_quat = torch.as_tensor(self.ee_link_offset_quat, dtype=torch.float32, device=self.device).unsqueeze(0)
        offset_quat = offset_quat / offset_quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self._ee_link_offset_quat_inv = inv_quat(offset_quat)
        self._ee_link_offset_pos_inv = transform_by_quat(-offset_pos, self._ee_link_offset_quat_inv)

    @property
    def action_dim(self) -> int:
        return 7

    def compute(self, actions: torch.Tensor) -> None:
        assert actions.shape == (
            self.num_envs,
            self.action_dim,
        ), f"Expected actions shape: (num_envs, {self.action_dim}), got {actions.shape=}"
        self._prev_action[:] = self._raw_action
        self._raw_action[:] = actions

        target_pos_b = actions[:, :3]
        target_quat_b = actions[:, 3:7]
        target_quat_b = target_quat_b / target_quat_b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        # Actions target OpenPiZero/RobotArena's ee_gripper_link frame. Eden's
        # MJCF exposes gripper_link instead, so drive gripper_link to the pose
        # that places the virtual EE offset at the requested target.
        target_pos_w, target_quat_w = combine_frame_transforms(
            self.entity.get_pos(),
            self.entity.get_quat(),
            target_pos_b,
            target_quat_b,
        )
        target_pos_w, target_quat_w = combine_frame_transforms(
            target_pos_w,
            target_quat_w,
            self._ee_link_offset_pos_inv,
            self._ee_link_offset_quat_inv,
        )

        current_full = self.entity.get_dofs_pos()
        current_arm = current_full[..., self.dofs_idx_local]
        ik_result = self.entity.inverse_kinematics(
            self.ee_link_name,
            poss=target_pos_w,
            quats=target_quat_w,
            # Explicitly seed from the measured configuration. This prevents
            # random-restart IK from selecting a distant Franka elbow branch.
            init_qpos=current_full,
            dofs_idx_local=self.dofs_idx_local,
            return_error=True,
        )
        target_q, ik_error = ik_result
        if not isinstance(target_q, torch.Tensor):
            target_q = torch.as_tensor(target_q, dtype=torch.float32, device=self.device)
        target_q = target_q.to(device=self.device, dtype=torch.float32)
        if target_q.ndim == 1:
            target_q = target_q.unsqueeze(0)

        processed = target_q if target_q.shape[-1] == self.num_dofs else target_q[:, self.dofs_idx_local]
        if not isinstance(ik_error, torch.Tensor):
            ik_error = torch.as_tensor(ik_error, dtype=torch.float32, device=self.device)
        ik_error = ik_error.to(device=self.device, dtype=torch.float32)
        if ik_error.ndim == 1:
            ik_error = ik_error.unsqueeze(0)

        finite = torch.isfinite(processed).all(dim=-1) & torch.isfinite(ik_error).all(dim=-1)
        acceptable = finite.clone()
        if self.max_ik_position_error is not None:
            acceptable &= ik_error[..., :3].norm(dim=-1) <= float(self.max_ik_position_error)
        if self.max_ik_rotation_error is not None:
            acceptable &= ik_error[..., 3:6].norm(dim=-1) <= float(self.max_ik_rotation_error)
        if not acceptable.all():
            # Never pass a failed IK result into the rigid solver: one NaN
            # position target permanently poisons the simulation state. Hold
            # the affected arm at its measured joints and continue instead.
            processed = torch.where(acceptable.unsqueeze(-1), processed, current_arm)
            rejected = ~acceptable
            position_residual = ik_error[..., :3].norm(dim=-1)
            rotation_residual = ik_error[..., 3:6].norm(dim=-1)
            rejected_position_residual = position_residual[rejected].detach().cpu().tolist()
            rejected_rotation_residual = rotation_residual[rejected].detach().cpu().tolist()
            rejected_target_pos_b = target_pos_b[rejected].detach().cpu().tolist()
            rejected_target_quat_b = target_quat_b[rejected].detach().cpu().tolist()
            en.logger.warning(
                f"{type(self).__name__} rejected an invalid or excessive-residual IK target; "
                f"holding the current arm pose for {int(rejected.sum().item())} environment(s). "
                f"position_residual_m={rejected_position_residual} "
                f"(limit={self.max_ik_position_error}), "
                f"rotation_residual_rad={rejected_rotation_residual} "
                f"(limit={self.max_ik_rotation_error}), "
                f"target_pos_base_m={rejected_target_pos_b}, "
                f"target_quat_base_wxyz={rejected_target_quat_b}."
            )

        # DROID's RobotIKSolver limits every Franka joint to 0.2 rad per
        # Cartesian command. Applying the same bound here also makes an IK
        # branch discontinuity harmless instead of a full-arm jump.
        if self.max_joint_delta is not None:
            max_delta = float(self.max_joint_delta)
            processed = current_arm + torch.clamp(processed - current_arm, -max_delta, max_delta)

        # DROID's dm_robotics Cartesian effector keeps 0.3 rad away from joint
        # limits. Clamp the commanded target to the same interior band. If the
        # measured state is already outside it, max_joint_delta above moves it
        # back gradually rather than teleporting it.
        if self.joint_limit_margin > 0.0:
            lower, upper = self.entity.get_dofs_limit(dofs_idx_local=self.dofs_idx_local)
            lower = torch.as_tensor(lower, dtype=torch.float32, device=self.device)
            upper = torch.as_tensor(upper, dtype=torch.float32, device=self.device)
            safe_lower = lower + float(self.joint_limit_margin)
            safe_upper = upper - float(self.joint_limit_margin)
            processed = torch.maximum(safe_lower, torch.minimum(processed, safe_upper))
            if self.max_joint_delta is not None:
                max_delta = float(self.max_joint_delta)
                processed = current_arm + torch.clamp(processed - current_arm, -max_delta, max_delta)
        self._processed_action = processed

    def reset(self, envs_idx: torch.Tensor | None = None) -> None:
        if envs_idx is None:
            envs_idx = slice(None)
        self._prev_action[envs_idx] = 0.0
        self._raw_action[envs_idx] = 0.0

    def apply_actions(self) -> None:
        self.entity.control_dofs_pos(self._processed_action, dofs_idx_local=self.dofs_idx_local)


@ACTION_TERM_REGISTRY.register()
class RobotArenaGripperController(ActionTerm):
    """RobotArena-compatible, force-controlled WidowX gripper.

    A positive action closes the fingers and a non-positive action opens them.
    Unlike a binary position controller, this controller cannot keep driving a
    finger through a grasped object with a stiff position constraint. Its
    position/velocity-dependent effort bounds mirror RobotArena's
    ``apply_safety_limits`` path and are recomputed before every physics step.
    """

    effort_limit: float = 10.0
    open_effort_limit: float = 10.0
    velocity_limit: float = 0.05
    position_gain: float = 100.0
    velocity_gain: float = 0.5
    lower_limits: tuple[float, float] = (0.01, -0.037)
    upper_limits: tuple[float, float] = (0.037, -0.01)
    close_directions: tuple[float, float] = (-1.0, 1.0)

    def __init__(self, env: EnvBase, options: ActionTermOptions):
        super().__init__(env=env, options=options)
        self._lower_limits: torch.Tensor | None = None
        self._upper_limits: torch.Tensor | None = None
        self._close_directions: torch.Tensor | None = None

    def build(self) -> None:
        super().build()
        if self.num_dofs != 2:
            raise ValueError(f"RobotArenaGripperController requires two finger DOFs; got {self.num_dofs}.")
        self._lower_limits = torch.as_tensor(self.lower_limits, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._upper_limits = torch.as_tensor(self.upper_limits, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._close_directions = torch.as_tensor(
            self.close_directions,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

    @property
    def action_dim(self) -> int:
        return 1

    def compute(self, actions: torch.Tensor) -> None:
        self._prev_action[:] = self._raw_action
        self._raw_action[:] = actions
        self._processed_action = actions.squeeze(-1) > 0

    def reset(self, envs_idx: torch.Tensor | None = None) -> None:
        if envs_idx is None:
            envs_idx = slice(None)
        self._prev_action[envs_idx] = 0.0
        self._raw_action[envs_idx] = 0.0

    def apply_actions(self) -> None:
        q = self.entity.get_dofs_pos(dofs_idx_local=self.dofs_idx_local)
        qd = self.entity.get_dofs_vel(dofs_idx_local=self.dofs_idx_local)

        close = self._processed_action.unsqueeze(-1)
        close_effort = self._close_directions * self.effort_limit
        # RobotArena applies its safety limiter only while closing. Opening is
        # a direct force command.  Preserve that asymmetry while respecting
        # Eden's signed right-finger coordinate.
        open_effort = -self._close_directions * self.open_effort_limit

        safe_velocity_lower = self.velocity_limit * torch.clamp(
            -self.position_gain * (q - self._lower_limits),
            -1.0,
            1.0,
        )
        safe_velocity_upper = self.velocity_limit * torch.clamp(
            -self.position_gain * (q - self._upper_limits),
            -1.0,
            1.0,
        )
        safe_effort_lower = self.effort_limit * torch.clamp(
            -self.velocity_gain * (qd - safe_velocity_lower),
            -1.0,
            1.0,
        )
        safe_effort_upper = self.effort_limit * torch.clamp(
            -self.velocity_gain * (qd - safe_velocity_upper),
            -1.0,
            1.0,
        )
        safe_close_effort = torch.maximum(
            safe_effort_lower,
            torch.minimum(close_effort, safe_effort_upper),
        )
        safe_effort = torch.where(close, safe_close_effort, open_effort)
        self.entity.control_dofs_force(safe_effort, dofs_idx_local=self.dofs_idx_local)


def _quat_forward_z(quat: torch.Tensor) -> torch.Tensor:
    """RobotArena's ``quat_to_unit_vec`` helper, vectorized over environments."""
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = quat.unbind(dim=-1)
    result = torch.stack(
        (
            2 * (x * z + w * y),
            2 * (y * z - w * x),
            1 - 2 * (x.square() + y.square()),
        ),
        dim=-1,
    )
    return result / result.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def robot_arena_is_grasping(
    entity,
    contact_info: dict[str, torch.Tensor],
    *,
    left_link_idx: int,
    right_link_idx: int,
    left_link_idx_local: int,
    right_link_idx_local: int,
    object_link_idx: int | torch.Tensor,
    min_force: float = 0.05,
    max_angle_deg: float = 10.0,
    max_plane_angle_deg: float = 30.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Port RobotArena's two-finger detector to batched Eden contact tensors.

    Returns ``(grasping, left_contact, right_contact)`` per environment.  The
    force-angle tests intentionally match RobotArena's implementation instead
    of Eden's generic parallel-jaw projection.
    """
    link_a = contact_info["link_a"]
    link_b = contact_info["link_b"]
    force_a = contact_info["force_a"]
    force_b = contact_info["force_b"]
    valid = contact_info["valid_mask"]

    left_a = (link_a == left_link_idx) & (link_b == object_link_idx) & valid
    left_b = (link_b == left_link_idx) & (link_a == object_link_idx) & valid
    right_a = (link_a == right_link_idx) & (link_b == object_link_idx) & valid
    right_b = (link_b == right_link_idx) & (link_a == object_link_idx) & valid

    left_forces = torch.sum(force_a * left_a[..., None], dim=1)
    left_forces += torch.sum(force_b * left_b[..., None], dim=1)
    right_forces = torch.sum(force_a * right_a[..., None], dim=1)
    right_forces += torch.sum(force_b * right_b[..., None], dim=1)

    link_quats = entity.get_links_quat(ls_idx_local=[left_link_idx_local])
    gripper_vec = _quat_forward_z(link_quats[:, 0])
    link_pos = entity.get_links_pos(ls_idx_local=[left_link_idx_local, right_link_idx_local])
    plane_normal = torch.cross(gripper_vec, link_pos[:, 0] - link_pos[:, 1], dim=-1)

    left_cos_plane = F.cosine_similarity(plane_normal, left_forces, dim=-1, eps=1e-8)
    right_cos_plane = F.cosine_similarity(plane_normal, right_forces, dim=-1, eps=1e-8)
    plane_cos_limit = torch.cos(
        torch.deg2rad(torch.tensor(90.0 - max_plane_angle_deg, device=left_forces.device))
    )
    forces_in_plane = (
        (left_cos_plane > -plane_cos_limit)
        & (left_cos_plane < plane_cos_limit)
        & (right_cos_plane > -plane_cos_limit)
        & (right_cos_plane < plane_cos_limit)
    )

    left_angle = F.cosine_similarity(gripper_vec, left_forces, dim=-1, eps=1e-8)
    right_angle = F.cosine_similarity(gripper_vec, right_forces, dim=-1, eps=1e-8)
    angle_cos_limit = torch.cos(torch.deg2rad(torch.tensor(max_angle_deg, device=left_forces.device)))
    left_contact = (
        (left_angle > -angle_cos_limit)
        & (left_angle < angle_cos_limit)
        & (left_forces.norm(dim=-1) > min_force)
    )
    right_contact = (
        (right_angle > -angle_cos_limit)
        & (right_angle < angle_cos_limit)
        & (right_forces.norm(dim=-1) > min_force)
    )
    return left_contact & right_contact & forces_in_plane, left_contact, right_contact


@ACTION_TERM_REGISTRY.register()
class RobotArenaWelding(ParallelJawWelding):
    """RobotArena-compatible per-object grasp welding for the WidowX MJCF.

    The generic Eden parallel-jaw term remains unchanged; this compatibility
    term reproduces RobotArena's force/angle detector and scans contacts on
    every physics substep.
    """

    min_force: float = 0.05
    max_angle_deg: float = 10.0
    max_plane_angle_deg: float = 30.0

    def __init__(self, env: EnvBase, options: ActionTermOptions):
        super().__init__(env=env, options=options)
        self.last_left_contact: torch.Tensor | None = None
        self.last_right_contact: torch.Tensor | None = None
        self.last_grasping: torch.Tensor | None = None
        self.last_candidate_link_idx: int | None = None

    def build(self) -> None:
        super().build()
        self.last_left_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.last_right_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.last_grasping = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def compute(self, actions: torch.Tensor) -> None:
        super().compute(actions)
        self.last_left_contact.zero_()
        self.last_right_contact.zero_()
        self.last_grasping.zero_()
        self.last_candidate_link_idx = None

    def apply_actions(self) -> None:
        contact_info = self._entity.get_contacts(exclude_self_contact=True)
        link_a = contact_info["link_a"]
        link_b = contact_info["link_b"]
        valid = contact_info["valid_mask"]
        pad_a = (link_a == self._left_gripper_link_idx) | (link_a == self._right_gripper_link_idx)
        pad_b = (link_b == self._left_gripper_link_idx) | (link_b == self._right_gripper_link_idx)
        candidates = torch.unique(torch.cat((link_a[pad_b & valid], link_b[pad_a & valid])))

        for link_idx in candidates:
            link_idx_int = int(link_idx.item())
            if link_idx_int in self._ignore_links_idx:
                continue
            grasping, left_contact, right_contact = robot_arena_is_grasping(
                self._entity,
                contact_info,
                left_link_idx=self._left_gripper_link_idx,
                right_link_idx=self._right_gripper_link_idx,
                left_link_idx_local=self._gripper_idx_local[0],
                right_link_idx_local=self._gripper_idx_local[1],
                object_link_idx=link_idx,
                min_force=self.min_force,
                max_angle_deg=self.max_angle_deg,
                max_plane_angle_deg=self.max_plane_angle_deg,
            )
            self.last_left_contact |= left_contact
            self.last_right_contact |= right_contact
            self.last_grasping |= grasping
            weld_mask = self._processed_action & ~self._welded & grasping
            if not weld_mask.any():
                continue
            self._env.rigid_solver.add_weld_constraint(link_idx, self._ee_link_idx, envs_idx=weld_mask)
            self._welded[weld_mask] = True
            self.last_candidate_link_idx = link_idx_int
