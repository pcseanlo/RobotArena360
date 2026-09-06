"""Sim-twin config for DROID (Franka FR3) arm system identification.

A production-compatible ``EdenRLConfig`` containing the Franka Research 3 and
articulated Robotiq 2F-85, driven by the same implicit position controllers as
policy evaluation. Gravity compensation, four rigid substeps, and the 15.625 Hz
control cadence match the evaluator. The seven arm gains are identified; the
gripper gains remain fixed.
"""

from __future__ import annotations

import argparse

import torch

import eden as en
from eden.constants import ReferenceSource
from eden.managers.terms.recorders.sysid import SysIDRecorder
from eden.options import ObservationGroupOptions
from eden.options.materials import RigidMaterialOptions
from eden.options.managers.recorders import RecorderManagerOptions
from eden.terms import ObsTerm
from eden.utils.configs import (
    ActionManagerOptions,
    EdenRLConfig,
    EnvOptions,
    EventManagerOptions,
    ObservationManagerOptions,
    RewardManagerOptions,
    SceneOptions,
    TerminationManagerOptions,
)

DEFAULT_SIM_DT = 0.004
DEFAULT_DECIMATION = 16
DEFAULT_SIM_SUBSTEPS = 4
# Robotiq 2F-85 ~0.9 kg; FR3 flange frame is the "attachment" link.
DEFAULT_PAYLOAD_MASS = 0.9
PAYLOAD_LINK = "attachment"


def make_droid_sim_config(
    num_envs: int = 1,
    sim_dt: float = DEFAULT_SIM_DT,
    decimation: int = DEFAULT_DECIMATION,
    kp: float | None = None,
    kd: float | None = None,
    controller: str = "implicit",
    articulated_gripper: bool = True,
) -> EdenRLConfig:
    """Build an ``EdenRLConfig`` wrapping a single fixed-base FR3 arm.

    ``kp`` / ``kd`` optionally seed the PD gains (later identified). Leave them
    ``None`` (default) to start from Eden's per-joint ``FrankaResearch3``
    defaults (kp 4500/4500/3500/3500/2000/2000/2000, kd 450/450/350/350/200/200/200);
    pass a float to override every joint with a flat seed instead.

    ``controller`` selects the PD action term:

    - ``"implicit"`` (default): Genesis built-in position control
      (``control_dofs_pos``). It reads the entity's ``dofs_kp`` / ``dofs_kd``
      **live** from the solver, so the sysid modifier's ``set_dofs_kp`` takes
      effect — i.e. **kp/kd are identifiable**. Adds a ``kd * substep_dt`` term
      to the mass matrix (small "phantom inertia"), which slightly biases
      *armature* identification — fine when the goal is the gains.
    - ``"explicit"``: manual-torque PD (``ExplicitPDController``). Caches its
      gains at build, so kp/kd are NOT identifiable through the sysid rollout
      (use this only to fit ``damping``/``armature``/``frictionloss`` with the
      gains fixed at the build-time values).

    ``num_envs`` is exposed so the identification script can use one env for
    serial fits or an env sized to the CMA-ES population / FD batch.
    """
    if controller not in ("implicit", "explicit"):
        raise ValueError(f"controller must be 'implicit' or 'explicit', got {controller!r}.")
    controller_cls = en.actions.ImplicitPDController if controller == "implicit" else en.actions.ExplicitPDController

    # Only override the robot's built-in per-joint gains when a flat seed is
    # given; otherwise the FrankaResearch3 defaults flow through as the nominal.
    gain_overrides: dict = {}
    if kp is not None:
        gain_overrides["default_dofs_kp"] = {"*": kp}
    if kd is not None:
        gain_overrides["default_dofs_kd"] = {"*": kd}

    arm = en.robots.FrankaResearch3(
        is_fixed_base=True,
        default_root_pos=(0.0, 0.0, 0.0),
        material=RigidMaterialOptions(gravity_compensation=1.0),
        **gain_overrides,
    )
    if articulated_gripper:
        gripper = en.robots.Robotiq2f85(
            batch_fixed_verts=True,
            is_fixed_base=False,
            material=RigidMaterialOptions(gravity_compensation=1.0),
            collision_link_patterns=[],
        )
        robot_options = en.robots.Droid(arm=arm, gripper=gripper)
    else:
        robot_options = arm

    action_terms = dict(
        joint_pos_controller=controller_cls.configure(
            entity_name="robot",
            dofs_name="*",
            scale=1.0,
            # ZERO reference => PD target == raw action. The loader stores
            # DROID's absolute commanded joint angles as the action.
            reference_source=ReferenceSource.ZERO,
        )
    )
    if articulated_gripper:
        action_terms["gripper_controller"] = en.actions.ImplicitPDController.configure(
            entity_name="gripper",
            dofs_name=["left_driver_joint", "right_driver_joint"],
            scale=1.0,
            reference_source=ReferenceSource.ZERO,
        )
    configured_actions = ActionManagerOptions(**action_terms)

    class _DroidSysIDConfig(EdenRLConfig):
        env_options: EnvOptions = EnvOptions(
            num_envs=num_envs,
            episode_length_s=120.0,
            sim_dt=sim_dt,
            decimation=decimation,
            sim_substeps=DEFAULT_SIM_SUBSTEPS,
            enable_multi_contact=False,
        )

        scene_options: SceneOptions = en.scenes.Empty(robot=robot_options)

        observation_options: ObservationManagerOptions = ObservationManagerOptions(
            policy=ObservationGroupOptions(
                dofs_pos=ObsTerm.configure(func=en.observations.dofs_pos, params={"entity_name": "robot"}),
                dofs_vel=ObsTerm.configure(func=en.observations.dofs_vel, params={"entity_name": "robot"}),
                enable_corruption=False,
            ),
        )

        action_options: ActionManagerOptions = configured_actions

        reward_options: RewardManagerOptions = RewardManagerOptions()
        termination_options: TerminationManagerOptions = TerminationManagerOptions()
        event_options: EventManagerOptions = EventManagerOptions()
        recorder_options: RecorderManagerOptions = RecorderManagerOptions(
            sysid=SysIDRecorder.configure(
                entity_name="robot",
                include_torque=True,
                include_base=False,  # fixed-base arm — no floating-base signals.
            ),
        )

    return _DroidSysIDConfig()


def apply_payload(
    env,
    mass: float = DEFAULT_PAYLOAD_MASS,
    link: str = PAYLOAD_LINK,
    entity_name: str = "robot",
) -> None:
    """Add the Robotiq gripper mass to the FR3 flange link (post-build).

    Modelled as a rigid wrist payload via ``set_mass_shift`` rather than an
    articulated gripper. No-op (with a warning) when the link can't be resolved
    or ``mass <= 0``.
    """
    if mass <= 0.0:
        return
    entity = env.entities[entity_name]
    names, ls_idx = entity.find_named_links_idx_local(link)
    if not ls_idx:
        en.logger.warning(f"apply_payload: link {link!r} not found on {entity_name}; skipping payload.")
        return
    mass_shift = torch.full((env.num_envs, len(ls_idx)), float(mass), dtype=torch.float32, device=env.device)
    entity.set_mass_shift(mass_shift, ls_idx_local=ls_idx)
    en.logger.info(f"apply_payload: +{mass:.3f} kg on link {names[0]!r} (Robotiq 2F-85 payload).")


def make_argparser(description: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--sim-dt",
        type=float,
        default=DEFAULT_SIM_DT,
        help="Sim physics timestep for the DROID FR3 sysid twin.",
    )
    parser.add_argument(
        "--decimation",
        type=int,
        default=DEFAULT_DECIMATION,
        help="Control decimation. The default replay step is 64 ms = 15.625 Hz.",
    )
    parser.add_argument(
        "--payload-mass",
        type=float,
        default=DEFAULT_PAYLOAD_MASS,
        help="Rigid wrist payload (kg) for the Robotiq 2F-85. 0 disables.",
    )
    parser.add_argument(
        "--controller",
        choices=["implicit", "explicit"],
        default="implicit",
        help="PD action term. 'implicit' (default) reads gains live -> kp/kd "
        "identifiable; 'explicit' caches gains -> only solver fields identifiable.",
    )
    parser.add_argument(
        "--wrist-model",
        choices=["articulated", "payload"],
        default="articulated",
        help="Production-compatible articulated Robotiq wrist, or the legacy rigid payload approximation.",
    )
    return parser
