"""Run a RobotArena Inf bridge scene with Eden's Open-Pi-Zero remote policy client.

---
tier: project
capabilities: [task.manipulation, render.camera, robot.wx250s, scene.robotarena_inf]
hardware: gpu
optional_deps: []
run: .venv/bin/python examples/projects/manipulation/robotarena_inf/inference_policy_client.py --scene scene14
---

The example only composes the RobotArena Inf task and ``OpenPiZeroPolicy``. The
policy extension owns the HTTP protocol, observation serialization, action
chunk queue, proprioception format, and action conversion.

Usage:
    .venv/bin/python examples/projects/manipulation/robotarena_inf/inference_policy_client.py --scene scene14
    .venv/bin/python examples/projects/manipulation/robotarena_inf/inference_policy_client.py --scene scene14 --rec --vis
    .venv/bin/python examples/projects/manipulation/robotarena_inf/inference_policy_client.py --host 127.0.0.1 --port 9040
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

import cv2
import genesis as gs
import torch

import eden as en
from eden.envs.base import RLEnvBase
from eden.extensions.policies.open_pi_zero.policy import OpenPiZeroPolicy
from eden.options.managers.actions import ActionManagerOptions
from eden.options.managers.observations import ObservationManagerOptions
from eden.tasks import TASK_REGISTRY
from eden.utils.configs import EdenRLConfig


POLICY_EE_OFFSET = (0.093575, 0.0, 0.0)
DEFAULT_SERVER_PORT = 9040
DEFAULT_MAX_STEPS = 60
DEFAULT_WARMUP_STEPS = 5
TASK_NAME = "robotarena_inf_bridge"
TIMING_PRESETS = {
    # RobotArena duration/cadence: 60 simulation steps at 5 ms per policy
    # action.  Eden's retained MJCF has a finger equality constraint, so split
    # each 5 ms step in two for its closest stable configuration.
    "robotarena": {"sim_dt": 0.005, "decimation": 60, "sim_substeps": 2, "noslip_iterations": 0},
    # Existing Eden SIMPLER client settings, retained as an A/B comparison.
    "simpler": {"sim_dt": 0.002, "decimation": 60, "sim_substeps": 2, "noslip_iterations": 5},
}


@dataclass(frozen=True)
class EpisodeResult:
    """Machine-readable distinction between execution and task outcome."""

    scene: str
    episode: int
    execution_status: str
    outcome: str
    success: bool | None
    metric_available: bool
    steps: int
    stop_reason: str
    left_finger_contact: bool
    right_finger_contact: bool
    bilateral_finger_contact: bool
    welded_step: int | None
    welded: bool


def configure_open_pi_zero(
    config: EdenRLConfig,
    *,
    timing: str = "robotarena",
    enable_welding: bool = True,
    ee_offset: tuple[float, float, float] = POLICY_EE_OFFSET,
    use_gjk_collision: bool = False,
    compatibility: str = "robotarena",
) -> EdenRLConfig:
    """Install Open-Pi-Zero's observation and action contracts on a RobotArena Inf task."""
    if timing not in TIMING_PRESETS:
        raise ValueError(f"Unknown timing preset {timing!r}; expected one of {sorted(TIMING_PRESETS)}.")
    if compatibility not in ("robotarena", "eden"):
        raise ValueError(
            f"Unknown compatibility preset {compatibility!r}; expected 'robotarena' or 'eden'."
        )
    config.env_options.num_envs = 1
    config.env_options.enable_default_keybinds = False
    config.env_options.max_collision_pairs = 150
    config.env_options.use_gjk_collision = use_gjk_collision
    for name, value in TIMING_PRESETS[timing].items():
        setattr(config.env_options, name, value)
    config.observation_options = ObservationManagerOptions(
        **OpenPiZeroPolicy.observation_options(
            camera_name="camera",
            entity_name="robot",
            ee_link_name="gripper_link",
            gripper_dof_name="left_finger",
            ee_link_offset_pos=ee_offset,
        )
    )
    config.action_options = ActionManagerOptions(
        **OpenPiZeroPolicy.action_options(
            entity_name="robot",
            execution_mode="pose_ik",
            ee_link_name="gripper_link",
            ee_link_offset_pos=ee_offset,
            enable_welding=enable_welding,
            welding_ee_link_name="gripper_link",
            left_gripper_link_name="left_finger_link",
            right_gripper_link_name="right_finger_link",
            welding_ignore_entities_name=["plane", "ground_pad"],
            welding_mode="robotarena" if compatibility == "robotarena" else "generic",
        )
    )
    return config


def build_config(
    scene: str,
    *,
    timing: str = "robotarena",
    enable_welding: bool = True,
    ee_offset: tuple[float, float, float] = POLICY_EE_OFFSET,
    use_gjk_collision: bool = False,
    compatibility: str = "robotarena",
) -> EdenRLConfig:
    """Build one converted RobotArena Inf scene and adapt it for Open-Pi-Zero."""
    config = TASK_REGISTRY.build("robotarena_inf_bridge", scene=scene)
    if not config.language_instructions:
        raise ValueError(f"RobotArena Inf scene {scene!r} has no language instruction.")
    if config.cameras_options is None or "camera" not in config.cameras_options.keys():
        raise ValueError(f"RobotArena Inf scene {scene!r} has no 'camera' policy camera.")
    return configure_open_pi_zero(
        config,
        timing=timing,
        enable_welding=enable_welding,
        ee_offset=ee_offset,
        use_gjk_collision=use_gjk_collision,
        compatibility=compatibility,
    )


def _show_policy_image(obs: dict) -> None:
    image = obs["image"].detach().cpu().numpy()
    if image.ndim == 4:
        image = image[0]
    cv2.imshow("RobotArena Inf Open-Pi-Zero", image[..., ::-1])
    cv2.waitKey(1)


def _filename_slug(value: str) -> str:
    """Return a compact, filesystem-safe identifier for a task instruction."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "task"


def _warmup_environment(env: RLEnvBase, obs: dict, warmup_steps: int) -> dict:
    """Hold the initial virtual-EE pose while closing the gripper before policy inference."""
    if warmup_steps == 0:
        return obs

    hold_pose = obs["proprio"][:, :7].clone()
    close_gripper = torch.ones((env.num_envs, 1), device=env.device)
    action = {
        "ee_controller": hold_pose,
        "gripper_controller": close_gripper,
    }
    if "welding_controller" in env.action_manager.terms:
        action["welding_controller"] = close_gripper

    for _ in range(warmup_steps):
        obs, _, _, _, _ = env.step(action)
    return obs


def _print_policy_diagnostics(
    policy: OpenPiZeroPolicy,
    env: RLEnvBase,
    previous_proprio: torch.Tensor,
    obs: dict,
    action: dict,
    step: int,
) -> None:
    raw = policy.last_diagnostics["raw_action"][0]
    measured_motion = torch.linalg.vector_norm(obs["proprio"][0, :3] - previous_proprio[0, :3]).item()
    target_error = torch.linalg.vector_norm(action["ee_controller"][0, :3] - obs["proprio"][0, :3]).item()
    ee_term = env.action_manager.terms["ee_controller"]
    ik_finite = bool(torch.isfinite(ee_term._processed_action).all().item())
    gripper_term = env.action_manager.terms["gripper_controller"]
    finger_pos = gripper_term.entity.get_dofs_pos(dofs_idx_local=gripper_term.dofs_idx_local)[0].tolist()
    welding_term = env.action_manager.terms.get("welding_controller")
    welded = bool(welding_term._welded.any().item()) if welding_term is not None else False
    queued = len(policy._action_queues[0])
    print(
        f"[policy step {step}] raw={raw.tolist()} gripper={policy.last_diagnostics['gripper_intent']} "
        f"queue={queued} motion={measured_motion:.6f}m target_error={target_error:.6f}m "
        f"ik_finite={ik_finite} fingers={finger_pos} welded={welded}"
    )


def run_episode(
    env: RLEnvBase,
    policy: OpenPiZeroPolicy,
    *,
    episode: int,
    scene: str,
    instruction: str,
    max_steps: int,
    warmup_steps: int,
    show_image: bool,
    record: bool,
    record_dir: Path,
    debug_policy: bool,
) -> EpisodeResult:
    """Run one episode and distinguish scored outcomes from unscored execution."""
    obs, _ = env.reset()
    policy.reset_server()
    obs = _warmup_environment(env, obs, warmup_steps)

    camera = env.cameras["camera"]
    has_success_metric = env.metric_manager is not None
    if record:
        camera.start_recording()
        camera.render_rgb()  # include the initial state

    success = False
    stop_reason = "step limit"
    steps_taken = 0
    left_finger_contact = False
    right_finger_contact = False
    bilateral_finger_contact = False
    welded_step: int | None = None
    for step in range(max_steps):
        if show_image:
            _show_policy_image(obs)

        previous_proprio = obs["proprio"].clone()
        action = policy.step(obs)
        obs, _, terminated, timeouts, _ = env.step(action)
        steps_taken = step + 1
        if debug_policy:
            _print_policy_diagnostics(policy, env, previous_proprio, obs, action, steps_taken)

        welding_term = env.action_manager.terms.get("welding_controller")
        if welding_term is not None:
            left = bool(getattr(welding_term, "last_left_contact", torch.tensor([False]))[0].item())
            right = bool(getattr(welding_term, "last_right_contact", torch.tensor([False]))[0].item())
            left_finger_contact |= left
            right_finger_contact |= right
            bilateral_finger_contact |= left and right
            if welded_step is None and bool(welding_term._welded.any().item()):
                welded_step = step

        if has_success_metric and bool(env.metric_manager.success_buf.any().item()):
            success = True
            stop_reason = "success"
            break
        if terminated is not None and bool(terminated.any().item()):
            stop_reason = "termination"
            break
        if timeouts is not None and bool(timeouts.any().item()):
            stop_reason = "environment timeout"
            break

    if record:
        record_dir.mkdir(parents=True, exist_ok=True)
        outcome = "success" if success else stop_reason.replace(" ", "_")
        task_slug = _filename_slug(instruction)
        path = record_dir / f"{TASK_NAME}_{scene}_{task_slug}_ep{episode:02d}_{outcome}.mp4"
        camera.stop_recording(str(path), fps=round(1.0 / env.dt))
        print(f"Recording: {path}")

    welding_term = env.action_manager.terms.get("welding_controller")
    welded = bool(welding_term._welded.any().item()) if welding_term is not None else False
    if has_success_metric:
        result = "SUCCESS" if success else "FAIL"
        print(f"Episode {episode}: {result} after {steps_taken} steps ({stop_reason})")
        outcome = "success" if success else "failure"
        task_success: bool | None = success
    else:
        print(
            f"Episode {episode}: completed after {steps_taken} steps ({stop_reason}); "
            "this scene has no binary success metric"
        )
        outcome = "unscored"
        task_success = None

    return EpisodeResult(
        scene=scene,
        episode=episode,
        execution_status="completed",
        outcome=outcome,
        success=task_success,
        metric_available=has_success_metric,
        steps=steps_taken,
        stop_reason=stop_reason,
        left_finger_contact=left_finger_contact,
        right_finger_contact=right_finger_contact,
        bilateral_finger_contact=bilateral_finger_contact,
        welded_step=welded_step,
        welded=welded,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Open-Pi-Zero on an Eden RobotArena Inf bridge scene.")
    parser.add_argument("--scene", default="scene14", help="Converted RobotArena Inf bridge scene name.")
    parser.add_argument("--host", default="localhost", help="Open-Pi-Zero server hostname.")
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT, help="Open-Pi-Zero server port.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Maximum policy steps per episode.")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=DEFAULT_WARMUP_STEPS,
        help="Closed-gripper pose-hold cycles before policy inference.",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds.")
    parser.add_argument(
        "--timing",
        choices=sorted(TIMING_PRESETS),
        default="robotarena",
        help="Physics/control timing preset.",
    )
    parser.add_argument(
        "--compatibility",
        choices=["robotarena", "eden"],
        default="robotarena",
        help="Use RobotArena's grasp detector or Eden's generic parallel-jaw detector.",
    )
    parser.add_argument(
        "--no-welding",
        action="store_true",
        help="Disable grasp welding for collision/constraint A-B testing.",
    )
    parser.add_argument(
        "--gjk-collision",
        action="store_true",
        help="Enable Genesis GJK collision detection for comparison (off by default, matching RobotArena).",
    )
    parser.add_argument(
        "--debug-policy",
        action="store_true",
        help="Print raw actions, queue depth, EE motion, IK validity, and weld state.",
    )
    parser.add_argument(
        "--grasp-offset",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="XYZ calibration added to the nominal 9.3575 cm virtual-EE offset.",
    )
    parser.add_argument("--vis", action="store_true", help="Display the policy camera with OpenCV.")
    parser.add_argument("--rec", action="store_true", help="Record each episode from the policy camera.")
    parser.add_argument("--rec-dir", type=Path, default=Path("recordings/robotarena_inf_open_pi_zero"))
    parser.add_argument(
        "--result-json",
        type=Path,
        default=None,
        help="Optional machine-readable episode result output.",
    )
    parser.add_argument("--cpu", action="store_true", help="Use the CPU Genesis backend.")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def main() -> None:
    args = parse_args()
    en.init(backend=gs.cpu if args.cpu else gs.gpu, performance_mode=False)

    ee_offset = tuple(nominal + calibration for nominal, calibration in zip(POLICY_EE_OFFSET, args.grasp_offset))
    config = build_config(
        args.scene,
        timing=args.timing,
        enable_welding=not args.no_welding,
        ee_offset=ee_offset,
        use_gjk_collision=args.gjk_collision,
        compatibility=args.compatibility,
    )
    vis_options = gs.options.VisOptions(
        show_world_frame=False,
        shadow=False,
        ambient_light=(0.4, 0.4, 0.4),
    )
    env = RLEnvBase.from_config(
        config,
        show_viewer=False,
        eval_mode=True,
        vis_options=vis_options,
    )
    env.build()

    instruction = config.language_instructions[0]
    policy = OpenPiZeroPolicy(
        env=env,
        options=OpenPiZeroPolicy.configure(
            host=args.host,
            port=args.port,
            request_timeout=args.timeout,
        ),
    )

    print(f"Scene:       {args.scene}")
    print(f"Instruction: {instruction}")
    print(f"Server:      http://{args.host}:{args.port}")
    print(f"Timing:      {args.timing} ({1.0 / env.dt:.2f} Hz control)")
    print(f"Compatibility: {args.compatibility}")
    print(f"EE offset:   {ee_offset} (nominal + grasp calibration)")
    print(f"Welding:     {'off' if args.no_welding else 'on'}")
    print(f"Collision:   {'GJK' if args.gjk_collision else 'RobotArena default (non-GJK)'}; 150 pairs")
    print(f"Warmup:      {args.warmup_steps} closed-gripper pose-hold cycles")

    results: list[EpisodeResult] = []
    try:
        policy.set_task(instruction)
        for episode in range(1, args.episodes + 1):
            result = run_episode(
                env,
                policy,
                episode=episode,
                scene=args.scene,
                instruction=instruction,
                max_steps=args.max_steps,
                warmup_steps=args.warmup_steps,
                show_image=args.vis,
                record=args.rec,
                record_dir=args.rec_dir,
                debug_policy=args.debug_policy,
            )
            results.append(result)
    finally:
        if args.vis:
            cv2.destroyAllWindows()
        env.destroy()

    scored = [result for result in results if result.success is not None]
    successes = sum(bool(result.success) for result in scored)
    unscored = sum(result.outcome == "unscored" for result in results)
    print(f"Result: {successes}/{len(scored)} scored successes; {unscored} unscored episode(s)")
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(json.dumps([asdict(result) for result in results], indent=2) + "\n")


if __name__ == "__main__":
    main()
