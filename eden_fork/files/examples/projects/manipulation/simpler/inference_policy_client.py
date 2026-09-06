"""Run a SimplerEnv task using Eden's native remote-policy clients.

---
tier: project
capabilities: [task.manipulation, render.camera]
hardware: gpu
optional_deps: []
run: .venv/bin/python examples/projects/manipulation/simpler/inference_policy_client.py --task put_carrot_on_plate --model open_pi_zero
---

This script delegates observation packing, action unpacking, and server communication to the
policy class itself.  Adding support for a new policy only requires registering it
in POLICY_REGISTRY.

Policy server API (RobotArena):
  POST /set_task  {"task_description": str}
  POST /reset     {"instruction": str}
  POST /act       {"instruction": str, ...}  ->  {"action": list}

Usage:
  .venv/bin/python examples/projects/manipulation/simpler/inference_policy_client.py --task put_carrot_on_plate --model open_pi_zero
  .venv/bin/python examples/projects/manipulation/simpler/inference_policy_client.py --task stack_green_cube_on_yellow_cube --model octo --port 9010 --episodes 10
"""

from __future__ import annotations

import argparse
import os

import cv2
import genesis as gs
import eden as en
from eden.envs.base import RLEnvBase
from eden.extensions.policies.base import ClientMixin, PolicyBase
from eden.extensions.policies.open_pi_zero.policy import OpenPiZeroPolicy
from eden.extensions.policies.octo.policy import OctoPolicy
from eden.options.managers.actions import ActionManagerOptions
from eden.options.managers.observations import ObservationManagerOptions


# ---------------------------------------------------------------------------
# Policy registry — add new policy classes here
# ---------------------------------------------------------------------------

POLICY_REGISTRY: dict[str, type[PolicyBase]] = {
    "open_pi_zero": OpenPiZeroPolicy,
    "octo": OctoPolicy
}

# RobotArena/SIMPLER's WidowX Bridge evaluation runs the physics simulation at
# 500 Hz and applies policy actions at 5 Hz.
ROBOTARENA_SIM_DT = 0.002
ROBOTARENA_DECIMATION = 100


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

def _build_cfg(task: str):
    match task:
        case "put_carrot_on_plate":
            from eden.tasks.simpler.bridge_table.config import PutCarrotOnPlateConfig
            return PutCarrotOnPlateConfig()
        case "put_spoon_on_table_cloth":
            from eden.tasks.simpler.bridge_table.config import PutSpoonOnTableClothConfig
            return PutSpoonOnTableClothConfig()
        case "stack_green_cube_on_yellow_cube":
            from eden.tasks.simpler.bridge_table.config import StackGreenCubeOnYellowCube
            return StackGreenCubeOnYellowCube()
        case "put_eggplant_in_basket":
            from eden.tasks.simpler.bridge_sink.config import PutEggplantInBasket
            return PutEggplantInBasket()
        case _:
            raise ValueError(f"Unknown task: {task}")


def configure_robotarena_timing(cfg):
    """Apply RobotArena's 500 Hz physics / 5 Hz WidowX control timing."""
    cfg.env_options.sim_dt = ROBOTARENA_SIM_DT
    cfg.env_options.decimation = ROBOTARENA_DECIMATION
    return cfg


def configure_timing(cfg, *, sim_dt: float, decimation: int, sim_substeps: int = 1):
    """Apply explicit physics timing while validating the supplied values."""
    if sim_dt <= 0:
        raise ValueError(f"sim_dt must be positive, got {sim_dt}.")
    if decimation <= 0:
        raise ValueError(f"decimation must be positive, got {decimation}.")
    if sim_substeps <= 0:
        raise ValueError(f"sim_substeps must be positive, got {sim_substeps}.")
    cfg.env_options.sim_dt = sim_dt
    cfg.env_options.decimation = decimation
    cfg.env_options.sim_substeps = sim_substeps
    return cfg


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_episode(
    env: RLEnvBase,
    policy: PolicyBase,
    args: argparse.Namespace,
    episode: int,
) -> bool:
    """Run one episode. Returns True if the task succeeded."""
    render_camera = env.cameras["camera"]

    obs, _ = env.reset()
    if isinstance(policy, ClientMixin):
        policy.reset_server()

    if args.rec:
        render_camera.start_recording()

    success = False
    previous_welding_state: tuple[bool, bool, bool, bool] | None = None

    print(f"Starting episode {episode}... max_steps={args.max_steps}")

    for step in range(args.max_steps):
        if args.vis:
            # Most policies concatenate the image group into a tensor. Octo
            # preserves the named ``rgb`` term, so accept both layouts.
            image = obs["image"]
            if isinstance(image, dict):
                image = image["rgb"]
            image_np = image.cpu().numpy()
            if image_np.ndim == 4:
                image_np = image_np[0]
            cv2.imshow("SimplerEnv", image_np[..., ::-1])  # RGB -> BGR
            cv2.waitKey(1)

        print(f"  Step {step + 1}/{args.max_steps}")
        action = policy.step(obs)
        try:
            obs, _, _, _, _ = env.step(action)
        except Exception as e:
            print(f"  [step {step + 1}] SIM ERROR: {e}")
            break

        if args.welding:
            welding = env.action_manager.terms["welding_controller"]
            welding_state = (
                bool(welding.last_left_contact.any().item()),
                bool(welding.last_right_contact.any().item()),
                bool(welding.last_grasping.any().item()),
                bool(welding._welded.any().item()),
            )
            # Report state transitions rather than printing the same state on
            # every control tick. This makes successful weld/release events
            # easy to find in batch logs while retaining contact diagnostics.
            if welding_state != previous_welding_state and (
                any(welding_state) or (previous_welding_state is not None and any(previous_welding_state))
            ):
                left, right, grasping, welded = welding_state
                gripper = getattr(policy, "last_diagnostics", {}).get("gripper_intent", "unknown")
                candidate = getattr(welding, "last_candidate_link_idx", None)
                print(
                    f"  [welding step {step + 1}] gripper={gripper} "
                    f"left={left} right={right} grasping={grasping} "
                    f"welded={welded} candidate_link={candidate}"
                )
            previous_welding_state = welding_state

        if env.metric_manager is not None and env.metric_manager.success_buf.any():
            print(f"  [step {step + 1}] SUCCESS")
            success = True
            break

    if not success:
        print(f"  [step {args.max_steps}] TIMEOUT")

    if args.rec:
        os.makedirs(args.rec_dir, exist_ok=True)
        outcome = "success" if success else "fail"
        save_path = os.path.join(
            args.rec_dir,
            f"{args.task}_ep{episode:02d}_{outcome}.mp4",
        )
        # control_hz = round(1.0 / (env.cfg.env.sim_dt * env.cfg.env.decimation))
        render_camera.stop_recording(save_path) # , fps=control_hz)
        print(f"  Recording saved: {save_path}")

    return success


def main():
    parser = argparse.ArgumentParser(
        description="Inference with an Eden policy class on SimplerEnv"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="stack_green_cube_on_yellow_cube",
        choices=[
            "put_carrot_on_plate",
            "put_spoon_on_table_cloth",
            "stack_green_cube_on_yellow_cube",
            "put_eggplant_in_basket",
        ],
    )
    parser.add_argument(
        "--model",
        type=str,
        default="open_pi_zero",
        choices=list(POLICY_REGISTRY.keys()),
        help="Policy class to use (must be registered in POLICY_REGISTRY)",
    )
    parser.add_argument("--port", type=int, default=9010,
                        help="Port of the policy server")
    parser.add_argument("--host", type=str, default="localhost",
                        help="Hostname or IP address of the policy server")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to run")
    parser.add_argument("--max-steps", type=int, default=100,
                        help="Maximum steps per episode")
    parser.add_argument("--vis", "-v", action="store_true",
                        help="Show live camera feed via OpenCV")
    parser.add_argument("--rec", "-r", action="store_true",
                        help="Record each episode to an mp4 file")
    parser.add_argument("--rec-dir", type=str, default="./recordings",
                        help="Directory to save recordings (default: ./recordings)")
    parser.add_argument("--cpu", action="store_true",
                        help="Use CPU backend instead of GPU")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="HTTP request timeout for the policy server in seconds (default: 120)")
    parser.add_argument("--sim-dt", type=float, default=ROBOTARENA_SIM_DT,
                        help="Physics timestep in seconds (default: 0.002, RobotArena 500 Hz)")
    parser.add_argument("--decimation", type=int, default=ROBOTARENA_DECIMATION,
                        help="Physics steps per policy action (default: 100, RobotArena 5 Hz)")
    parser.add_argument("--sim-substeps", type=int, default=1,
                        help="Genesis integrator substeps per physics step (default: 1)")
    parser.add_argument("--no-ee-offset", action="store_true",
                        help="A/B test OpenPI-Zero without its nominal 9.3575 cm virtual-EE offset")
    parser.add_argument(
        "--welding",
        action="store_true",
        help="Enable RobotArena-compatible two-finger grasp welding (OpenPI-Zero only)",
    )
    args = parser.parse_args()

    if args.welding and args.model != "open_pi_zero":
        parser.error("--welding is currently supported only with --model open_pi_zero")

    en.init(backend=gs.cpu if args.cpu else gs.gpu, debug=False)

    policy_cls = POLICY_REGISTRY[args.model]

    cfg = configure_timing(
        _build_cfg(args.task),
        sim_dt=args.sim_dt,
        decimation=args.decimation,
        sim_substeps=args.sim_substeps,
    )
    cfg.env_options.enable_default_keybinds = False

    # open-pi-zero's Bridge proprio/actions are expressed at the WidowX URDF's
    # ee_gripper_link (the grasp point between the fingers). Eden's MJCF only
    # exposes gripper_link, which sits ~9.36 cm behind it along local +x:
    #   ee_arm (0.043) + gripper_bar (0) + ee_bar (0.023) + ee_gripper (0.027575)
    # The offset shifts both the reported pose and the IK target to that frame.
    use_open_pi_zero_offset = args.model == "open_pi_zero" and not args.no_ee_offset
    ee_offset = (0.093575, 0.0, 0.0) if use_open_pi_zero_offset else (0.0, 0.0, 0.0)

    # Override observations and actions with what the chosen policy requires.
    cfg.observation_options = ObservationManagerOptions(**policy_cls.observation_options(
        camera_name="camera",
        entity_name="robot",
        ee_link_name="gripper_link",
        gripper_dof_name="left_finger",
        ee_link_offset_pos=ee_offset,
    ))
    # open-pi-zero's Bridge model was evaluated with SimplerEnv's
    # arm_pd_ee_target_delta_pose_align2 controller (use_target=True): deltas
    # accumulate on the previous *commanded target* pose, not the current actual
    # EE pose. "pose_ik" replicates that; the default "delta_ik" does not.
    action_kwargs = dict(entity_name="robot")
    if args.model == "open_pi_zero":
        action_kwargs["execution_mode"] = "pose_ik"
        action_kwargs["ee_link_offset_pos"] = ee_offset
        action_kwargs["enable_welding"] = args.welding
        action_kwargs["welding_mode"] = "robotarena"
        # The fixed support geometry must never become a grasp candidate.
        # For every SIMPLER task, the movable manipulation object is `source`.
        action_kwargs["welding_ignore_entities_name"] = ["plane", "target"]
    cfg.action_options = ActionManagerOptions(**policy_cls.action_options(**action_kwargs))

    env = RLEnvBase.from_config(cfg, show_viewer=False, eval_mode=True)
    env.build()

    task_description = cfg.language_instructions[0]
    print(f"Task:   {task_description}")
    print(f"Model:  {args.model}  (http://{args.host}:{args.port})")
    if args.model == "open_pi_zero":
        print(f"EE offset: {ee_offset} ({'disabled A/B' if args.no_ee_offset else 'nominal'})")
        print(f"Welding: {'on (RobotArena-compatible)' if args.welding else 'off'}")
    print(
        f"Timing: sim_dt={cfg.env_options.sim_dt:g}s "
        f"({1.0 / cfg.env_options.sim_dt:g} Hz physics), "
        f"decimation={cfg.env_options.decimation}, "
        f"sim_substeps={cfg.env_options.sim_substeps}, "
        f"control={1.0 / (cfg.env_options.sim_dt * cfg.env_options.decimation):g} Hz"
    )

    policy = policy_cls(
        env=env,
        options=policy_cls.configure(
            host=args.host,
            port=args.port,
            request_timeout=args.timeout,
        ),
    )
    if isinstance(policy, ClientMixin):
        policy.set_task(task_description)

    successes = 0
    for ep in range(args.episodes):
        print(f"\nEpisode {ep + 1}/{args.episodes}")
        success = run_episode(env, policy, args, episode=ep + 1)
        if success:
            successes += 1

    print(f"\nResults: {successes}/{args.episodes} succeeded "
          f"({100 * successes / args.episodes:.1f}%)")

    if args.vis:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
