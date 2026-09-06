# RobotArena Inf Open-Pi-Zero inference

This example runs Eden's converted `robotarena_inf_bridge` scenes with the reusable
`OpenPiZeroPolicy` HTTP client.

First start RobotArena's Open-Pi-Zero Bridge server. From the RobotArena checkout:

```bash
cd open-pi-zero
bash slurm/eval_simpler_bridge_server.sh
```

RobotArena documents port `9040` for this server. Then, from the Eden checkout:

```bash
.venv/bin/python examples/projects/manipulation/robotarena_inf/inference_policy_client.py \
  --scene scene14 --port 9040 --rec
```

On first use, Eden downloads the selected scene from
`Kashu7100/eden_robotarena_inf` into `eden/assets/robotarena_inf`. The repository
stores each scene under `bridge/<scene>/`; no manual download or conversion is
required for published scenes.

The integration uses the scene's calibrated `camera` and language instruction.
Open-Pi-Zero observations and actions come from `eden/extensions`: the policy sees
RobotArena's 8-D commanded-target proprioceptive state, targets the WidowX virtual
gripper frame 9.3575 cm ahead of `gripper_link`, accumulates policy deltas through
pose IK, and enables collision-aware welding. Closing targets the legal WidowX
finger limits with bounded force control. The default `robotarena`
compatibility preset keeps Eden's catalogued WidowX MJCF and its native stable
arm gains; it does not load or vendor a RobotArena robot URDF.

The 9.3575 cm offset is the exact Open-Pi-Zero/SIMPLER WidowX URDF chain from
`gripper_link` to `ee_gripper_link` (`0.043 + 0.023 + 0.027575` metres). For
empirical calibration, `--grasp-offset X Y Z` adds a local XYZ correction to
that nominal frame and applies the same corrected frame to both policy
proprioception and pose IK. For example, `--grasp-offset 0 0 -0.005` shifts the
virtual grasp point 5 mm along local -Z.

Each episode first runs five closed-gripper pose-hold cycles, matching
RobotArena's warmup before its 60 policy actions. Recording begins after this
warmup. Use `--warmup-steps` to adjust the warmup independently of
`--max-steps`, which counts only policy actions.

The default `--timing robotarena` exactly follows RobotArena's Genesis timing:
60 simulation steps at 5 ms per policy action, giving a 0.3-second policy
interval (3.33 Hz). Each step uses two internal integrator substeps because the
retained MJCF has a finger equality constraint. `--timing simpler` provides the existing Eden SIMPLER
settings (`sim_dt=0.002`, `decimation=60`) for an A/B comparison. The fingers
also use RobotArena's force-control convention with position, velocity, and
effort safety limits, so they do not keep driving through a grasped object.
The integration allows 150 collision pairs and disables Genesis GJK collision
detection by default, matching RobotArena's current rigid-solver configuration.
Pass `--gjk-collision` for an A/B comparison.

RobotArena's visual settings are also matched: shadows are disabled and ambient
light is `(0.4, 0.4, 0.4)`. At startup, each object's built collision AABB is
lifted to 1 mm above the ground and object overlaps are resolved in up to five
passes. A hidden 2 m × 2 m × 1 cm collision pad has its top at `z=0`; the
background-replacement plane sits below it. This keeps pressed objects from
tunneling beneath an infinitesimally thin plane.

For diagnosing a stalled grasp, pass `--debug-policy` to print each raw action,
action-queue depth, measured EE motion, target error, IK validity, and weld state.
Pass `--no-welding` to determine whether a stall comes from the policy/IK path or
from a grasp constraint.

Most reconstructed RobotArena Inf scenes do not define a binary success metric.
For those scenes the example reports rollout completion rather than success or
failure. Scenes whose published metadata includes a placement predicate report
binary success. Recording filenames include `robotarena_inf_bridge`, the scene
name, and a safe slug of the scene's language instruction.
