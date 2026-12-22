# RobotArena360

VLA (Vision-Language-Action) policy evaluation in interactable Gaussian-splat digital twins of
DROID scenes. This repo is the **benchmark runner**: it builds an Eden/Genesis scene per task,
drives a remote policy server over the network, records rollouts, and scores them.

The simulator is the git submodule `Eden/` (`git@github.com:pcseanlo/Eden.git`, `main`: the RobotArena360
fork of public Eden, `embodied-ai-nexus/Eden`, currently identical to it; see `docs/UPSTREAM_SYNC.md` for how
to sync and what changed).
RobotArena360 is installed **into Eden's venv** and imports Eden at runtime; Eden/Genesis/torch/Nyx are
deliberately not declared in `pyproject.toml`. After cloning: `git submodule update --init`.

## Environment

- Python env: `Eden/.venv` (Python 3.12, managed by `uv`; built inside `eden.sif` from the real
  `Eden/` path, so it also runs on the host: `Eden/.venv/bin/python -m pytest ...`). Eden needs
  Python >= 3.12 (`gs-nyx` 0.1.9 has no 3.13 wheels) and pins `genesis-world==1.4.7`.
- Install this package **editable** so source edits take effect:
  `uv pip install --python Eden/.venv/bin/python --no-deps -e .`
  A plain `pip install .` / `uv pip install .` copies a snapshot into site-packages that shadows the
  source tree; if a traceback shows `site-packages/robotarena360/...`, the install is stale.
- `robotarena360/__init__.py` sets `SETUPTOOLS_USE_DISTUTILS=stdlib` before Eden is imported, on Python
  < 3.12 only (gsplat's CUDA JIT needs it there; 3.12 has no stdlib `distutils`, and the setting would
  break `import setuptools`). Keep that import order (package first, then `eden`).
- GPU cluster (slurm). Nyx path tracing needs a working Vulkan driver on the node; if you see
  `NVVM compilation failed` + Vulkan pipeline errors, try another node before debugging code.
  Eden's `examples/recipes/rendering/minimal_nyx.py` is the one-minute Nyx smoke test.
- Eden downloads robot/object assets into `$EDEN_ASSETS_DIR` (default `~/.cache/eden/assets`; `/home`
  is nearly full, and under the container's `--no-home` it does not persist).
  `scripts/slurm/container_env.sh` sets it to `<repo>/.cache/eden_assets`.

## Layout

| Path | What it is |
|---|---|
| `robotarena360/cli.py` | `ra360` entry point: `run`, `score`, `submit`, `show-config`, `list-scenes` |
| `robotarena360/provenance.py`, `submission.py` | `run_manifest_*.json` written by `ra360 run`; `ra360 submit` (check, package, `--verify`, upload; see `docs/SUBMITTING.md`) |
| `robotarena360/submission_bot.py` | Hourly review of submission pull requests (`.github/workflows/review-submissions.yml`); must run with numpy, pyyaml and huggingface_hub only |
| `robotarena360/config.py` | YAML layering + YAML→argv translation (`POLICY_MODEL_NAMES`, `SECTION_PREFIXES`, `build_argv`) |
| `robotarena360/evaluator.py` | The whole evaluation loop (~8k lines): argparse, scene build, `POLICY_REGISTRY`, `build_policy`, `build_action_obs_options`, rollout, recording |
| `robotarena360/configs/` | Shipped YAML: `benchmark_default.yaml`, `policies/<name>.yaml`, `visual/*.yaml`, `scenes/droid_benchmark.yaml` (`configs/` at repo root is a symlink to it) |
| `robotarena360/render/` | Nyx shadow compositing, Gaussian shadow renderer (gsplat-backed), previews |
| `robotarena360/physics/`, `surface/`, `control/` | Collision/contact profiles, operation-surface fitting, gripper/arm control helpers |
| `robotarena360/task_specs/` | One `droidNNN.py` per scene: instruction, objects, success rubric |
| `robotarena360/scoring/` | Vendored evalkit: `ra360 score`, `episodes.csv`, `leaderboard.md`, viz |
| `docs/` | `POLICY_SERVERS.md` (how to launch each server), `REFERENCE_RUN.md`, `SCORING_SPEC.md`, `SUBMITTING.md` (leaderboard rules and checks), `RENDERING_AND_PHYSICS.md` (visual profile, shadow modes, physics keys, gs-nyx versions), `CONTAINERS.md` (SIF/Docker build, venv in container), `UPSTREAM_SYNC.md` (which upstream evaluator / Eden state the release matches, what to preserve when syncing) |
| `tests/` | pytest; most need the sim venv, `test_world_lab_evaluate_placement.py` stubs it |
| `results/<run>/<policy>/` | Outputs: `argv_*.txt`, `merged_config_*.yaml`, episode dirs, `episodes.csv`, `leaderboard.md` |
| `RobotArena360_assets/` | Downloaded scene assets (`bash scripts/download_assets.sh`) |

## How a run works

1. `ra360 run --policy <name>` loads `benchmark_default.yaml` < `visual/<profile>.yaml` <
   `policies/<name>.yaml` < local config < `--config` < `--set` overrides (`config.py:load_config`).
2. `config.build_argv` turns the merged YAML into evaluator flags; `policy.name` maps to `--model`
   through `POLICY_MODEL_NAMES`, nested `policy.<x>` blocks map to `--<x>-*` flags through
   `SECTION_PREFIXES`.
3. `cli.cmd_run` probes the policy server (`probe.py`), then runs `evaluator.main(argv)` once per
   scene in a fresh child process (`cli.run_evaluator`; gs-nyx cannot be torn down and rebuilt in one
   process), and aggregates scores after each scene.
4. In the evaluator: `build_action_obs_options(model, ...)` picks cameras/action space, the scene is
   built as an Eden `EdenNyxSplatConfig` (Nyx) or `EdenSplatRLConfig` (gsplat) with root-level
   `splat_options`, `build_policy(model, ...)` instantiates the Eden policy adapter, then the rollout.

Useful commands:

```bash
ra360 run --policy cosmos3 --scenes droid2 --episodes 1 --host <server-node> --port 8050
ra360 run --policy gr00t --dry-run          # print merged config + per-scene argv, no sim
ra360 show-config --policy molmoact2
ra360 score results/generic-home-1200/gr00t --viz
ra360 submit results/<run>/<policy> --dry-run   # check and package for the leaderboard, no upload
pytest tests/test_config_reference.py tests/test_world_lab_evaluate_placement.py   # fast, no GPU
```

## Adding a policy

Use the `deploy-vla` skill (`.claude/skills/deploy-vla/SKILL.md`). Short version: the Eden adapter
lives in `Eden/eden/extensions/policies/<name>/`; on this side you touch `evaluator.py`
(`POLICY_REGISTRY`, `POLICY_DEFAULT_PORTS`, `FRANKA_50HZ_POLICY_MODELS`, `build_action_obs_options`,
`build_policy`, argparse flags), `config.py` (`POLICY_MODEL_NAMES`, `SECTION_PREFIXES`), a new
`configs/policies/<name>.yaml`, the two tests that enumerate policies, and `docs/POLICY_SERVERS.md`.

## Conventions and gotchas

- Gripper collision profiles (`GRIPPER_COLLISION_PROFILES`, `collision_link_patterns`) only take effect since
  Eden #21 (2026-11-19): before it, and on every Genesis >= 1.4, Eden's mask was inert and every Robotiq link
  collided. The default `high-fidelity-eef` masks the two couplers; `all` reproduces the old behaviour.
- Gripper: clients forward the server's raw value and Eden's env gripper term
  (`GripperDecisionController`) decides open/close. Its settings come from
  `build_action_obs_options` and must match what `build_policy` configures, or the policy refuses
  the env at construction. `WeldFromGripperDecision` makes the weld follow that same decision.
- Eden's DROID clients (pi setups, MolmoAct2, Cosmos3, Galaxea, GR00T) refuse an env whose `env.dt` is
  not 1/15 s. The plant stays at 50 Hz with a separate 1/15 s policy clock (`policy_action_period_s`), and
  `PolicyClockPiPolicy` (pi) / `policy_clock_control_rate` (the rest, at construction) make them check that
  clock instead. Cameras, arm and gripper reach Eden's adapters only through the env terms
  `build_action_obs_options` builds; their `configure()` no longer takes them.
- Franka policies run on a 50 Hz plant (`decimation=5`, `sim_dt=0.004`); a model missing from
  `FRANKA_50HZ_POLICY_MODELS` silently falls to `decimation=16` and breaks `--render-cadence action`.
- Object poses are authored-frame poses (`relative=True`, Genesis' default). On Genesis >= 1.4,
  `relative=False` is the solver frame (centre of mass + principal axes of a free body); writing a
  `default_root_quat` there rotates the object by its inertial alignment (droid2's tiger toppled).
  Only fixed surfaces may be posed with `relative=False` (`tests/test_eden_adaptation.py` pins it).
- `configs/leaderboard.yaml` pins the Eden commit, Genesis/Nyx versions and scene file hashes a submission
  must have been made with (`tests/test_submission.py` compares it with the submodule). Moving any of them
  makes published entries incomparable: raise its `version` and re-run them, do not just update the pin.
- The Robotiq and wrist camera sit at +45 deg yaw (`physics.gripper_mount_yaw_deg`), as on the real
  DROID rig and in the GPT6 layout run; every reset settles objects at their refined poses
  (`physics.object_settle`).
- `splat_options` lives on the config **root** (Eden ≥ the #857 change), never under `scene_options`.
- Nyx shadow modes: `native-catcher` is the default for the benchmark; `gaussian-gbuffer` relies on
  buffers the gsplat backend only approximates (see `render/gaussian_depth_splat_renderer.py`).
- `tests/test_world_lab_evaluate_placement.py` stubs every Eden symbol `evaluator.py` imports; add
  new imports to its stub table or the whole test module fails to import. Tests that must not
  import the evaluator (it needs CUDA) extract definitions with `ast` instead
  (`test_settle_gate_clock.py`, `test_eden_adaptation.py`).
- `tests/test_config_flags.py` checks that every leaf of every shipped YAML maps to a flag the
  evaluator defines; remove the YAML key when you remove a flag.
- The DROID arm is Eden's `FrankaEmikaPandaNoHand` (`DROID_ARM_OPTIONS_CLASS`), the hand-less Panda every
  DROID policy was trained on and Eden's `Droid` default. Not `FrankaResearch3`: since Eden #1029 that
  loads a real FR3 (other limits, inertials, friction). The Nyx material correction copies the file the
  robot class loads (`_resolve_robot_mjcf`), so corrected and uncorrected runs build the same robot.
- open_pi_zero, molmoact and rldx adapters are not in public Eden; the evaluator imports them only if
  present (`_import_optional_adapter`) and refuses those models otherwise (`require_policy_adapter`).
- Do not commit `results/`, `logs/`, `__nyx_cache__/`, or `RobotArena360_assets/`.
