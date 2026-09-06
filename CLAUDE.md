# RobotArena360

VLA (Vision-Language-Action) policy evaluation in interactable Gaussian-splat digital twins of
DROID scenes. This repo is the **benchmark runner**: it builds an Eden/Genesis scene per task,
drives a remote policy server over the network, records rollouts, and scores them.

The simulator is the sibling checkout `../Eden` (branch `robotarena360`). RobotArena360 is
installed **into Eden's venv** and imports Eden at runtime; Eden/Genesis/torch/Nyx are deliberately
not declared in `pyproject.toml`.

## Environment

- Python env: `../Eden/.venv` (managed by `uv`). Use `../Eden/.venv/bin/python` or `uv run` from Eden.
- Install this package **editable** so source edits take effect:
  `uv pip install --python ../Eden/.venv/bin/python --no-deps -e .`
  A plain `pip install .` / `uv pip install .` copies a snapshot into site-packages that shadows the
  source tree; if a traceback shows `site-packages/robotarena360/...`, the install is stale.
- `robotarena360/__init__.py` sets `SETUPTOOLS_USE_DISTUTILS=stdlib` before Eden is imported; gsplat's
  CUDA JIT needs it in this environment. Keep that import order (package first, then `eden`).
- GPU cluster (slurm). Nyx path tracing needs a working Vulkan driver on the node; if you see
  `NVVM compilation failed` + Vulkan pipeline errors, try another node before debugging code.
  Eden's `examples/recipes/rendering/minimal_nyx.py` is the one-minute Nyx smoke test.

## Layout

| Path | What it is |
|---|---|
| `robotarena360/cli.py` | `ra360` entry point: `run`, `score`, `show-config`, `list-scenes` |
| `robotarena360/config.py` | YAML layering + YAML→argv translation (`POLICY_MODEL_NAMES`, `SECTION_PREFIXES`, `build_argv`) |
| `robotarena360/evaluator.py` | The whole evaluation loop (~8k lines): argparse, scene build, `POLICY_REGISTRY`, `build_policy`, `build_action_obs_options`, rollout, recording |
| `robotarena360/configs/` | Shipped YAML: `benchmark_default.yaml`, `policies/<name>.yaml`, `visual/*.yaml`, `scenes/droid_benchmark.yaml` (`configs/` at repo root is a symlink to it) |
| `robotarena360/render/` | Nyx shadow compositing, Gaussian shadow renderer (gsplat-backed), previews |
| `robotarena360/physics/`, `surface/`, `control/` | Collision/contact profiles, operation-surface fitting, gripper/arm control helpers |
| `robotarena360/task_specs/` | One `droidNNN.py` per scene: instruction, objects, success rubric |
| `robotarena360/scoring/` | Vendored evalkit: `ra360 score`, `episodes.csv`, `leaderboard.md`, viz |
| `docs/` | `POLICY_SERVERS.md` (how to launch each server), `REFERENCE_RUN.md`, `SCORING_SPEC.md`, `RENDERING_AND_PHYSICS.md` (visual profile, shadow modes, physics keys, gs-nyx pin), `CONTAINERS.md` (SIF/Docker build, venv in container) |
| `tests/` | pytest; most need the sim venv, `test_world_lab_evaluate_placement.py` stubs it |
| `results/<run>/<policy>/` | Outputs: `argv_*.txt`, `merged_config_*.yaml`, episode dirs, `episodes.csv`, `leaderboard.md` |
| `RobotArena360_assets/` | Downloaded scene assets (`bash scripts/download_assets.sh`) |

## How a run works

1. `ra360 run --policy <name>` loads `benchmark_default.yaml` < `visual/<profile>.yaml` <
   `policies/<name>.yaml` < local config < `--config` < `--set` overrides (`config.py:load_config`).
2. `config.build_argv` turns the merged YAML into evaluator flags; `policy.name` maps to `--model`
   through `POLICY_MODEL_NAMES`, nested `policy.<x>` blocks map to `--<x>-*` flags through
   `SECTION_PREFIXES`.
3. `cli.cmd_run` probes the policy server (`probe.py`), then calls `evaluator.main(argv)` in-process
   once per scene, and aggregates scores after each scene.
4. In the evaluator: `build_action_obs_options(model, ...)` picks cameras/action space, the scene is
   built as an Eden `EdenNyxSplatConfig` (Nyx) or `EdenSplatRLConfig` (gsplat) with root-level
   `splat_options`, `build_policy(model, ...)` instantiates the Eden policy adapter, then the rollout.

Useful commands:

```bash
ra360 run --policy cosmos3 --scenes droid2 --episodes 1 --host <server-node> --port 8050
ra360 run --policy gr00t --dry-run          # print merged config + per-scene argv, no sim
ra360 show-config --policy molmoact2
ra360 score results/generic-home-1200/gr00t --viz
pytest tests/test_config_reference.py tests/test_world_lab_evaluate_placement.py   # fast, no GPU
```

## Adding a policy

Use the `deploy-vla` skill (`.claude/skills/deploy-vla/SKILL.md`). Short version: the Eden adapter
lives in `../Eden/eden/extensions/policies/<name>/`; on this side you touch `evaluator.py`
(`POLICY_REGISTRY`, `POLICY_DEFAULT_PORTS`, `FRANKA_50HZ_POLICY_MODELS`, `build_action_obs_options`,
`build_policy`, argparse flags), `config.py` (`POLICY_MODEL_NAMES`, `SECTION_PREFIXES`), a new
`configs/policies/<name>.yaml`, the two tests that enumerate policies, and `docs/POLICY_SERVERS.md`.

## Conventions and gotchas

- Eden gripper convention is **> 0 = CLOSE**; every adapter documents how it maps the server's
  output onto that. Get this wrong and the arm never grasps.
- Franka policies run on a 50 Hz plant (`decimation=5`, `sim_dt=0.004`); a model missing from
  `FRANKA_50HZ_POLICY_MODELS` silently falls to `decimation=16` and breaks `--render-cadence action`.
- `splat_options` lives on the config **root** (Eden ≥ the #857 change), never under `scene_options`.
- Nyx shadow modes: `native-catcher` is the default for the benchmark; `gaussian-gbuffer` relies on
  buffers the gsplat backend only approximates (see `render/gaussian_depth_splat_renderer.py`).
- `tests/test_world_lab_evaluate_placement.py` stubs every Eden symbol `evaluator.py` imports; add
  new imports to its stub table or the whole test module fails to import.
- Two placement tests (`cloak_wrist_profile`, `sim_stats_contact_summary`) currently fail for
  reasons unrelated to policy wiring.
- Do not commit `results/`, `logs/`, `__nyx_cache__/`, or `RobotArena360_assets/`.
