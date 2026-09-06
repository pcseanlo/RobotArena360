# RobotArena360

Evaluate vision-language-action (VLA) policies inside interactable Gaussian-splat digital
twins of real [DROID](https://droid-dataset.github.io/) tabletop scenes. Each scene is a
reconstructed background splat plus collision mesh, aligned to the real Franka base frame,
with the manipulated objects as separate rigid bodies, the original exterior and wrist camera
calibration, and the original language instruction. Policies run unchanged behind their own
servers; the simulator ([Eden](https://github.com/Kashu7100/Eden) on Genesis, rendered with
the Nyx path tracer) feeds them the same observations they would receive on the robot.

21 scenes, one command per policy, one YAML that pins every simulation parameter.

## Install

Python 3.11+ with CUDA. Two repositories: the simulator (Eden, branch `robotarena360`, which
carries the DROID policy adapters and placement terms) and this package, installed into the
same environment.

```bash
# 1. Eden, RobotArena360 branch (brings Genesis, PyTorch and the Nyx renderer)
git clone -b robotarena360 git@github.com:pcseanlo/Eden.git
cd Eden && uv sync --extra nyx --extra all && source .venv/bin/activate && cd ..
#    (or: pip install -e "./Eden[nyx,all]")

# 2. this package
git clone git@github.com:pcseanlo/RobotArena360.git
pip install -e ./RobotArena360
```

The lab runs everything inside the Eden Apptainer image (`eden.sif`), where step 2 goes into
the container's venv; see `scripts/slurm/container_env.sh`.

## Assets

```bash
bash scripts/download_assets.sh                   # all benchmark scenes, ~4.1 GB
export ROBOTARENA360_ASSETS=$PWD/RobotArena360_assets
ra360 list-scenes
```

The assets live at [pcseanlo/RobotArena360_Assets](https://huggingface.co/datasets/pcseanlo/RobotArena360_Assets).
Per scene: `interactable_background_assets/` (trimmed splat + collider), `alignment/`
(pose, scale, operation surface, shadow receiver), `metadata/` (cameras, trajectory,
`lang.txt`, object masks), `assets/` (object meshes), `scene_background/` (table texture).

## Run the benchmark

1. Start the policy server for the model you want to evaluate. Commands and ports for
   GR00T, pi0.5, pi0-FAST, MolmoAct2, Galaxea, RLDX-1 and Cosmos3 are in
   [docs/POLICY_SERVERS.md](docs/POLICY_SERVERS.md). The runner never launches servers.
2. Run:

```bash
ra360 run --policy gr00t                                  # 21 benchmark scenes x 4 episodes
ra360 run --policy pi05 --host gpu-node-12 --port 8020    # server on another node
ra360 run --policy gr00t --scenes droid820 --episodes 1   # smoke test
ra360 run --policy gr00t --dry-run                        # print merged config + evaluator argv
```

Results land in `results/<run.name>/<policy>/`, one folder per episode with the main and
wrist camera videos, a gripper composite, simulation statistics (`*_sim_stats.npz`) and a
per-object contact summary. The merged configuration and the exact evaluator command lines
are saved next to them.

## Configuration

`configs/benchmark_default.yaml` is the benchmark. It reproduces the lab's reference run
([docs/REFERENCE_RUN.md](docs/REFERENCE_RUN.md)): stock Franka gains, 40 ms action delay,
high-fidelity gripper collision, photoreal Nyx lighting, native-catcher shadows, 1200 executed
policy actions per episode. Layers merge in this order, later wins:

```
configs/benchmark_default.yaml
  < configs/visual/<render.visual_profile>.yaml     # photoreal | legacy_flat
  < configs/policies/<policy>.yaml                  # port, gripper handling, policy-specific flags
  < --config my_experiment.yaml                     # any subset of keys
  < --set section.key=value                         # repeatable
```

Every YAML leaf maps to one evaluator flag (`physics.arm_gain_profile` ->
`--arm-gain-profile`, `render.shadow.mode` -> `--nyx-shadow-mode`, `nyx.spp` ->
`--nyx-spp`), so any of the evaluator's ~200 options can be set from YAML without touching
code. Common experiments:

```bash
ra360 run --policy pi05 --set physics.arm_gain_profile=pi-sysid --run-name pi-kpkd
ra360 run --policy gr00t --set render.shadow.mode=gaussian-gbuffer --run-name gbuffer
ra360 run --policy gr00t --set physics.droid_reset_profile=recorded
ra360 run --policy gr00t --set render.visual_profile=legacy_flat
ra360 show-config --policy molmoact2
```

## Cluster

```bash
export EDEN_CONTAINER=/path/to/eden.sif EDEN_ROOT=/path/to/Eden ROBOTARENA360_ASSETS=/path/to/assets
sbatch scripts/slurm/submit_benchmark.sbatch gr00t --host <server-node>
```

`scripts/slurm/container_env.sh` wraps any command in the container with the GPU/Vulkan setup
Nyx needs and can be used interactively.

## Repository layout

```
robotarena360/            package
  evaluator.py            scene assembly + rollout (the long-standing evaluator, path-remapped)
  config.py  paths.py     YAML -> argv, asset layout
  cli.py  probe.py        `ra360`, policy-server readiness probe
  physics/ control/ render/ surface/
configs/                  benchmark_default.yaml, policies/, visual/, scenes/
scripts/                  download_assets.sh, upload_assets_to_hf.sh, slurm/
docs/                     REFERENCE_RUN.md, POLICY_SERVERS.md, GAUSSIAN_SHADOWS.md, SIMULATION_STABILITY.md
tests/                    pytest (config golden test + unit tests of the physics/render helpers)
```

## Tests

```bash
pytest tests/test_config_reference.py     # default config regenerates the reference command line
pytest tests                              # full suite (needs the simulator venv for a few modules)
```

## Citation and license

Code is MIT licensed. Scenes derive from DROID episodes; the asset dataset card lists the
attribution. Citation to follow with the paper.
