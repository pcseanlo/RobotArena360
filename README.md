# RobotArena360

Evaluate vision-language-action (VLA) policies inside interactable Gaussian-splat digital
twins of real [DROID](https://droid-dataset.github.io/) tabletop scenes. Each scene is a
reconstructed background splat plus collision mesh, aligned to the real Franka base frame,
with the manipulated objects as separate rigid bodies, the original exterior and wrist camera
calibration, and the original language instruction. Policies run unchanged behind their own
servers; the simulator ([Eden](https://github.com/pcseanlo/Eden) on Genesis, rendered with
the Nyx path tracer) feeds them the same observations they would receive on the robot.

21 scenes, one command per policy, one YAML that pins every simulation parameter.

## Install

Python 3.12 with CUDA (Eden needs >= 3.12; the pinned `gs-nyx` 0.1.9 ships wheels up to 3.12). The simulator, Eden (on Genesis, rendered by Nyx), is a git
submodule of this repository: `Eden/` tracks `main` of
[pcseanlo/Eden](https://github.com/pcseanlo/Eden), the RobotArena360 fork of
[public Eden](https://github.com/embodied-ai-nexus/Eden), kept in sync with it (Eden 0.1.1 on
Genesis 1.4.7). Eden caps `gs-nyx` below 0.1.10, which the current `gs-nyx-plugin` cannot load.
RobotArena360 is installed into Eden's environment.

```bash
# 1. this repository and the Eden submodule
git clone --recurse-submodules git@github.com:pcseanlo/RobotArena360.git
cd RobotArena360                     # (existing clone: git submodule update --init)

# 2. Eden's venv (brings Genesis, PyTorch and the Nyx renderer)
cd Eden
uv sync --python 3.12 --extra nyx --extra all
source .venv/bin/activate
cd ..

# 3. pin PyTorch to the CUDA 128 build the benchmark was validated with
uv pip install \
  torch==2.11.0 \
  torchvision==0.26.0 \
  torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu128

# 4. this package, editable
uv pip install -e .

# 5. where Eden downloads robot and object assets (default ~/.cache/eden/assets)
export EDEN_ASSETS_DIR=$PWD/.cache/eden_assets
```

The torch pin comes after `uv sync`, which resolves Eden's own `torch>=2.9.2` range against
PyPI; step 3 swaps in the cu128 wheel without touching anything else.

Step 4 also installs the wire-format clients the policy adapters need (`json-numpy`,
`msgpack-numpy`, `websockets`), which Eden's `all` extra does not include.

The lab runs everything inside an Apptainer container built from the published
`bungeeee/ubuntu22.04-cuda-uv` image, with steps 2 to 4 executed inside it so the venv lives
in the Eden submodule. Building the SIF, creating the venv in it, the Docker variant and
the cluster wrapper are documented in [docs/CONTAINERS.md](docs/CONTAINERS.md).

## Assets

```bash
bash scripts/download_assets.sh                   # all benchmark scenes, ~4.1 GB -> ./RobotArena360_assets
ra360 list-scenes
```

The download lands in `RobotArena360_assets/` inside the repository, where `ra360` looks by
default. To keep the assets elsewhere, record the path once in a git-ignored `local.yaml`
(copy `configs/local.yaml.example`), placed at `configs/local.yaml` for an editable install
or `~/.config/robotarena360/local.yaml` for any install (`RA360_LOCAL_CONFIG` overrides the
location); `--assets-root` and the `ROBOTARENA360_ASSETS` variable remain as one-off overrides.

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
wrist camera videos, a gripper composite, simulation statistics (`*_sim_stats.npz`), a
per-object contact summary and the task score (`*_score.json`). Episode files are named by
the verdict (`*_success_*` / `*_fail_*`). After every scene the runner refreshes
`episodes.csv`, `summary.json` and `leaderboard.md` in the run folder, and prints the
leaderboard at the end. The merged configuration and the exact evaluator command lines are
saved next to them.

## Success and scoring

Every episode is judged by a per-scene task specification (`robotarena360/task_specs/`)
built from staged predicates on the recorded object, gripper and end-effector trajectories;
nothing is inferred from video. Each stage has a strict predicate that gates later stages and
decides success, and a soft residual that produces a partial score:

- **success**: the terminal stage's strict predicate holds at >= 0.9 for 30 consecutive
  control steps (about 2 s); the episode then scores exactly 1.0.
- **score** in [0, 1]: the weighted sum of gated soft stage curves, held at its trailing
  minimum so a late knock-over is not forgiven. Weights per archetype (`place_in`, `stack`,
  `pick_up`, `relocate`, `pour`, ...) are in `robotarena360/scoring/archetypes.py`.
- **cleanliness** in [0, 1] is reported beside the score, never multiplied in.

The full data contract and semantics are in [docs/SCORING_SPEC.md](docs/SCORING_SPEC.md);
the rubric is the lab's `manip-eureka-droid/v2` evalkit, vendored unchanged under
`robotarena360/scoring/` and covered by a golden test against the original results.

Re-score a run after a rubric change, or score rollouts produced elsewhere:

```bash
ra360 score results/generic-home-1200/gr00t            # reuses *_score.json sidecars
ra360 score results/generic-home-1200/gr00t --rescore  # re-runs the task specs on the npz files
```

`summary.json` carries per-scene success rate and mean score, the macro (scene-averaged)
and micro success rates, mean score, and 95% cluster-bootstrap intervals over scenes. A run
is marked `provisional` when a benchmark scene is missing or has fewer than
`scoring.min_episodes` episodes.

### Visual diagnostics

The same tools the rubric was developed with are available on any run directory and are
written under `<run_dir>/viz/`:

```bash
ra360 score results/generic-home-1200/gr00t --viz                 # = --video 3 --gallery
ra360 score results/generic-home-1200/gr00t --video all --stride 2 # every episode
ra360 score results/generic-home-1200/gr00t --review 3 --figures 2 --scenes droid7 droid820
ra360 run --policy gr00t --viz                                     # render after the run
```

| flag | output | what it shows |
|---|---|---|
| `--video N\|all` | `viz/video/<scene>/*.mp4` | rollout (main + wrist) beside the live score, stage and term curves; N = worst/median/best probes |
| `--review N` | `viz/review/<scene>/*.png` | contact sheet of probe frames (stage transitions, score peak) with per-frame stage values |
| `--gallery` | `viz/gallery.html`, `viz/leaderboard.csv` | per-episode stage-curve plots for every scene, in one self-contained page |
| `--figures N` | `viz/figures/<scene>/*` | success-condition geometry projected into the render, term timelines, threshold sweep |

`--video` and `--review` need `ffmpeg` on the PATH; the other two only need matplotlib.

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
export EDEN_CONTAINER=/path/to/eden.sif     # EDEN_ROOT defaults to the Eden submodule
sbatch scripts/slurm/submit_benchmark.sbatch gr00t --host <server-node>
```

`scripts/slurm/container_env.sh` wraps any command in the container with the GPU/Vulkan setup
Nyx needs and can be used interactively. Image build and venv setup:
[docs/CONTAINERS.md](docs/CONTAINERS.md). Renderer, shadow and physics settings:
[docs/RENDERING_AND_PHYSICS.md](docs/RENDERING_AND_PHYSICS.md).

## Adding a policy

A new VLA needs two pieces: an adapter in Eden (`eden/extensions/policies/<name>/`, a
`PolicyBase` subclass that talks to the policy server and maps observations and actions onto
Eden terms) and the wiring on this side (`POLICY_REGISTRY` and the `build_policy` /
`build_action_obs_options` branches in `evaluator.py`, the config maps in `config.py`, a
`configs/policies/<name>.yaml`, the two tests that enumerate policies, and a server entry
in `docs/POLICY_SERVERS.md`).

The repository ships a Claude Code skill that walks through both halves,
[`.claude/skills/deploy-vla/`](.claude/skills/deploy-vla/SKILL.md): it collects the facts
that matter (transport, observation keys, action layout, gripper convention, port), generates
the Eden adapter from the template matching the transport, and applies the evaluator, config,
test and doc changes, ending with `ra360 run --policy <name> --dry-run` and a one-episode
smoke test. Invoke it from Claude Code with `/deploy-vla <name> [<policy-repo-path>]`; the
skill's `README.md` lists the files it touches and the questions it asks.

## Repository layout

```
robotarena360/            package
  evaluator.py            scene assembly + rollout (the long-standing evaluator, path-remapped)
  config.py  paths.py     YAML -> argv, asset layout
  cli.py  probe.py        `ra360`, policy-server readiness probe
  scoring/                success conditions + staged scoring (vendored evalkit), batch aggregation
  task_specs/             one TaskSpec per benchmark scene
  physics/ control/ render/ surface/
configs/                  benchmark_default.yaml, policies/, visual/, scenes/
scripts/                  download_assets.sh, upload_assets_to_hf.sh, slurm/
.claude/skills/           deploy-vla: Claude Code skill that wires a new policy end to end
docs/                     REFERENCE_RUN.md, POLICY_SERVERS.md, SCORING_SPEC.md,
                          RENDERING_AND_PHYSICS.md, CONTAINERS.md
tests/                    pytest (config golden test + unit tests of the physics/render helpers)
```

## Tests

```bash
pytest tests/test_config_reference.py     # default config regenerates the reference command line
pytest tests/test_scoring_golden.py       # vendored rubric reproduces the lab's reference scores (needs the reference rollouts)
pytest tests                              # full suite (needs the simulator venv for a few modules)
```

## Citation and license

Code is MIT licensed. Scenes derive from DROID episodes; the asset dataset card lists the
attribution. Citation to follow with the paper.
