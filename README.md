<h1 align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner_dark.png">
  <img alt="RobotArena∞ 360" src="docs/images/banner_light.png" width="100%">
</picture>
</h1>

<div align="center">

[![Project page](https://img.shields.io/badge/Project-Page-0f766e.svg)](https://robotarena360.github.io/)
[![Paper](https://img.shields.io/badge/arXiv-2612.15479-b31b1b.svg)](https://arxiv.org/abs/2612.15479)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-online-1c1a17.svg)](https://robotarena360.github.io/leaderboard/)

</div>

Benchmark Environment for *RobotArena∞ 360: Open-World Robot Evaluation with Simulation-Native Agentic Scoring*.

Evaluate robot policies inside interactable Gaussian-splat digital
twins of real [DROID](https://droid-dataset.github.io/) tabletop scenes. Each scene is a
reconstructed background splat plus collision mesh, aligned to the real Franka base frame,
with the manipulated objects as separate rigid bodies, the original exterior and wrist camera
calibration, and the original language instruction. Policies run unchanged behind their own
servers; the simulator ([Eden](https://github.com/pcseanlo/Eden) on Genesis, rendered with
the Nyx path tracer) feeds them the same observations they would receive on the robot.

20 scenes, 7 supported DROID policies, one command per policy, and one YAML file that pins
every simulation parameter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview_dark.png">
  <img alt="How ra360 run works: policy server, simulator, results" src="docs/images/overview_light.png">
</picture>

**Contents:**
[Requirements](#requirements) ·
[Install](#install) ·
[Assets](#assets) ·
[Quickstart](#quickstart-your-first-scored-episode) ·
[Policies](#supported-policies) ·
[Scenes](#benchmark-scenes) ·
[Running the benchmark](#running-the-benchmark) ·
[Evaluation protocol](#evaluation-protocol) ·
[Outputs](#outputs) ·
[Scoring](#success-and-scoring) ·
[Submitting](#submitting-to-the-leaderboard) ·
[Configuration](#configuration) ·
[CLI reference](#cli-reference) ·
[Cluster](#running-on-a-slurm-cluster) ·
[Troubleshooting](#troubleshooting) ·
[Adding a policy](#adding-a-policy)

## Requirements

| | |
|---|---|
| OS | Linux x86-64 |
| GPU | NVIDIA with a working **Vulkan** driver (Nyx path tracing needs it). Validated on 48 GB L40S, L40 and RTX 6000 Ada. |
| GPUs per run | Two is the validated layout: the simulator on GPU 0 and the policy server on GPU 1. Both fit on one 48 GB GPU for most policies, but Cosmos3 then uses about 47 GB. |
| Python | 3.12, managed by [uv](https://docs.astral.sh/uv/). Eden needs >= 3.12, and the pinned `gs-nyx` 0.1.9 has no 3.13 wheels. |
| Disk | About 4.1 GB of scene assets, plus Eden's robot and object assets, about 200 MB per scene of cached scaled splats (`$XDG_CACHE_HOME/robotarena360`), and the run outputs (three MP4s per episode). |
| `ffmpeg` | Only for the `--video` and `--review` diagnostics. |

Each policy also needs its own repository, environment and checkpoint to serve it (see
[Supported policies](#supported-policies)).

## Install

The simulator is a git submodule of this repository: `Eden/` tracks `main` of
[pcseanlo/Eden](https://github.com/pcseanlo/Eden), the RobotArena360 fork of
[public Eden](https://github.com/embodied-ai-nexus/Eden), kept in sync with it (Eden 0.1.1 on
Genesis 1.4.7). Eden caps `gs-nyx` below 0.1.10, because the current `gs-nyx-plugin` cannot load
it. RobotArena360 is installed into Eden's environment.

```bash
# 1. this repository and the Eden submodule
git clone --recurse-submodules git@github.com:pcseanlo/RobotArena360.git
cd RobotArena360                     # (existing clone: git submodule update --init)

# 2. Eden's venv (brings Genesis, PyTorch and the Nyx renderer)
cd Eden
uv sync --python 3.12 --extra nyx --extra all
source .venv/bin/activate
cd ..

# 3. pin PyTorch to the CUDA 12.8 build the benchmark was validated with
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

- **Step 3 order:** the torch pin comes after `uv sync`, which resolves Eden's own `torch>=2.9.2`
  range against PyPI. Step 3 then swaps in the cu128 wheel without touching anything else.
- **Step 4:** it also installs the wire-format clients the policy adapters need
  (`json-numpy`, `msgpack-numpy`, `websockets`), which Eden's `all` extra does not include.
  Keep the install editable: a plain `pip install .` copies a snapshot into `site-packages`
  that then shadows your source edits.

**Check the install:**

```bash
python Eden/examples/recipes/rendering/minimal_nyx.py   # one-minute Nyx/Vulkan smoke test
ra360 --help
```

**Containers:** the lab runs everything inside an Apptainer container built from the
published `bungeeee/ubuntu22.04-cuda-uv` image. Steps 2 to 4 run inside it, so the venv
lives in the Eden submodule and also works on the host. Building the SIF, creating the venv
in it, the Docker variant and the cluster wrapper are documented in
[docs/CONTAINERS.md](docs/CONTAINERS.md).

## Assets

```bash
bash scripts/download_assets.sh                   # all benchmark scenes, ~4.1 GB -> ./RobotArena360_assets
ra360 list-scenes                                 # one line per scene: files ok?, task spec?, instruction
```

The download lands in `RobotArena360_assets/` inside the repository, where `ra360` looks by
default. To keep the assets elsewhere, record the path once in a git-ignored `local.yaml`
(copy `configs/local.yaml.example`). Place it at:

- `configs/local.yaml` for an editable install;
- `~/.config/robotarena360/local.yaml` for any install;
- or wherever `RA360_LOCAL_CONFIG` points.

`--assets-root` and the `ROBOTARENA360_ASSETS` variable remain as one-off overrides. The same
file is the place for the other per-machine settings: `run.output_root` and `policy.host`.

The assets live at [pcseanlo/RobotArena360_Assets](https://huggingface.co/datasets/pcseanlo/RobotArena360_Assets).
Each scene folder contains:

| Folder | Contents |
|---|---|
| `interactable_background_assets/` | Trimmed splat and collider |
| `alignment/` | Pose, scale, operation surface, shadow receiver |
| `metadata/` | Cameras, trajectory, `lang.txt`, object masks and refined object poses |
| `assets/` | Object meshes |
| `scene_background/` | Table texture |

## Quickstart: your first scored episode

This walks through one pi0.5 episode on one scene. Any policy from the
[table below](#supported-policies) works the same way with its own server command and
`--policy` name.

**1. Start the policy server.** It runs in its own terminal, from the policy's own repository and
environment, on GPU 1. The other servers' commands are in
[docs/POLICY_SERVERS.md](docs/POLICY_SERVERS.md).

```bash
cd openpi
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/serve_policy.py --port 8020 --seed 0 \
  policy:checkpoint --policy.config=pi05_droid_jointpos \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_droid_jointpos
```

**2. Check what will run.** No simulator starts; this prints the merged config and the exact
evaluator command line.

```bash
ra360 run --policy pi05 --scenes droid2 --episodes 1 --dry-run
```

**3. Run one episode.** `--host` is only needed when the server is on another machine.

```bash
ra360 run --policy pi05 --scenes droid2 --episodes 1 --run-name quickstart
```

What happens:

1. The runner waits until the server answers on its port.
2. It builds the droid2 scene. The first build on a machine takes about 10 minutes, mostly
   compiling the renderer and gsplat kernels and filling caches; later builds are faster.
3. It resets the arm to the home pose and settles the objects on the table.
4. It drives the policy for 1200 actions, about 80 s of simulated time at 15 Hz. Depending
   on the policy and GPU, this takes 10 to 55 minutes of wall time.

**4. Look at the result.**

```bash
cat results/quickstart/pi05/leaderboard.md
ls  results/quickstart/pi05/droid2_*/          # *_main.mp4, *_wrist.mp4, *_score.json, ...
ra360 score results/quickstart/pi05 --viz      # rollout videos beside the live score curves
```

## Supported policies

`--policy` picks `configs/policies/<name>.yaml`. That file sets the server port and the
policy-specific gripper settings. The runner never launches servers: start one first. Each
server's command is in [docs/POLICY_SERVERS.md](docs/POLICY_SERVERS.md).

| `--policy` | Model | Server repository | Default port |
|---|---|---|---|
| `pi05` | pi0.5 DROID, joint-position checkpoint | [openpi](https://github.com/Physical-Intelligence/openpi) | 8020 |
| `pi05_vel` | pi0.5 DROID, joint-velocity checkpoint | openpi | 8022 |
| `pi0_fast` | pi0-FAST DROID, joint-position checkpoint | openpi | 8030 |
| `gr00t` | GR00T N1.7 DROID | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | 5556 |
| `molmoact2` | MolmoAct2 DROID | MolmoAct2 | 8010 |
| `galaxea` | Galaxea G0.5 DROID, discrete action head | GalaxeaVLA | 8040 |
| `cosmos3` | Cosmos3-Nano-Policy-DROID; uses the wrist view and two exterior views (the second one mirrored) | cosmos-framework | 8050 |

The policy adapters live in Eden (`Eden/eden/extensions/policies/`). Every policy above runs
on the submodule as shipped.

## Benchmark scenes

The 20 scenes in `configs/scenes/droid_benchmark.yaml`. Each one keeps the instruction of the
original DROID episode. The task type is the rubric archetype that scores it (see
[Success and scoring](#success-and-scoring)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/scenes_dark.png">
  <img alt="The 20 benchmark scenes, grouped by task type" src="docs/images/scenes_light.png">
</picture>

| Scene | Instruction | Task type |
|---|---|---|
| droid2 | put toy bear into black bowl | place_in |
| droid4 | move cup to the right of the table | relocate |
| droid7 | pick up yellow cup | pick_up |
| droid8 | pick up the tape | pick_up |
| droid17 | Pick up the small bottle and put it on the left side of the table | relocate (to a table half) |
| droid37 | Move the mug to the left | relocate |
| droid34 | Place the cup close to the sheet | place_near_region |
| droid35 | Place the pen inside the yellow mug | place_in |
| droid28 | Take the object and scrub the inside of the jug | scrub |
| droid41 | Move the grey tape to the right | relocate |
| droid45 | Move the blue towel slightly to the right on the mat | relocate (deformable) |
| droid108 | stack two cups on each other | stack |
| droid69 | stack cup on bowl | stack |
| droid1034 | Move the green brick into the bowl | place_in |
| droid1142 | pour circular tokens into a bowl | pour |
| droid291 | put yellow duck in pot | place_in |
| droid950 | Use cup to pour something granular | pour |
| droid820 | put lego into a bowl | place_all_in |
| droid302 | stack 2 bowls on top of one another | stack |
| droid980 | Stack 3 cups together | stack (three objects) |

Some notes on the scene list:

- **Object identity:** each scene's task spec (`robotarena360/task_specs/<scene>.py`) records
  which object the instruction refers to, with notes on ambiguous labels.
- **More scenes:** `ra360 list-scenes` lists every scene in your asset folder, including any
  outside the benchmark.

## Running the benchmark

```bash
ra360 run --policy gr00t                                  # all 20 scenes x 6 episodes (the benchmark)
ra360 run --policy pi05 --host gpu-node-12 --port 8020    # server on another node
ra360 run --policy gr00t --scenes droid2 droid7 --episodes 2
ra360 run --policy gr00t --run-name my-ablation --set physics.arm_gain_profile=pi-sysid
```

For each scene, the runner:

1. starts the evaluator in a fresh child process (the Nyx renderer cannot be torn down and
   rebuilt inside one process);
2. runs all of that scene's episodes, resetting the policy server before each one;
3. re-scores everything in the run folder and prints a running macro success rate.

At the end it prints the leaderboard.

**Planning a full run:** a full run is 120 episodes per policy. At 10 to 55 minutes per
episode, a single process takes one to several days. Split it across machines or jobs by
scene, using the same `--run-name`. Each scene's episodes get their own folder, and the
scorer simply collects every episode it finds. Once all parts finish, write the final
leaderboard:

```bash
ra360 run --policy gr00t --run-name gr00t-full --scenes droid2 droid4 droid7     # job 1
ra360 run --policy gr00t --run-name gr00t-full --scenes droid8 droid17 droid37   # job 2, ...
ra360 score results/gr00t-full/gr00t                                             # after all jobs
```

Things to know about how runs behave:

- **Re-running adds episodes.** Running a scene again into the same run name appends new
  episode folders; nothing is overwritten or skipped. To redo a scene, delete its
  `<scene>_<timestamp>_*` folder first, or use a new run name. For a leaderboard run, use a new
  run name: a submission reports episodes that were removed.
- **A failing scene does not stop the run.** The runner reports the failure, continues with
  the next scene and exits non-zero at the end. `--fail-fast` stops at the first failure.
- **Server checks:** the runner waits up to `policy.ready_timeout_s` (30 min by default) for
  the server before the first scene. `--skip-probe` skips this check.
- **Reproducibility:** the merged config (`merged_config_<stamp>.yaml`) and every scene's
  evaluator command (`argv_<stamp>.txt`) are written into the run folder. A run can be
  reproduced from them.

## Evaluation protocol

`configs/benchmark_default.yaml` is the benchmark. Leave it unchanged when you report
results; put experiments in a `--config` file or `--set` overrides under their own run name.
It fixes:

| | Benchmark setting |
|---|---|
| Robot | Hand-less Franka Panda (the arm DROID policies were trained on) with a Robotiq 2F-85, mounted at +45° yaw as on the real DROID rig; DROID exterior camera from the original episode's calibration, plus the wrist camera |
| Control | Policy acts every 1/15 s (DROID's 15 Hz); 50 Hz control plant (4 ms physics step, 4 substeps); 40 ms action delay; stock arm gains |
| Episode | 1200 executed policy actions (80 s at 15 Hz), 6 episodes per scene, 20 scenes |
| Reset | Arm at the generic home pose; objects at the release's refined layout poses, held upright while they settle onto the table, then released into free physics (150 steps, before the first observation); policy server reset |
| Rendering | Photoreal Nyx path tracing (64 spp, denoised), Gaussian-splat background, native-catcher shadows; one render per policy action |
| Scoring | Per-scene task spec on the recorded trajectories (rubric `v2`) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/protocol_dark.png">
  <img alt="One episode: reset, settle, 1200-action rollout, score" src="docs/images/protocol_light.png">
</picture>

**Reporting results:**

- **Headline metric:** the macro success rate (scenes weighted equally) with its 95%
  interval, plus the mean score. Both are in `summary.json` and `leaderboard.md`.
- **Provisional runs:** a run with a missing scene or fewer than 6 episodes in any scene is
  marked `provisional`.
- **What to record:** nothing by hand. Each run writes the RobotArena360 and Eden commits, the
  package versions and the config to `run_manifest_<stamp>.json`.
- **Comparisons:** scores are only comparable between runs on the same Eden and Genesis.
  [docs/REFERENCE_RUN.md](docs/REFERENCE_RUN.md#changes-since-the-reference-run) lists what
  changed since the lab's reference run.
- **Run-to-run variation:** results vary between episodes because policy servers sample
  their actions. This is why the benchmark uses 6 episodes per scene and reports intervals.

The settle step logs one `[object settle]` line per object at every reset: drift, tilt and
whether it stayed put. Check it when a scene looks wrong from the first frame.

## Outputs

```
results/<run.name>/<policy>/
  merged_config_<stamp>.yaml          # the full merged config of this invocation
  argv_<stamp>.txt                    # the evaluator command line per scene
  run_manifest_<stamp>.json           # commits, package versions, config, when each scene ran
  object_material_manifest.json       # material settings resolved for every object
  episodes.csv                        # one row per episode: score, success, success step, stage peaks
  summary.json                        # per-scene and macro/micro metrics with bootstrap intervals
  leaderboard.md                      # the same, as a table
  <scene>_<timestamp>_<model>[_<profile>]/
    <scene>_<timestamp>_franka_ep00_<model>_success_main.mp4             # exterior camera
    ..._success_wrist.mp4                                                # wrist camera
    ..._success_gripper_composite.mp4                                    # main | wrist | raw gripper command plot
    ..._success_sim_stats.npz                                            # object, gripper and EEF trajectories (what scoring reads)
    ..._success_sim_stats_contact_summary.json                           # per-object contact summary
    ..._success_score.json                                               # task verdict, score, stage curves
  viz/                                # only with --viz / --video / --gallery / ...
```

- **File names:** episode files carry the verdict in their name (`_success_` / `_fail_`, or
  `_unscored_` for a scene without a task spec).
- **Caches:** the per-scene Nyx texture and material caches go to `<run>/.cache/<scene>`, so
  the downloaded assets stay read-only.

## Success and scoring

Every episode is judged by a per-scene task specification (`robotarena360/task_specs/`)
built from staged predicates on the recorded object, gripper and end-effector trajectories;
nothing is inferred from video. Each stage has two parts:

- a strict predicate, which gates the later stages and decides success;
- a soft residual, which produces a partial score.

The three numbers reported per episode:

- **success**: the terminal stage's strict predicate holds at >= 0.9 for 30 consecutive
  control steps (about 2 s); the episode then scores exactly 1.0.
- **score** in [0, 1]: the weighted sum of gated soft stage curves, held at its trailing
  minimum so a late knock-over is not forgiven. Weights per archetype (`place_in`, `stack`,
  `pick_up`, `relocate`, `pour`, ...) are in `robotarena360/scoring/archetypes.py`.
- **cleanliness** in [0, 1] is reported beside the score, never multiplied in.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/scoring_dark.png">
  <img alt="Staged scoring on droid2 with a real pi0.5 trace" src="docs/images/scoring_light.png">
</picture>

The full data contract and semantics are in [docs/SCORING_SPEC.md](docs/SCORING_SPEC.md).
The rubric is the lab's `manip-eureka-droid/v2` evalkit, vendored unchanged under
`robotarena360/scoring/` and covered by a golden test against the original results.

Re-score a run after a rubric change, or score rollouts produced elsewhere:

```bash
ra360 score results/generic-home-1200/gr00t            # reuses *_score.json sidecars
ra360 score results/generic-home-1200/gr00t --rescore  # re-runs the task specs on the npz files
```

`summary.json` carries:

- per-scene success rate and mean score;
- the macro (scene-averaged) and micro (episode-averaged) success rates and the mean score,
  with 95% cluster-bootstrap intervals over scenes;
- a `provisional` flag, set when a benchmark scene is missing or has fewer than
  `scoring.min_episodes` episodes.

`ra360 score` writes its summary files into the folder it scores. To score someone else's
results without touching them, point it at a copy with symlinked `*_sim_stats.npz` files.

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

## Submitting to the leaderboard

After a full run with the shipped settings, one command checks it, packages it and opens a pull
request on the submissions dataset:

```bash
ra360 submit results/<run.name>/<policy> --dry-run    # check and package; uploads nothing
hf auth login                                         # once, free Hugging Face account
ra360 submit results/<run.name>/<policy>
```

It recomputes every score from the recorded trajectories, compares the settings with the
benchmark, and removes local paths from what it uploads. The rules, the full list of checks and
the contents of the package are in [docs/SUBMITTING.md](docs/SUBMITTING.md).

**The submissions dataset is not open yet.** Until it is, use `--dry-run` to see whether a run
qualifies.

## Configuration

Layers merge in this order, later wins:

```
configs/benchmark_default.yaml
  < configs/visual/<render.visual_profile>.yaml     # photoreal | legacy_flat
  < configs/policies/<policy>.yaml                  # port, gripper handling, policy-specific flags
  < local.yaml                                      # machine-local: assets root, output root, server host
  < --config my_experiment.yaml                     # any subset of keys
  < --set section.key=value                         # repeatable
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/config_dark.png">
  <img alt="Config layers, later wins; every YAML leaf is one evaluator flag" src="docs/images/config_light.png">
</picture>

Every YAML leaf maps to one evaluator flag. For example, `physics.arm_gain_profile` becomes
`--arm-gain-profile`, `render.shadow.mode` becomes `--nyx-shadow-mode`, and `nyx.spp` becomes
`--nyx-spp`. Any of the evaluator's ~200 options can therefore be set from YAML without
touching code. `ra360 show-config --policy <name>` prints the merged result.

An experiment file holds only the keys it changes:

```yaml
# my_experiment.yaml
run:
  name: pi-sysid-gains
physics:
  arm_gain_profile: pi-sysid
```

```bash
ra360 run --policy pi05 --config my_experiment.yaml
ra360 run --policy gr00t --set render.shadow.mode=gaussian-gbuffer --run-name gbuffer
ra360 run --policy gr00t --set physics.droid_reset_profile=recorded     # start from the recorded DROID pose
ra360 run --policy gr00t --set physics.object_settle.on_reset=false     # skip the reset settle
ra360 run --policy gr00t --set render.visual_profile=legacy_flat
```

What each physics and rendering key does, and which values the benchmark ships with, is in
[docs/RENDERING_AND_PHYSICS.md](docs/RENDERING_AND_PHYSICS.md). Where each default comes from
is in [docs/REFERENCE_RUN.md](docs/REFERENCE_RUN.md).

## CLI reference

| Command | Purpose |
|---|---|
| `ra360 run` | Evaluate a policy on the benchmark scenes |
| `ra360 score RUN_DIR` | Score a run folder and write `episodes.csv`, `summary.json`, `leaderboard.md` |
| `ra360 submit RUN_DIR` | Check a finished benchmark run and submit it to the leaderboard ([docs/SUBMITTING.md](docs/SUBMITTING.md)) |
| `ra360 show-config` | Print the merged configuration |
| `ra360 list-scenes` | List the scenes in the assets root with file check, task-spec status and instruction |

`ra360 run` options. `--policy`, `--config`, `--set` and `--assets-root` also apply to
`show-config`.

| Option | Meaning |
|---|---|
| `--policy`, `-p NAME` | Policy config (`configs/policies/NAME.yaml`) |
| `--config`, `-c FILE` | YAML merged over the defaults |
| `--set`, `-s KEY=VALUE` | Override one key; repeatable |
| `--scenes S [S ...]` | Subset of scenes (default: the 20-scene list) |
| `--episodes N`, `--max-steps N` | Episodes per scene, executed policy actions per episode |
| `--run-name NAME`, `--output-root DIR` | Output folder `DIR/NAME/<policy>/` |
| `--host HOST`, `--port PORT` | Policy server address |
| `--assets-root DIR` | Asset release folder |
| `--dry-run` | Print the merged config and per-scene evaluator command; run nothing |
| `--skip-probe` | Do not wait for the policy server |
| `--fail-fast` | Stop at the first failing scene |
| `--no-score` | Skip the aggregation after each scene |
| `--viz`, `--video`, `--review`, `--gallery`, `--figures` | Visual diagnostics after the run (see above) |

`ra360 score` options:

| Option | Meaning |
|---|---|
| `--rescore` | Re-run the task specs on the npz files instead of reading `*_score.json` |
| `--scenes-file NAME` | Scene list that defines full coverage (default `droid_benchmark`; `''` for none) |
| `--min-episodes N` | Fewer episodes in a scene marks the summary provisional (default 6) |
| `--setup LABEL` | Label for the `setup` column (default `<policy>/<run.name>`) |
| `--scenes S [S ...]` | Restrict the visual diagnostics to these scenes |
| `--viz`, `--video`, `--review`, `--gallery`, `--figures` | Visual diagnostics, as for `ra360 run` |

## Running on a Slurm cluster

`scripts/slurm/container_env.sh` runs any command inside the Apptainer container, with the
GPU and Vulkan setup Nyx needs. It works interactively too:

```bash
export EDEN_CONTAINER=/path/to/eden.sif     # EDEN_ROOT defaults to the Eden submodule
bash scripts/slurm/container_env.sh ra360 run --policy pi05 --scenes droid2 --episodes 1 --host <server-node>
```

`scripts/slurm/submit_benchmark.sbatch` submits one policy run as a job. Its default request
is 2 GPUs, 32 CPUs, 256 GB and 48 h; edit the `#SBATCH` lines for your partition. It does
**not** start the policy server. Start the server on a reachable node first and pass its
address:

```bash
sbatch scripts/slurm/submit_benchmark.sbatch gr00t --host <server-node>
sbatch --export=ALL,RUN_NAME=gr00t-full scripts/slurm/submit_benchmark.sbatch gr00t \
  --host <server-node> --scenes droid2 droid4 droid7          # one part of a split run
```

Logs go to `logs/ra360_<job-name>_<job-id>.{out,err}`. Image build and venv setup are in
[docs/CONTAINERS.md](docs/CONTAINERS.md).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `NVVM compilation failed`, Vulkan pipeline errors, or a crash while Nyx starts | The node's Vulkan driver is broken. Try another node before debugging code. `Eden/examples/recipes/rendering/minimal_nyx.py` checks a node in about a minute. |
| `ERROR: no <policy> policy server is listening on host:port` | The server is not up yet, or is on another host or port. Check its log, then pass `--host` / `--port`. Large checkpoints can take minutes to load. |
| `[assets] <scene>: missing [...]` | Run `bash scripts/download_assets.sh`, or point `--assets-root` / `local.yaml` at your copy. |
| A traceback shows `site-packages/robotarena360/...` | A stale non-editable install shadows the source. Run `uv pip install --python Eden/.venv/bin/python --no-deps -e .` |
| `Singleton already initialized` or a segfault on the second scene | Something ran two scenes in one process. Use `ra360 run`, which starts one process per scene. |
| `--policy molmoact` (or `open_pi_zero`) is refused | That adapter is not in public Eden. It needs an Eden checkout that carries it. |
| An Eden client refuses the env because `env.dt` is not 1/15 s | The model is not wired into the evaluator's 15 Hz policy clock. See the `deploy-vla` skill. |
| The first scene takes 10+ minutes before the first action | Expected on a fresh machine: renderer and gsplat kernels compile and caches fill. |
| Objects look wrong in the first frame | Check the `[object settle]` lines in the log: an object marked `UNSTABLE` rolled or tipped after release. |
| `/home` fills up | Eden's assets default to `~/.cache/eden/assets` and the scaled splats to `~/.cache/robotarena360`. Set `EDEN_ASSETS_DIR` and `XDG_CACHE_HOME` to larger disks. |

## Adding a policy

A new VLA needs two pieces:

- **An adapter in Eden** (`eden/extensions/policies/<name>/`): a `PolicyBase` subclass that
  talks to the policy server and maps observations and actions onto Eden terms.
- **The wiring on this side:**
  - `POLICY_REGISTRY` and the `build_policy` / `build_action_obs_options` branches in
    `evaluator.py`;
  - the config maps in `config.py`;
  - a `configs/policies/<name>.yaml`;
  - the two tests that enumerate policies;
  - a server entry in `docs/POLICY_SERVERS.md`.

The repository ships a Claude Code skill that walks through both halves:
[`.claude/skills/deploy-vla/`](.claude/skills/deploy-vla/SKILL.md). Invoke it from Claude Code
with `/deploy-vla <name> [<policy-repo-path>]`. It:

1. collects the facts that matter: transport, observation keys, action layout, gripper
   convention and port;
2. generates the Eden adapter from the template that matches the transport;
3. applies the evaluator, config, test and doc changes;
4. ends with `ra360 run --policy <name> --dry-run` and a one-episode smoke test.

The skill's `README.md` lists the files it touches and the questions it asks.

## Repository layout

```
robotarena360/            package
  evaluator.py            scene assembly + rollout
  config.py  paths.py     YAML -> argv, asset layout
  cli.py  probe.py        `ra360`, policy-server readiness probe
  provenance.py           run manifest: commits, versions, config, scene hashes
  submission.py           `ra360 submit`: check, package, verify, upload
  scoring/                success conditions + staged scoring (vendored evalkit), batch aggregation
  task_specs/             one TaskSpec per benchmark scene
  physics/                collision/contact profiles, reset-time object settle
  control/ render/ surface/
  configs/                benchmark_default.yaml, policies/, visual/, scenes/ (configs/ at the root links here)
Eden/                     simulator submodule (pcseanlo/Eden)
scripts/                  download_assets.sh, upload_assets_to_hf.sh, slurm/
.claude/skills/           deploy-vla: Claude Code skill that wires a new policy end to end
docs/                     POLICY_SERVERS.md, REFERENCE_RUN.md, SCORING_SPEC.md, SUBMITTING.md,
                          RENDERING_AND_PHYSICS.md, CONTAINERS.md, UPSTREAM_SYNC.md
tests/                    pytest
```

## Tests

```bash
pytest tests/test_config_reference.py tests/test_config_flags.py tests/test_object_settle.py   # fast, no GPU
pytest tests/test_world_lab_evaluate_placement.py   # evaluator helpers against stubbed Eden; run it in its own pytest call
pytest tests/test_submission.py                     # ra360 submit on synthetic runs, no GPU or network
pytest tests/test_scoring_golden.py                 # vendored rubric reproduces the lab's reference scores (needs the reference rollouts)
pytest tests                                        # full suite (needs the simulator venv for a few modules)
```

## Citation and license

If you use RobotArena360, please cite the paper
([arXiv:2612.15479](https://arxiv.org/abs/2612.15479)):

```bibtex
@misc{lo2026robotarenainfty360openworldrobot,
      title={RobotArena$\infty$ 360: Open-World Robot Evaluation with Simulation-Native Agentic Scoring},
      author={Pang-Chi Lo and Kashu Yamazaki and Yash Jangir and Brian Yang and Yidi Zhang and Katerina Fragkiadaki},
      year={2026},
      eprint={2612.15479},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.15479},
}
```

Code is MIT licensed. Scenes derive from DROID episodes; the asset dataset card lists the
attribution.
