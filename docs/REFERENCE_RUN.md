# Reference run: `generic-home-1200-new-gripper-20260818`

`configs/benchmark_default.yaml` encodes the parameters of this run. It was produced on
2026-08-20 to 2026-08-23 by the shell chain that predates `ra360`
(`submit_generic_home_1200_gain_comparison.sh` -> `run_improved_nyx_policy.sh` ->
`nyx_original_visual_preset.sh` -> `evaluate_all_nyxsplat.sh` -> `evaluate_with_nyxsplat.sh`
-> `nyx_visual_profiles.sh` -> the evaluator). The table below is the effective parameter
set after argparse last-wins resolution of the flags that chain emitted more than once.
`tests/test_config_reference.py` asserts that the default config regenerates this command
line for `gr00t`, except for the episode count and the flags the evaluator has since retired (see
[Changes since the reference run](#changes-since-the-reference-run)).

Variants in the same run family: `gr00t-stock`, `molmoact2-stock`, `galaxea-stock`,
`pi05-stock`, `pi0_fast-stock` (stock arm gains) and `pi05-pi-kpkd`, `pi0_fast-pi-kpkd`
(`physics.arm_gain_profile: pi-sysid`). 21 scenes (the scene list at the time, which also held
droid138; `configs/scenes/droid_benchmark.yaml` now lists the paper's 20), 4 episodes per scene in
the completing job.

## Execution

| Item | Value |
|---|---|
| Robot | Franka Research 3 + Robotiq 2F-85, DROID exterior + wrist cameras |
| Plant timing | `sim_dt` 4 ms, 4 substeps, decimation 5 -> 50 Hz (`--sim-timing-profile stable-1ms`) |
| Executed policy actions | 1200 (`run.max_steps`) |
| Episodes per scene | 4 (`run.episodes`; the benchmark now runs 6, as on the leaderboard) |
| Reset pose | `generic-home` (built-in), not the recorded DROID frame |
| Render cadence | `action` (render per policy action; physics stays at 50 Hz) |
| Cluster | 1 node, 2x L40S, 32 CPUs, 256 GB, 48 h, preempt partition |

## Physics and control

| Flag | Value |
|---|---|
| `--arm-gain-profile` | `stock` |
| `--arm-action-delay-steps` | 2 (40 ms receiver FIFO at 50 Hz) |
| `--use-weld` / `--weld-gripper-threshold` | on / 0.5 |
| `--noslip-iterations` | 5 |
| `--gripper-collision-profile` | `high-fidelity-eef` |
| `--object-mass-floor` | 0.03 kg |
| `--object-contact-profile` / `--object-collision-profile` | `default` / `detailed` |
| `--object-collision-legacy-face-num` | 1000 |
| `--object-collision-decompose-error-threshold` / `--object-collision-coacd-threshold` | 0.05 / 0.03 |
| `--object-support-clearance` | 0.0005 m |
| `--object-material-mode` | `auto` |
| `--init-collision-clearance` / `-footprint-margin` / `-surface-normal-z` | 0.005 / 0.015 / 0.75 |
| `--collision-crop-*` | mode `always`, radius 1.10, z in [-0.15, 1.45], 24 sides |
| `--operation-surface-collision-thickness` | 0.03 m |
| `--operation-surface-contact-profile` | `default` |
| `--operation-surface-physics-mode` | `polygon` (lifted v2 receiver, `operation_surface_shadow_v2.json`) |

## Rendering (`configs/visual/photoreal.yaml`)

| Flag | Value |
|---|---|
| `--splat_backend` / `--splat-ply-name` | `nyx` / `gaussian_trimmed.ply` |
| `--wrist-camera-profile` | `cloak-droid-mean` |
| `--nyx-shadow-mode` / `--nyx-shadow-composite-strength` | `native-catcher` / 1.2 |
| `--nyx-shadow-temporal-history-main` / `-wrist` / `-mode` | 0.25 / 0.20 / `plane-reproject` |
| `--nyx-env-brightness` / `--nyx-spp` / `--nyx-denoise` | 0.60 / 64 / on |
| `--nyx-key-light-type` / `--nyx-area-shape` | `point` / `disc` |
| `--nyx-point-intensity` / `--nyx-point-z-offset` / `--nyx-point-shadow` | 24 / 4.75 / on |
| `--nyx-tone-mapper` | `Neutral` |
| `--nyx-texture-brightness` / `-saturation` / `-gamma` | 1.20 / 1.00 / 2.00 |
| `--nyx-robot-material-correction` | on |
| `--nyx-robot-bright-material-scale` / `-gamma` | 0.68 / 1.25 |
| `--nyx-robot-dark-material-scale` / `-gamma` | 0.65 / 1.10 |
| `--nyx-robot-specular-scale` / `--nyx-robot-shininess-scale` | 0.35 / 0.45 |
| `--nyx-raster-ambient-scale` / `--nyx-raster-directional-scale` | 0.55 / 0.55 |
| `--nyx-foreground-matte` / `--nyx-matte-scale` | `coverage` / 2 |
| `--nyx-operation-surface-brightness` / `-z-offset` | 1.0 / 0.002 |

The old launcher printed `lighting=recovered original preset (env=1.0, spp=32)`; that banner
was stale. The values above are what reached the evaluator.

## Policy blocks

| Policy | Port | Policy flags |
|---|---|---|
| gr00t | 5556 | `--gr00t-gripper-mode stabilized-chunk --gr00t-gripper-open-threshold 0.5 --gr00t-gripper-close-threshold 0.5 --gr00t-gripper-hold-steps 0` (retired, see below) |
| molmoact2 | 8010 | `--molmoact2-continuous-gripper` |
| galaxea | 8040 | `--galaxea-gripper-mode continuous-snap --galaxea-gripper-snap-threshold 0.8 --galaxea-debug --robot franka` |
| pi05 / pi0_fast | 8020 / 8030 | `--pi-droid-profile official_droid_jointpos` / `pi0_fast_droid_jointpos` |

`--pi-droid-temporal-ensemble-steps 0` was emitted for every policy.

## Outputs

`<output_root>/<run.name>/<policy>/<scene>_<timestamp>_<model>[_<pi profile>]/` holds, per
episode: `*_main.mp4`, `*_wrist.mp4`, `*_gripper_composite.mp4`, `*_sim_stats.npz`,
`*_sim_stats_contact_summary.json`, `*_score.json`; file stems carry the task verdict
(`_success_` / `_fail_`, or `_unscored_` for a scene without a task spec). The run folder
also gets `object_material_manifest.json`, `merged_config_<stamp>.yaml`, `argv_<stamp>.txt`,
and the aggregation `episodes.csv`, `summary.json`, `leaderboard.md`.

## Reference scores (v2 rubric)

Scored with `robotarena360.scoring` on the `gr00t-stock` cell of this run (206 episodes,
21 scenes), identical to the lab's original `episodes_v3_full.csv` / `artifact_data.json`:

| metric | value |
|---|---|
| macro success rate (scene-averaged) | 0.2297 |
| micro success rate (episode-averaged) | 0.2524 |
| macro mean score | 0.3872 |
| scenes with at least one success | 7 / 21 |

`ra360 score <run_dir> --rescore` on a copy of that cell must print these numbers; the
95% bootstrap intervals vary in the third decimal with the seed.

## Differences introduced by `ra360`

* Scene inputs come from `--scene-root <assets>/<scene>` instead of five separate path
  flags; the evaluator derives identical files from the release layout.
* `--sysid-profile-json` points at `_global/sysid/shared_sysid_v2.json` instead of a
  hardcoded Eden results path. The profile is still only used when `--arm-gain-profile`
  is `auto` or `shared-sysid-v2`; the reference uses `stock`.
* `--host 127.0.0.1` and `--droid-reset-profile generic-home` are passed explicitly; both
  equal the evaluator defaults the reference run used.
* Nyx texture and robot-material caches are written under `<rec_dir>/.cache/<scene>`
  rather than next to the alignment results, so the downloaded assets stay read-only.

## Changes since the reference run

Since 2026-11-19 Eden is the public release (submodule `Eden/`, see
[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md)), on Genesis 1.4.7 with `gs-nyx` 0.1.9: contact and solver
behaviour can differ again from the `b50eb288` stack below, so compare against a run made on the
same Eden. The robot is unchanged: the DROID arm is the same hand-less Panda model as before.
MolmoAct2 and Cosmos3 now execute one action per 1/15 s (DROID's control rate, which Eden's clients
require) instead of the legacy 64 ms. Since 2026-11-20 (Eden #21) the gripper collision profile takes effect: the
default `high-fidelity-eef` masks the two Robotiq couplers, which collided in every earlier run, this
reference run included (Eden's mask was inert on Genesis >= 1.4). Also since 2026-11-20, every reset
settles the objects at the GPT6 layout-refiner poses the release assets carry (`physics.object_settle`,
as the GPT6 layout run did); the reference run predates those poses and dropped its objects during
the warmup. The same day fixed the objects' initial orientation: on Genesis 1.4 the evaluator had
rotated every object by its inertial alignment (up to 12 deg of tilt) before capturing the reset
state, so every run since the 2026-10-29 sync started from those rotated poses
([UPSTREAM_SYNC.md](UPSTREAM_SYNC.md#release-only-changes-to-preserve)). The Robotiq and the wrist
camera are now mounted at +45 deg yaw (`physics.gripper_mount_yaw_deg`), as on the real rig and in the
GPT6 layout run; the reference run used Eden's stock weld.

Before that, the evaluator ran on Eden's `robotarena360` branch with Eden `main` merged in (commit
`b50eb288`), and adopted that Eden's policy and renderer implementations. The reference run's
scores are the record for the old stack; they are not expected to reproduce, and the run has
to be re-baselined on the new one.

* **Simulator and renderer.** Genesis moves from 1.4.4 to `ef568ba4` (1.4.5: contact and MPR
  changes) and the Nyx renderer from `gs-nyx` 0.1.3 / `gs-nyx-plugin` 0.1.5 to >= 0.1.6 /
  >= 0.1.10, which shades meshes differently. The splat background's scene scale is baked into
  a cached PLY because the Nyx env no longer applies `PCDOptions.scale`; placement is unchanged.
* **Gripper decisions live in the env.** Every client forwards the server's raw gripper value
  and Eden's gripper term decides open/close with each policy's settings (GalaxeaVLA
  `continuous-snap`, MolmoAct2 continuous closedness, RLDX hysteresis); the configured values
  are those of the reference run. The weld now follows that decision
  (`WeldFromGripperDecision`) instead of thresholding the raw command.
* **GR00T.** The `--gr00t-gripper-*` flags are retired: Eden's OXE-DROID setup applies NVIDIA's
  per-action `> 0.5` rule (`main_gr00t.py`) in place of the reference run's
  `stabilized-chunk` latch. It executes 15 of each chunk's actions (was 8) at 15 Hz (was
  64 ms), reads the end-effector pose in DROID's flange frame (tool-frame yaw -135 deg, was
  +90 deg), and requires the wrist camera.
* **pi (pi05, pi05_vel, pi0_fast).** Eden fixes the DROID action contract as the real robot
  runs it: one action per 1/15 s (was 64 ms), arm rows clipped to [-1, 1] and, for the
  velocity checkpoint (`pi05_vel`, not part of this run), a unit joint velocity worth 0.2 rad
  per step (3 rad/s; the evaluator previously commanded 1 rad/s). `pi_droid.action_scale` and
  `--pi-droid-velocity-clip` are gone.
  The 50 Hz plant and its separate policy clock are kept: `PolicyClockPiPolicy` lets Eden's
  DROID setups check the evaluator's 1/15 s policy clock instead of `env.dt`.
* **Episode reset.** A failing `reset_server()` now stops the run instead of starting the
  episode from the previous one's server state.

